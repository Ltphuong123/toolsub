"""SRT text preservation and sample-accurate, pitch-preserving audio placement.

This module does not call the model or publish output directories. The queue
owns those operations and cancellation. Export applies only uniform attenuation
for PCM safety or optional true-peak headroom; no EQ or limiter is used.
"""

from __future__ import annotations

import html
import math
import re
import shutil
import subprocess
import textwrap
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from voice_studio.speech_speed import RubberBandUnavailable, SpeechSpeedError, stretch_speech
from voice_studio.audio_edges import smooth_stretched_edges
from voice_studio.speech_fit import SpeechFitError, stretch_wsola


SAMPLE_RATE = 48_000
PCM16_CEILING = 32767.0 / 32768.0
SRT_TEMPO_ENGINE = "speech-wsola-r3"
SRT_TEMPO_LABEL = "Giữ giọng khi căn tốc độ"
R3_TEMPO_ENGINE = "rubberband-r3-speech"
WSOLA_TEMPO_ENGINE = "wsola-speech"
MAX_TIMELINE_BYTES = 2 * 1024 * 1024 * 1024
_TIME = r"(?P<{}h>\d{{2,}}):(?P<{}m>\d{{2}}):(?P<{}s>\d{{2}})[,.](?P<{}ms>\d{{3}})"
_TIMESTAMP = re.compile(
    r"^\s*" + _TIME.format("a", "a", "a", "a")
    + r"\s*-->\s*" + _TIME.format("b", "b", "b", "b")
    + r"(?:\s+[^\r\n]*)?\s*$"
)


class SrtError(ValueError):
    """Invalid subtitles, timing, or audio, with a message suitable for the UI."""


@dataclass(frozen=True)
class SrtCue:
    source_order: int
    index_line: str | None
    timestamp_line: str
    content_lines: tuple[str, ...]
    start_ms: int
    end_ms: int
    text: str

    @property
    def label(self) -> str:
        return self.index_line.strip() if self.index_line else str(self.source_order)


@dataclass(frozen=True)
class SrtDocument:
    blocks: tuple[SrtCue, ...]
    cues: tuple[SrtCue, ...]
    duration_ms: int

    def formatted_srt(self, width: int = 70) -> str:
        if width < 1:
            raise ValueError("Độ dài dòng SRT phải lớn hơn 0.")
        wrapper = textwrap.TextWrapper(
            width=width, break_long_words=True, break_on_hyphens=False,
            replace_whitespace=True, drop_whitespace=True,
        )
        rendered: list[str] = []
        for cue in self.blocks:
            lines = [] if cue.index_line is None else [cue.index_line]
            lines.append(cue.timestamp_line)
            # Keep source HTML/ASS and wording. Only layout is reformatted.
            source = " ".join(line.strip() for line in cue.content_lines).strip()
            lines.extend(wrapper.wrap(source))
            rendered.append("\n".join(lines))
        return "\n\n".join(rendered) + "\n"


def spoken_text(source: str) -> str:
    """Strip subtitle styling only from the text passed to speech synthesis."""
    source = re.sub(r"\{\\[^}]*\}", "", source)
    source = re.sub(r"<(?:br\b[^>]*|/?(?:p|div)\b[^>]*)>", " ", source, flags=re.IGNORECASE)
    source = re.sub(r"<[^>]*>", "", source)
    source = html.unescape(source).replace(r"\N", " ").replace(r"\n", " ")
    return " ".join(source.split())


def parse_srt(data: bytes | str) -> SrtDocument:
    if isinstance(data, bytes):
        try:
            source = data.decode("utf-8-sig", errors="strict")
        except UnicodeDecodeError as error:
            raise SrtError("File SRT phải được lưu bằng UTF-8 (có hoặc không có BOM).") from error
    elif isinstance(data, str):
        source = data.removeprefix("\ufeff")
        # Reject surrogate-containing text rather than silently replacing it.
        try:
            source.encode("utf-8", errors="strict")
        except UnicodeEncodeError as error:
            raise SrtError("Nội dung SRT không phải văn bản UTF-8 hợp lệ.") from error
    else:
        raise TypeError("SRT input must be bytes or text")
    source = source.replace("\r\n", "\n").replace("\r", "\n")
    # Remove only outer empty lines, not indentation on a real index or
    # timestamp line: those source lines are preserved in the exported SRT.
    source = re.sub(r"\A(?:[ \t]*\n)+", "", source)
    source = re.sub(r"(?:\n[ \t]*)+\Z", "", source)
    blocks: list[SrtCue] = []
    for ordinal, block in enumerate(re.split(r"\n[ \t]*\n+", source.strip("\n")), 1):
        lines = block.splitlines()
        if not lines or not block.strip():
            continue
        index: str | None = None
        timestamp_offset = 0
        if not _TIMESTAMP.fullmatch(lines[0]):
            if len(lines) >= 2 and lines[0].strip().isdigit():
                index = lines[0]
                timestamp_offset = 1
            else:
                raise SrtError(f"Mục SRT {ordinal}: thiếu hoặc sai dòng timestamp.")
        stamp = lines[timestamp_offset]
        match = _TIMESTAMP.fullmatch(stamp)
        if not match:
            raise SrtError(f"Mục SRT {ordinal}: timestamp không hợp lệ.")

        def milliseconds(prefix: str) -> int:
            hours, minutes, seconds, millis = (int(match[f"{prefix}{part}"]) for part in ("h", "m", "s", "ms"))
            if minutes > 59 or seconds > 59:
                raise SrtError(f"Mục SRT {ordinal}: phút và giây phải từ 00 đến 59.")
            return ((hours * 60 + minutes) * 60 + seconds) * 1000 + millis

        start, end = milliseconds("a"), milliseconds("b")
        if end <= start:
            raise SrtError(f"Mục SRT {ordinal}: thời gian kết thúc phải sau thời gian bắt đầu.")
        content = tuple(lines[timestamp_offset + 1:])
        blocks.append(SrtCue(ordinal, index, stamp, content, start, end, spoken_text(" ".join(content))))
    cues = tuple(sorted((cue for cue in blocks if cue.text), key=lambda cue: cue.start_ms))
    if not cues:
        raise SrtError("File SRT không có mục lời thoại hợp lệ để đọc.")
    for previous, current in zip(cues, cues[1:]):
        if previous.start_ms == current.start_ms:
            raise SrtError(f"Hai mục SRT {previous.label} và {current.label} có cùng mốc bắt đầu.")
    return SrtDocument(tuple(blocks), cues, max(cue.end_ms for cue in cues))


def find_ffmpeg(ffmpeg: Path | str | None = None) -> str:
    if ffmpeg is not None:
        return str(ffmpeg)
    executable = shutil.which("ffmpeg")
    if executable:
        return executable
    tools = Path(__file__).resolve().parent.parent / "tools"
    executable_path = next(tools.glob("*/bin/ffmpeg.exe"), None)
    if executable_path:
        return str(executable_path)
    raise SrtError("Không tìm thấy FFmpeg để căn lời nói WSOLA hoặc xuất MP3. Hãy cài FFmpeg hoặc chọn R3 với WAV/FLAC.")


def _mono(audio: np.ndarray) -> np.ndarray:
    samples = np.asarray(audio, dtype=np.float32)
    if samples.ndim == 2 and samples.shape[1] > 0:
        samples = samples.mean(axis=1, dtype=np.float32)
    if samples.ndim != 1 or not len(samples) or not np.isfinite(samples).all():
        raise SrtError("Audio do model tạo bị rỗng hoặc có mẫu âm thanh không hợp lệ.")
    return np.ascontiguousarray(samples, dtype=np.float32)


def is_audible(audio: np.ndarray) -> bool:
    samples = np.asarray(audio)
    return bool(samples.size and np.isfinite(samples).all() and np.max(np.abs(samples)) > 1e-5)


def trim_tiny_silence(audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Trim only near-zero edges, at most 20 ms/edge, retaining 2 ms padding.

    This conservative bound avoids mistaking quiet consonants or intended
    pauses for disposable silence. It is not a silence-removal effect.
    """
    if not isinstance(sample_rate, (int, np.integer)) or sample_rate <= 0:
        raise SrtError("Tần số lấy mẫu audio không hợp lệ.")
    samples = _mono(audio)
    if not is_audible(samples):
        raise SrtError("Audio do model tạo không có tín hiệu nghe được.")
    nonzero = np.flatnonzero(np.abs(samples) > 1e-5)
    padding = round(sample_rate * 0.002)
    bound = round(sample_rate * 0.020)
    first = min(bound, max(0, int(nonzero[0]) - padding))
    last_trim = min(bound, max(0, len(samples) - 1 - int(nonzero[-1]) - padding))
    return samples[first:len(samples) - last_trim if last_trim else len(samples)].copy()


def _trim_overflow_quiet_tail(samples: np.ndarray, frames_to_remove: int) -> tuple[np.ndarray, int]:
    """Use only a verified near-zero suffix to reduce otherwise required compression.

    Keep 20 ms after the last sample above -100 dBFS and remove at most the
    outstanding duration deficit. This changes no speech/onset/interior samples;
    it does not rely on VAD guesses and never searches inside the waveform.
    The caller bypasses this operation for uncompressed/slow speech.
    """
    if frames_to_remove <= 0:
        return samples, 0
    audible = np.flatnonzero(np.abs(samples) > 1e-5)
    if not len(audible):
        return samples, 0
    quiet_frames = len(samples) - 1 - int(audible[-1])
    removable = max(0, quiet_frames - round(SAMPLE_RATE * .020))
    removed = min(frames_to_remove, removable)
    if not removed:
        return samples, 0
    return samples[:-removed].copy(), removed


def _resample(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    if sample_rate <= 0 or not isinstance(sample_rate, (int, np.integer)):
        raise SrtError("Tần số lấy mẫu audio không hợp lệ.")
    if sample_rate == SAMPLE_RATE:
        return audio
    from scipy.signal import resample_poly

    common = math.gcd(sample_rate, SAMPLE_RATE)
    result = resample_poly(audio, SAMPLE_RATE // common, sample_rate // common)
    length = round(len(audio) * SAMPLE_RATE / sample_rate)
    return np.ascontiguousarray(result[:length], dtype=np.float32)


def _rubberband(audio: np.ndarray, tempo: float, ffmpeg: Path | str | None) -> np.ndarray:
    """Keep the existing call signature while selecting offline R3 quality.

    This path is also used when the speech stretcher cannot safely fit a cue.
    """
    if not math.isfinite(tempo) or not .01 <= tempo <= 100:
        raise SrtError("Khung SRT quá ngắn: tốc độ cần thiết vượt giới hạn căn tốc độ (100×).")
    try:
        return stretch_speech(audio, SAMPLE_RATE, tempo)
    except RubberBandUnavailable as error:
        raise SrtError("Chưa cài Rubber Band R3 để căn tốc độ SRT với chất lượng cao. Hãy chạy install-rubberband.ps1 rồi thử lại.") from error
    except SpeechSpeedError as error:
        raise SrtError(f"Không căn được tốc độ SRT bằng Rubber Band R3: {error}") from error


def _stretch_cue(samples: np.ndarray, tempo: float, ffmpeg: Path | str | None) -> tuple[np.ndarray, str]:
    # Nearby waveform segments blend well for moderate speech compression.
    # A nearly silent end makes it less likely that the WSOLA timing can push
    # audible samples past the target. Avoid even attempting it on voiced ends.
    if ffmpeg and 1 < tempo <= 1.25 and len(samples) >= SAMPLE_RATE // 2:
        tail = samples[-(SAMPLE_RATE // 100):]
        if np.max(np.abs(tail)) <= 1e-5:
            try:
                fitted = stretch_wsola(samples, SAMPLE_RATE, tempo, str(ffmpeg))
                if np.max(np.abs(fitted)) > 1e-5:
                    return fitted, WSOLA_TEMPO_ENGINE
            except SpeechFitError:
                # Discard the candidate. R3 receives the unchanged input.
                pass
    return _rubberband(samples, tempo, ffmpeg), R3_TEMPO_ENGINE


@dataclass(frozen=True)
class PreparedCue:
    samples: np.ndarray
    start_sample: int
    end_sample: int
    tempo: float
    window_duration: float
    extra_speedup: bool
    engine: str = "unchanged"
    silence_removed_ms: float = 0.0
    tempo_before_pauses: float = 1.0
    edge_smoothed: bool = False


def fit_cue_audio(
    audio: np.ndarray,
    sample_rate: int,
    cue: SrtCue,
    next_start_ms: int | None = None,
    speed: float = 1.0,
    *,
    ffmpeg: Path | str | None = None,
    tempo_method: str = "speech",
) -> PreparedCue:
    if not math.isfinite(speed) or not 0.5 <= speed <= 2.0:
        raise SrtError("Tốc độ ban đầu phải từ 0,5× đến 2,0×.")
    if tempo_method not in {"speech", "r3"}:
        raise SrtError("Bộ căn tốc độ SRT không hợp lệ.")
    samples = _mono(audio)
    samples = trim_tiny_silence(_resample(samples, sample_rate))
    start = cue.start_ms * (SAMPLE_RATE // 1000)
    end_ms = min(cue.end_ms, next_start_ms) if next_start_ms is not None else cue.end_ms
    stop = end_ms * (SAMPLE_RATE // 1000)
    available = stop - start
    if available <= 0:
        raise SrtError(f"Mục SRT {cue.label}: khung đọc phải lớn hơn 0.")
    tempo_before_pauses = max(float(speed), len(samples) / available)
    removed = 0
    if max(float(speed), len(samples) / available) > 1.0:
        # A residual near-zero tail can force an unnecessary stretch;
        # spend only the excess needed to fit at the requested speed and
        # retain a 20 ms tail margin.
        samples, tail_removed = _trim_overflow_quiet_tail(samples, len(samples) - math.floor(available * speed))
        removed += tail_removed
    tempo = max(float(speed), len(samples) / available)
    engine = "unchanged"
    edge_smoothed = False
    if not math.isclose(tempo, 1.0, rel_tol=0, abs_tol=1e-12):
        samples, engine = _stretch_cue(samples, tempo, ffmpeg)
    if not is_audible(samples):
        raise SrtError(f"Mục SRT {cue.label}: audio sau căn tốc độ không có tín hiệu nghe được.")
    if len(samples) > available:
        excess = len(samples) - available
        # Accommodate only a sub-millisecond sample-count rounding tail. Never
        # truncate an overlong word or silently lose an entire cue.
        if excess > SAMPLE_RATE // 1000 or (excess > 1 and np.max(np.abs(samples[available:])) > 1e-5):
            raise SrtError(f"Mục SRT {cue.label}: âm thanh chưa vừa khung; không cắt lời thoại.")
        samples = samples[:available].copy()
    if engine != "unchanged":
        # Suppress a boundary click only when a stretched cue has a meaningful
        # step to/from surrounding silence. The cue's duration and interior
        # remain unchanged; ordinary 1x speech bypasses this operation.
        first, last = float(samples[0]), float(samples[-1])
        samples = smooth_stretched_edges(samples, SAMPLE_RATE)
        edge_smoothed = float(samples[0]) != first or float(samples[-1]) != last
    return PreparedCue(
        samples=samples,
        start_sample=start,
        end_sample=start + len(samples),
        tempo=tempo,
        window_duration=available / SAMPLE_RATE,
        extra_speedup=tempo > speed + 1e-9,
        engine=engine,
        silence_removed_ms=removed / SAMPLE_RATE * 1000,
        tempo_before_pauses=tempo_before_pauses,
        edge_smoothed=edge_smoothed,
    )


def new_timeline(document: SrtDocument, *, max_bytes: int = MAX_TIMELINE_BYTES) -> np.ndarray:
    samples = document.duration_ms * (SAMPLE_RATE // 1000)
    if samples * np.dtype(np.float32).itemsize > max_bytes:
        limit_minutes = max_bytes / np.dtype(np.float32).itemsize / SAMPLE_RATE / 60
        raise SrtError(f"Timeline SRT quá dài cho bộ nhớ (giới hạn khoảng {limit_minutes:.0f} phút). Hãy chia file SRT.")
    try:
        return np.zeros(samples, dtype=np.float32)
    except (MemoryError, ValueError) as error:
        raise SrtError("Không đủ bộ nhớ cho timeline SRT. Hãy chia file SRT.") from error


def place_cue(timeline: np.ndarray, prepared: PreparedCue) -> None:
    if prepared.start_sample < 0 or prepared.end_sample > len(timeline):
        raise SrtError("Audio của mục SRT nằm ngoài timeline.")
    if prepared.end_sample - prepared.start_sample != len(prepared.samples):
        raise SrtError("Số mẫu audio của mục SRT không khớp mốc thời gian.")
    target = timeline[prepared.start_sample:prepared.end_sample]
    if np.any(target != 0):
        raise SrtError("Các mục audio SRT chồng nhau; không trộn đè lời thoại.")
    target[:] = prepared.samples


def export_audio(
    path: Path | str,
    timeline: np.ndarray,
    format: str,
    *,
    ffmpeg: Path | str | None = None,
    true_peak_ceiling_db: float | None = None,
) -> Path:
    destination = Path(path)
    samples = _mono(timeline)
    if not is_audible(samples):
        raise SrtError("Từ chối xuất audio SRT vì không phát hiện tín hiệu nghe được.")
    if true_peak_ceiling_db is not None:
        from voice_studio.audio_peak import attenuate_true_peak
        samples, _, _ = attenuate_true_peak(samples, SAMPLE_RATE, true_peak_ceiling_db)
    positive_peak = float(np.max(samples))
    negative_peak = -float(np.min(samples))
    required_gain = min(1.0, PCM16_CEILING / positive_peak if positive_peak > PCM16_CEILING else 1.0,
                        1.0 / negative_peak if negative_peak > 1.0 else 1.0)
    if required_gain < 1.0:
        # Stretching can create float peaks beyond the PCM range. Apply one
        # constant gain to the whole file, preserving pauses, waveform shape,
        # and relative cue levels. Never hard-clip individual peaks or amplify.
        gain = np.float32(required_gain)
        if float(gain) > required_gain:
            gain = np.nextafter(gain, np.float32(0))
        scaled = samples * gain
        if float(np.max(scaled)) > PCM16_CEILING or float(np.min(scaled)) < -1.0:
            scaled = samples * np.nextafter(gain, np.float32(0))
        samples = scaled
    output_format = format.lower()
    if output_format in {"wav", "flac"}:
        sf.write(destination, samples, SAMPLE_RATE, format=output_format.upper(), subtype="PCM_16")
    elif output_format == "mp3":
        command = [
            find_ffmpeg(ffmpeg), "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
            "-threads", "1", "-f", "f32le", "-ar", str(SAMPLE_RATE), "-ac", "1", "-i", "pipe:0",
            "-c:a", "libmp3lame", "-q:a", "2", "-ar", str(SAMPLE_RATE), "-ac", "1", str(destination),
        ]
        try:
            process = subprocess.run(
                command, input=samples.astype("<f4", copy=False).tobytes(), capture_output=True,
                timeout=max(60, len(samples) / SAMPLE_RATE * 2),
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except subprocess.TimeoutExpired as error:
            raise SrtError("Xuất MP3 quá lâu; vui lòng thử định dạng WAV hoặc FLAC.") from error
        if process.returncode:
            detail = process.stderr.decode("utf-8", errors="replace").strip()[-1200:]
            raise SrtError(f"Không xuất được MP3: {detail}")
    else:
        raise SrtError("Định dạng audio SRT phải là WAV, FLAC hoặc MP3.")
    return destination
