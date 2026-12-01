"""Bounded CPU-only listening previews, independent of saved speech and SRTs."""
from __future__ import annotations

import hashlib
import json
import math
import re
import threading
import uuid
from collections import OrderedDict
from concurrent.futures import Future
from pathlib import Path

import numpy as np
import soundfile as sf

from voice_studio.speech_speed import RubberBandUnavailable, SpeechSpeedError, stretch_speech


ENGINE_VERSION = "rubberband-r3-offline-preview-1"
MAX_AUDIO_BYTES = 256 * 1024 * 1024
PCM16_CEILING = 32767 / 32768
_CACHE_NAME = re.compile(r"preview_[a-f0-9]{64}\.wav")


class SpeedPreviewCache:
    """Coalesce identical previews and allow at most two concurrent stretches.

    The application resolves trusted source paths before calling this service.
    Every preview is generated from that original, never from another preview.
    Speed 1 returns the untouched source. All other previews play at browser
    rate 1; downloads and the saved SRT timeline continue to use original files.
    """

    def __init__(self, root: Path, *, stretch=stretch_speech,
                 max_entries: int = 12, max_bytes: int = 512 * 1024 * 1024):
        if max_entries < 1 or max_bytes < 44:
            raise ValueError("Giới hạn bộ đệm nghe thử không hợp lệ.")
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.stretch = stretch
        self.max_entries = max_entries
        self.max_bytes = max_bytes
        self.lock = threading.RLock()
        self.slots = threading.BoundedSemaphore(2)
        self.pending: dict[str, Future] = {}
        self.entries: OrderedDict[str, Path] = OrderedDict()
        # Reuse completed cache entries from the previous application process.
        # Foreign files and links are never enrolled or deleted by eviction.
        paths = [path for path in self.root.glob("preview_*.wav")
                 if _CACHE_NAME.fullmatch(path.name) and self._safe_cache_path(path) and path.is_file()]
        for path in sorted(paths, key=lambda item: item.stat().st_mtime_ns):
            self.entries[path.stem.removeprefix("preview_")] = path
        with self.lock:
            self._evict()

    def _safe_cache_path(self, path: Path) -> bool:
        return (path.parent == self.root and bool(_CACHE_NAME.fullmatch(path.name))
                and path.resolve() == path.absolute())

    @staticmethod
    def _fingerprint(source: Path) -> tuple[int, int]:
        try:
            stat = source.stat()
            if not source.is_file():
                raise OSError("Source is not a regular file")
            return stat.st_mtime_ns, stat.st_size
        except OSError as error:
            raise SpeechSpeedError("Không mở được audio gốc để nghe thử.") from error

    def _evict(self, protected: str | None = None):
        sizes = {}
        for key, path in list(self.entries.items()):
            if not self._safe_cache_path(path) or not path.is_file():
                self.entries.pop(key, None)
                continue
            sizes[key] = path.stat().st_size
        total = sum(sizes.values())
        for key in list(self.entries):
            if len(self.entries) <= self.max_entries and total <= self.max_bytes:
                break
            if key == protected:
                continue
            path = self.entries[key]
            try:
                # This is an exact generated file, never a source directory.
                if self._safe_cache_path(path):
                    path.unlink(missing_ok=True)
            except OSError:
                # A player may currently hold the WAV open on Windows. Keep
                # its entry and try eviction again after the next request.
                continue
            self.entries.pop(key, None)
            total -= sizes.get(key, 0)

    def get_preview(self, source: Path, speed: float) -> Path:
        if (isinstance(speed, bool) or not isinstance(speed, (int, float, np.number))
                or not math.isfinite(speed) or not .5 <= speed <= 2):
            raise SpeechSpeedError("Tốc độ nghe thử phải từ 0,5× đến 2,0×.")
        try:
            source = Path(source).resolve(strict=True)
        except (OSError, ValueError) as error:
            raise SpeechSpeedError("Không tìm thấy audio gốc để nghe thử.") from error
        fingerprint = self._fingerprint(source)
        if float(speed) == 1:
            return source
        if source.parent == self.root and _CACHE_NAME.fullmatch(source.name):
            raise SpeechSpeedError("Hãy chỉnh tốc độ từ audio gốc, không dùng bản nghe thử làm nguồn.")
        raw_key = json.dumps([str(source), *fingerprint, float(speed), ENGINE_VERSION], ensure_ascii=False)
        key = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()
        with self.lock:
            path = self.entries.get(key)
            if path is not None and self._safe_cache_path(path) and path.is_file():
                self.entries.move_to_end(key)
                return path
            future = self.pending.get(key)
            owner = future is None
            if owner:
                future = Future()
                self.pending[key] = future
        if not owner:
            return future.result()
        temporary = None
        try:
            with self.slots:
                if self._fingerprint(source) != fingerprint:
                    raise SpeechSpeedError("Audio gốc vừa thay đổi; hãy chọn lại tốc độ nghe.")
                info = sf.info(source)
                if (info.frames < 1 or info.channels < 1 or info.frames * info.channels * 4 > MAX_AUDIO_BYTES
                        or info.frames / float(speed) * 4 > MAX_AUDIO_BYTES):
                    raise SpeechSpeedError("Audio quá dài cho bộ nhớ nghe thử; hãy dùng đoạn ngắn hơn.")
                audio, sample_rate = sf.read(source, dtype="float32", always_2d=False)
                if audio.ndim == 2:
                    audio = audio.mean(axis=1, dtype=np.float32)
                if audio.ndim != 1 or not len(audio) or not np.isfinite(audio).all():
                    raise SpeechSpeedError("Audio gốc không có dữ liệu hợp lệ để nghe thử.")
                preview = np.asarray(self.stretch(audio, sample_rate, float(speed)), dtype=np.float32)
                if (preview.ndim != 1 or not len(preview) or preview.nbytes > MAX_AUDIO_BYTES
                        or not np.isfinite(preview).all()):
                    raise SpeechSpeedError("Bản nghe thử có dữ liệu audio không hợp lệ.")
                peak = float(np.max(np.abs(preview)))
                if peak > PCM16_CEILING:
                    # Uniform gain only on overload; no compressor, EQ, or
                    # repeated clipping. Normal-level samples stay unchanged.
                    gain = np.float32(PCM16_CEILING / peak)
                    scaled = preview * gain
                    if float(np.max(np.abs(scaled))) > PCM16_CEILING:
                        scaled = preview * np.nextafter(gain, np.float32(0))
                    preview = scaled
                if self._fingerprint(source) != fingerprint:
                    raise SpeechSpeedError("Audio gốc vừa thay đổi; hãy chọn lại tốc độ nghe.")
                temporary = self.root / f".preview-{uuid.uuid4().hex}.tmp.wav"
                sf.write(temporary, preview, sample_rate, format="WAV", subtype="PCM_16")
                if temporary.stat().st_size > self.max_bytes:
                    raise SpeechSpeedError("Bản nghe thử vượt giới hạn bộ đệm; hãy dùng audio ngắn hơn.")
                if self._fingerprint(source) != fingerprint:
                    raise SpeechSpeedError("Audio gốc vừa thay đổi; hãy chọn lại tốc độ nghe.")
                destination = self.root / f"preview_{key}.wav"
                if not self._safe_cache_path(destination):
                    raise SpeechSpeedError("Đường dẫn bộ đệm nghe thử không an toàn.")
                temporary.replace(destination)
                temporary = None
                with self.lock:
                    self.entries[key] = destination
                    self.entries.move_to_end(key)
                    self._evict(protected=key)
                    future.set_result(destination)
                return destination
        except BaseException as error:
            if isinstance(error, (OSError, RuntimeError)) and not isinstance(error, RubberBandUnavailable):
                error = SpeechSpeedError(f"Không tạo được bản nghe thử: {error}")
            with self.lock:
                future.set_exception(error)
            raise error
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
            with self.lock:
                self.pending.pop(key, None)
