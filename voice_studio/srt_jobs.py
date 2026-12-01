"""Persistent, cooperative SRT queue using the application's shared TTS worker.

The shared worker reserves the GPU for one run. CPU timing overlaps inference
while the Nano worker streams speech in subtitle order.
"""
from __future__ import annotations

import copy
import json
import logging
import re
import shutil
import threading
import time
import uuid
from collections import Counter, deque
from concurrent.futures import Executor, ThreadPoolExecutor
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
from fastapi import HTTPException

from voice_studio.srt_audio import SRT_TEMPO_ENGINE, SRT_TEMPO_LABEL, export_audio, fit_cue_audio, new_timeline, parse_srt, place_cue

log = logging.getLogger(__name__)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _identifier(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[a-f0-9]{32}", value):
        raise HTTPException(404, "Không tìm thấy dữ liệu SRT.")
    return value


class _Cancelled(Exception):
    pass


class SrtService:
    """Store queue metadata separately from exported audio/SRT bundles.

    ``prepare_run`` reserves the shared GPU worker and yields a function that
    streams (waveform, sample_rate) pairs in subtitle order.
    """

    def __init__(self, root: Path, executor: Executor, get_voice: Callable, *,
                 prepare_run: Callable, ffmpeg: Path | str | None = None,
                 output_directory: Path | str | None = None):
        self.root = Path(root).resolve()
        self.inputs = self.root / "inputs"
        self.runs_directory = self.root / "runs"
        self.results_directory = self.root / "results"
        for directory in (self.inputs, self.runs_directory, self.results_directory):
            directory.mkdir(parents=True, exist_ok=True)
        self.output_directory = Path(output_directory or self.root / "outputs").resolve()
        self.executor = executor
        self.get_voice = get_voice
        self.ffmpeg = ffmpeg
        self.prepare_run = prepare_run
        self.lock = threading.RLock()
        self.files: list[dict] = []
        self.runs: dict[str, dict] = {}
        self.events: dict[str, threading.Event] = {}
        self._restore()

    @staticmethod
    def _write(path: Path, value):
        temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        try:
            temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

    def _save_queue(self):
        self._write(self.root / "queue.json", self.files)

    def _save_run(self, run: dict):
        # Preserve per-file progress after successful files leave the queue.
        # Copies protect old runs when a failed file is retried later.
        snapshots = {row["id"]: row for row in run.get("files", [])}
        file_ids = run["file_ids"]
        selected = set(file_ids)
        snapshots.update((row["id"], copy.deepcopy(row)) for row in self.files if row["id"] in selected)
        run["files"] = [snapshots[file_id] for file_id in file_ids if file_id in snapshots]
        self._write(self.runs_directory / f"{run['id']}.json", run)

    def _restore(self):
        path = self.root / "queue.json"
        if path.is_file():
            try:
                rows = json.loads(path.read_text(encoding="utf-8"))
                for row in rows:
                    _identifier(row["id"])
                    if row["status"] == "running":
                        row.update(status="cancelled", message="Ứng dụng đã khởi động lại; có thể chạy tiếp.")
                    self.files.append(row)
                self._save_queue()
            except (OSError, ValueError, KeyError, TypeError, HTTPException):
                log.exception("Could not restore SRT queue")
        for path in self.runs_directory.glob("*.json"):
            try:
                _identifier(path.stem)
                run = json.loads(path.read_text(encoding="utf-8"))
                if run["id"] != path.stem:
                    continue
                if run["status"] in {"queued", "running"}:
                    run.update(status="cancelled", message="Lượt chạy dừng khi ứng dụng khởi động lại.", finished_at=_now())
                    self._save_run(run)
                elif "files" not in run:
                    self._save_run(run)
                self.runs[run["id"]] = run
            except (OSError, ValueError, KeyError, TypeError, HTTPException):
                log.warning("Could not restore SRT run: %s", path)
        # Migrate old completed entries after copying them into run history.
        # Uploaded sources and exported results remain available.
        if any(row["status"] == "completed" for row in self.files):
            self.files = [row for row in self.files if row["status"] != "completed"]
            self._save_queue()

    @property
    def active_run_id(self) -> str | None:
        with self.lock:
            return next((run["id"] for run in self.runs.values() if run["status"] in {"queued", "running"}), None)

    def active_voice_ids(self) -> set[str]:
        with self.lock:
            return {run["settings"]["voice_id"] for run in self.runs.values()
                    if run["status"] in {"queued", "running"}}

    def list_files(self) -> list[dict]:
        with self.lock:
            return copy.deepcopy(self.files)

    def add_file(self, filename: str, data: bytes) -> dict:
        filename = str(filename).replace("\\", "/").rsplit("/", 1)[-1]
        if not filename.lower().endswith(".srt") or len(filename) > 255:
            raise HTTPException(400, "Hãy chọn file có đuôi .srt.")
        if len(data) > 10 * 1024 * 1024:
            raise HTTPException(413, "File SRT vượt quá 10 MB.")
        try:
            document = parse_srt(data)
        except (ValueError, UnicodeError) as error:
            raise HTTPException(400, str(error)) from error
        row = {"id": uuid.uuid4().hex, "filename": filename, "status": "queued",
               "cue_count": len(document.cues), "duration": document.duration_ms / 1000,
               "current": 0, "total": len(document.cues), "message": "Đang chờ chạy.",
               "created_at": _now(), "result_id": None, "error": None}
        with self.lock:
            (self.inputs / f"{row['id']}.srt").write_bytes(data)
            self.files.append(row)
            self._save_queue()
            return copy.deepcopy(row)

    def remove_file(self, file_id: str) -> dict:
        _identifier(file_id)
        with self.lock:
            row = self._file(file_id)
            if any(file_id in run["file_ids"] for run in self.runs.values()
                   if run["status"] in {"queued", "running"}):
                raise HTTPException(409, "Hãy dừng lượt chạy trước khi bỏ file khỏi hàng đợi.")
            self.files.remove(row)
            self._save_queue()
            # An uploaded copy and any published bundle deliberately remain.
            return {"deleted": file_id}

    def _file(self, file_id: str) -> dict:
        _identifier(file_id)
        row = next((item for item in self.files if item["id"] == file_id), None)
        if row is None:
            raise HTTPException(404, "File này không còn trong hàng đợi.")
        return row

    def create_run(self, settings: dict) -> dict:
        settings = copy.deepcopy(settings)
        try:
            speed = float(settings.get("speed", 1))
        except (ValueError, TypeError) as error:
            raise HTTPException(400, "Tốc độ phải từ 0.5× đến 2.0×.") from error
        if not .5 <= speed <= 2:
            raise HTTPException(400, "Tốc độ phải từ 0.5× đến 2.0×.")
        audio_format = settings.get("audio_format", settings.get("format", "wav"))
        if audio_format not in {"wav", "flac", "mp3"}:
            raise HTTPException(400, "Định dạng âm thanh phải là WAV, FLAC hoặc MP3.")
        if settings.get("read_mode", "faithful") not in {"fast", "balanced", "faithful"}:
            raise HTTPException(400, "Chế độ đọc không hợp lệ.")
        # Old clients still use the sole SRT profile, including full prompt text.
        settings["read_mode"] = "faithful"
        if settings.get("synthesis_backend", "nano") != "nano":
            raise HTTPException(400, "Cách sinh giọng không hợp lệ.")
        concurrency = settings.get("nano_concurrency", 2)
        if type(concurrency) is not int or concurrency not in {2, 3, 4}:
            raise HTTPException(400, "Nano chỉ hỗ trợ lựa chọn 2, 3 hoặc 4 câu song song.")
        settings["nano_concurrency"] = concurrency
        settings.pop("quality_retries", None)
        # Ignore the removed option in settings from older clients.
        settings.pop("rerun_completed", None)
        settings.setdefault("synthesis_backend", "nano")
        if settings.get("tempo_method", "speech") not in {"speech", "r3"}:
            raise HTTPException(400, "Cấu hình căn tốc độ SRT không hợp lệ.")
        settings.pop("reduce_pauses", None)
        settings.update(speed=speed, audio_format=audio_format, tempo_method="speech",
                        tempo_engine=SRT_TEMPO_ENGINE)
        directory = settings.get("output_directory") or self.output_directory
        try:
            output = Path(directory).expanduser().resolve()
            output.mkdir(parents=True, exist_ok=True)
            if not output.is_dir():
                raise OSError("Đường dẫn không phải thư mục.")
        except (OSError, ValueError, TypeError) as error:
            raise HTTPException(400, f"Không mở được thư mục lưu: {error}") from error
        settings["output_directory"] = str(output)
        voice = copy.deepcopy(self.get_voice(settings.get("voice_id", "")))
        with self.lock:
            if self.active_run_id:
                raise HTTPException(409, "Đang có một lượt SRT chạy. Hãy đợi hoặc bấm Dừng.")
            requested = settings.get("file_ids")
            if requested is not None:
                if not isinstance(requested, list):
                    raise HTTPException(400, "Danh sách file SRT không hợp lệ.")
                for file_id in requested:
                    self._file(file_id)
                requested = set(requested)
            rows = [row for row in self.files if row["status"] != "completed"
                    and (requested is None or row["id"] in requested)]
            if not rows:
                raise HTTPException(400, "Không có file đang chờ, lỗi hoặc đã hủy để chạy.")
            for row in rows:
                row.update(status="queued", current=0, error=None, message="Đang chờ trong lượt chạy.")
            run = {"id": uuid.uuid4().hex, "status": "queued", "message": "Đang chờ bộ đọc sẵn sàng.",
                   "settings": settings, "voice_name": voice.get("name", ""),
                   "file_ids": [row["id"] for row in rows], "current_file_id": None,
                   "current_file_index": 0, "total_files": len(rows), "completed_files": 0,
                   "failed_files": 0, "current": 0, "total": sum(row["total"] for row in rows),
                   "logs": [], "created_at": _now(), "cancel_requested": False}
            self.runs[run["id"]] = run
            self.events[run["id"]] = threading.Event()
            self._save_queue()
            self._save_run(run)
            try:
                self.executor.submit(self._execute, run["id"], voice)
            except Exception as error:
                run.update(status="failed", message="Chưa khởi chạy được bộ đọc.", finished_at=_now())
                self._save_run(run)
                raise HTTPException(503, run["message"]) from error
            return self.get_run(run["id"])

    def get_run(self, run_id: str) -> dict:
        _identifier(run_id)
        with self.lock:
            if run_id not in self.runs:
                raise HTTPException(404, "Không tìm thấy lượt chạy SRT.")
            result = copy.deepcopy(self.runs[run_id])
            return result

    def cancel_run(self, run_id: str) -> dict:
        _identifier(run_id)
        with self.lock:
            run = self.runs.get(run_id)
            if run is None:
                raise HTTPException(404, "Không tìm thấy lượt chạy SRT.")
            if run["status"] in {"queued", "running"}:
                self.events[run_id].set()
                run.update(cancel_requested=True, message="Đang dừng sau công đoạn hiện tại…")
                if run["status"] == "queued":
                    run.update(status="cancelled", finished_at=_now(), message="Đã dừng; các file chưa chạy vẫn chờ.")
                self._save_run(run)
            return self.get_run(run_id)

    def check_cancelled(self, run_id: str):
        """Allow the injected synthesizer to stop between long-cue chunks."""
        _identifier(run_id)
        with self.lock:
            event = self.events.get(run_id)
            if event is None:
                raise HTTPException(404, "Không tìm thấy lượt chạy SRT đang hoạt động.")
        self._check(event)

    def report_status(self, run_id: str, message: str):
        with self.lock:
            run = self.runs[run_id]
            run["message"] = message
            self._record(run, message)
            self._save_run(run)

    def history(self) -> list[dict]:
        results = []
        for path in self.results_directory.glob("*.json"):
            try:
                results.append(self.get_result(path.stem))
            except (HTTPException, OSError, ValueError):
                continue
        return sorted(results, key=lambda item: item["created_at"], reverse=True)

    def get_result(self, result_id: str) -> dict:
        _identifier(result_id)
        path = self.results_directory / f"{result_id}.json"
        try:
            if path.resolve() != path.absolute():
                raise ValueError("Linked result metadata")
            result = json.loads(path.read_text(encoding="utf-8"))
            if result["id"] != result_id:
                raise ValueError("Incorrect result ID")
            folder = Path(result["folder"])
            if folder.resolve() != folder.absolute() or not folder.is_dir():
                raise ValueError("Missing or linked result directory")
            for key, suffix in (("audio_path", f".{result['audio_format']}"), ("srt_path", ".srt")):
                output = Path(result[key])
                if (output.resolve() != output.absolute() or output.parent != folder
                        or output.name != f"srt_{result_id[:12]}{suffix}" or not output.is_file()):
                    raise ValueError("Unsafe or missing result file")
            return result
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise HTTPException(404, "Không tìm thấy cặp kết quả SRT.") from error

    @staticmethod
    def _check(event: threading.Event):
        if event.is_set():
            raise _Cancelled()

    def _record(self, run: dict, message: str):
        logs = run["logs"]
        logs.append(message)
        if len(logs) > 1000:
            del logs[:-1000]

    def _execute(self, run_id: str, voice: dict):
        started = time.perf_counter()
        stack, exit_error = ExitStack(), None
        final_status, final_message = "failed", "Chưa hoàn tất lượt chạy."
        with self.lock:
            run = self.runs[run_id]
            event = self.events[run_id]
            if event.is_set():
                return
            run.update(status="running", started_at=_now(), message="Đang xử lý phụ đề.")
            self._save_run(run)
        try:
            before = time.perf_counter()
            stream_cues = stack.enter_context(self.prepare_run(voice, {**run["settings"], "_run_id": run_id}))
            run["backend_setup_seconds"] = time.perf_counter() - before
            for index, file_id in enumerate(run["file_ids"], 1):
                self._check(event)
                with self.lock:
                    row = self._file(file_id)
                    row.update(status="running", current=0, error=None, message="Đang sinh giọng đọc.")
                    run.update(current_file_id=file_id, current_file_index=index)
                    self._save_queue()
                    self._save_run(run)
                try:
                    result = self._process_file(row, run, voice, event, stream_cues)
                    with self.lock:
                        row.update(status="completed", result_id=result["id"], current=row["total"],
                                   message="Đã hoàn tất audio và SRT.", finished_at=_now())
                        run["completed_files"] += 1
                        self._save_run(run)
                        self.files.remove(row)
                except _Cancelled:
                    with self.lock:
                        row.update(status="cancelled", message="Đã hủy; kết quả tạm đã được dọn.")
                    raise
                except Exception as error:
                    if event.is_set():
                        with self.lock:
                            row.update(status="cancelled", message="Đã hủy; kết quả tạm đã được dọn.")
                        raise _Cancelled() from error
                    log.exception("SRT file failed: %s", row["filename"])
                    with self.lock:
                        row.update(status="failed", error=str(error), message=str(error))
                        run["failed_files"] += 1
                        self._record(run, f"{row['filename']}: lỗi — {error}")
                finally:
                    with self.lock:
                        self._save_queue()
                        self._save_run(run)
            final_status = "failed" if run["failed_files"] else "completed"
            final_message = "Lượt chạy đã xong; có file lỗi cần kiểm tra." if run["failed_files"] else "Đã hoàn tất hàng đợi."
        except _Cancelled as error:
            exit_error = error
            final_status, final_message = "cancelled", "Đã dừng; kết quả hoàn tất được giữ, các file chưa chạy vẫn chờ."
        except Exception as error:
            exit_error = error
            log.exception("SRT run failed")
            final_status, final_message = "failed", str(error)
        finally:
            before = time.perf_counter()
            try:
                stack.__exit__(type(exit_error) if exit_error else None, exit_error, None)
            except Exception as error:
                log.exception("Could not restore the SRT backend")
                final_status, final_message = "failed", f"Không khôi phục được backend: {error}"
            with self.lock:
                run.update(status=final_status, message=final_message, finished_at=_now(), current_file_id=None,
                           timings={"setup": run.get("backend_setup_seconds", 0),
                                    "restore": time.perf_counter() - before, "total": time.perf_counter() - started})
                self._save_queue()
                self._save_run(run)

    @staticmethod
    def _folder_stem(filename: str) -> str:
        stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", Path(filename).stem).strip(" .")[:150] or "phu_de"
        if stem.split(".", 1)[0].upper() in {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}:
            stem = f"_{stem}"
        return stem

    def _process_file(self, row: dict, run: dict, voice: dict, event: threading.Event, stream_cues: Callable) -> dict:
        started = time.perf_counter()
        settings = run["settings"]
        source = self.inputs / f"{_identifier(row['id'])}.srt"
        if source.resolve() != source.absolute():
            raise ValueError("Không đọc file SRT qua liên kết ngoài thư mục dữ liệu.")
        document = parse_srt(source.read_bytes())
        timeline = new_timeline(document)
        self._check(event)
        pending = deque()
        completion_lock = threading.Lock()
        completion_error = None
        accepting_completions = True
        model_seconds = tempo_seconds = 0.0
        sped_up = 0
        max_tempo = 0.0
        max_before_pauses = 0.0
        silence_removed_ms = 0.0
        smoothed_cues = 0
        engines_used: Counter[str] = Counter()
        with self.lock:
            self._record(run, f"Căn tốc độ SRT: {SRT_TEMPO_LABEL} · WSOLA hoặc R3 · giữ nguyên mốc.")

        def prepare(audio, rate, cue, next_start):
            self._check(event)
            before = time.perf_counter()
            prepared = fit_cue_audio(audio, rate, cue, next_start, speed=settings["speed"], ffmpeg=self.ffmpeg,
                                     tempo_method=settings["tempo_method"])
            self._check(event)
            return prepared, time.perf_counter() - before

        def finish_oldest():
            nonlocal tempo_seconds, sped_up, max_tempo, max_before_pauses, silence_removed_ms, smoothed_cues
            number, future = pending.popleft()
            prepared, elapsed = future.result()
            self._check(event)
            place_cue(timeline, prepared)
            tempo_seconds += elapsed
            sped_up += int(prepared.extra_speedup)
            max_tempo = max(max_tempo, prepared.tempo)
            max_before_pauses = max(max_before_pauses, prepared.tempo_before_pauses)
            silence_removed_ms += prepared.silence_removed_ms
            smoothed_cues += int(prepared.edge_smoothed)
            engines_used[prepared.engine] += 1
            with self.lock:
                row.update(current=number, message=f"Đã xử lý {number}/{len(document.cues)} mục SRT.")
                run["current"] += 1
                run["message"] = f"{row['filename']}: {number}/{len(document.cues)} mục SRT"
                self._record(run, f"{row['filename']} · {number}/{len(document.cues)} · "
                             f"{prepared.start_sample / 48000:.3f}–{prepared.end_sample / 48000:.3f}s · "
                             f"tốc độ {prepared.tempo:.3f}× · {prepared.engine} · "
                             f"đuôi yên đã rút {prepared.silence_removed_ms:.0f}ms · trước tối ưu {prepared.tempo_before_pauses:.3f}×"
                             + (" · làm mượt biên câu" if prepared.edge_smoothed else ""))
                self._save_queue()
                self._save_run(run)

        def publish_ready(_future=None):
            # A fit may finish while the shared worker is generating the next
            # cue. Publish it immediately instead of waiting for four GPU
            # results. Serialize timeline writes and preserve subtitle order
            # when the two CPU workers finish in a different order.
            nonlocal completion_error
            with completion_lock:
                if not accepting_completions or completion_error is not None:
                    return
                try:
                    while pending and pending[0][1].done():
                        finish_oldest()
                except BaseException as error:
                    # Future callbacks cannot raise back into the GPU worker.
                    # Re-raise there before more work or a bundle is published.
                    completion_error = error

        def wait_for_capacity(*, drain=False):
            while True:
                with completion_lock:
                    if completion_error is not None:
                        raise completion_error
                    if not pending or (not drain and len(pending) < 4):
                        return
                    future = pending[0][1]
                # Do not hold the publication lock while waiting: callbacks
                # also need it to advance the queue.
                future.result()
                publish_ready()

        def generated_cues():
            nonlocal model_seconds
            callback_settings = {**settings, "_run_id": run["id"]}
            stream = iter(stream_cues([cue.text for cue in document.cues], voice, callback_settings))
            try:
                for index, cue in enumerate(document.cues):
                    self._check(event)
                    wait_for_capacity()
                    before = time.perf_counter()
                    try:
                        audio, rate = next(stream)
                    except StopIteration as error:
                        raise ValueError("Nano trả về thiếu câu SRT.") from error
                    model_seconds += time.perf_counter() - before
                    yield index, cue, audio, rate
                # Drain the final acknowledgment before exporting a file.
                try:
                    next(stream)
                except StopIteration:
                    pass
                else:
                    raise ValueError("Nano trả về thừa câu SRT.")
            finally:
                close = getattr(stream, "close", None)
                if close is not None:
                    close()

        # CPU timing overlaps generation on Nano's GPU worker.
        source_cues = generated_cues()
        with ThreadPoolExecutor(max_workers=2, thread_name_prefix="srt-tempo") as tempo_pool:
            try:
                for index, cue, audio, rate in source_cues:
                    self._check(event)
                    next_start = document.cues[index + 1].start_ms if index + 1 < len(document.cues) else None
                    future = tempo_pool.submit(prepare, np.asarray(audio), rate, cue, next_start)
                    with completion_lock:
                        pending.append((index + 1, future))
                    future.add_done_callback(publish_ready)
                    wait_for_capacity()
                wait_for_capacity(drain=True)
            finally:
                try:
                    source_cues.close()
                finally:
                    with completion_lock:
                        accepting_completions = False
                        remaining = [future for _, future in pending]
                    for future in remaining:
                        future.cancel()
        self._check(event)
        export_started = time.perf_counter()
        output = Path(settings["output_directory"])
        if output.resolve() != output.absolute():
            raise ValueError("Thư mục lưu đã thay đổi hoặc trở thành liên kết; hãy chọn lại.")
        result_id = uuid.uuid4().hex
        temporary = output / f".tmp-srt-{result_id}"
        temporary.mkdir()
        filename = f"srt_{result_id[:12]}"
        audio_name = f"{filename}.{settings['audio_format']}"
        srt_name = f"{filename}.srt"
        metadata = self.results_directory / f"{result_id}.json"
        published = False
        try:
            export_audio(temporary / audio_name, timeline, settings["audio_format"], ffmpeg=self.ffmpeg,
                         true_peak_ceiling_db=-1.0)
            self._check(event)
            (temporary / srt_name).write_text(document.formatted_srt(), encoding="utf-8")
            self._check(event)
            stem = self._folder_stem(row["filename"])
            number = 1
            while True:
                candidate = output / (stem if number == 1 else f"{stem}_{number}")
                if candidate.exists():
                    number += 1
                    continue
                self._check(event)
                export_seconds = time.perf_counter() - export_started
                result = {"id": result_id, "file_id": row["id"], "run_id": run["id"],
                          "filename": row["filename"], "folder": str(candidate),
                          "audio_path": str(candidate / audio_name), "srt_path": str(candidate / srt_name),
                          "audio_format": settings["audio_format"], "duration": document.duration_ms / 1000,
                          "sample_rate": 48000, "cue_count": len(document.cues), "sped_up_cues": sped_up,
                          "tempo_engine": settings["tempo_engine"], "max_tempo": max_tempo,
                          "max_tempo_before_pauses": max_before_pauses, "silence_removed_ms": silence_removed_ms,
                          "true_peak_ceiling_db": -1.0,
                          "smoothed_cues": smoothed_cues,
                          "tempo_engines_used": dict(engines_used),
                          "voice_id": settings["voice_id"], "voice_name": voice.get("name", ""),
                          "synthesis_backend": settings.get("synthesis_backend", "nano"),
                          "speed": settings["speed"], "settings": copy.deepcopy(settings), "created_at": _now(),
                          "timings": {"total": time.perf_counter() - started, "model": model_seconds,
                                      "setup": run.get("backend_setup_seconds", 0),
                                      "tempo": tempo_seconds, "export": export_seconds}}
                # Commit the index before exposing the bundle. History verifies
                # that both final files exist, so this record is invisible until
                # rename succeeds. A metadata failure cannot orphan a published
                # pair, and a process crash immediately after rename is recoverable.
                self._write(metadata, result)
                self._check(event)
                try:
                    temporary.rename(candidate)
                    published = True
                    break
                except FileExistsError:
                    number += 1
            with self.lock:
                self._record(run, f"{row['filename']}: {sped_up}/{len(document.cues)} mục cần tăng tốc thêm; "
                             f"Total {result['timings']['total']:.2f}s · model {model_seconds:.2f}s · "
                             f"tempo {tempo_seconds:.2f}s · export {export_seconds:.2f}s")
            return result
        finally:
            if not published:
                metadata.unlink(missing_ok=True)
            # Only delete a temporary directory created by this invocation,
            # after checking its resolved location. Published bundles are kept.
            if temporary.exists() and temporary.resolve().parent == output.resolve() and temporary.resolve() == temporary.absolute():
                shutil.rmtree(temporary)
