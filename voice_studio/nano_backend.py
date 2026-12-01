"""Run Nano in its own Python environment while the shared TTS worker is reserved."""
from __future__ import annotations

from contextlib import contextmanager
import json
import logging
import os
from pathlib import Path
import queue
import subprocess
import tempfile
import threading
import time
import uuid

import httpx
import numpy as np
import soundfile as sf

log = logging.getLogger(__name__)


def nano_available(root):
    root = Path(root)
    return (os.name == "nt" and (root / ".venv-nano/Scripts/python.exe").is_file()
            and (root / "tools/nanovllm-voxcpm/nanovllm_voxcpm").is_dir()
            and (root / "nano_trial/srt_worker.py").is_file())


class NanoSrtSession:
    def __init__(self, root, reference, voice, settings, mode, split_text, check, progress,
                 *, restore_backend=True, engine_capacity=None):
        self.root = Path(root)
        self.reference, self.voice, self.settings = reference, voice, settings
        self.mode, self.split_text, self.check, self.progress = mode, split_text, check, progress
        self.process = self.reader = self.work = self.stderr = None
        self.events = queue.Queue()
        self.restore_required = False
        self.closed = False
        self.runtime = self.root / ".runtime"
        self.restore_backend = restore_backend
        self.concurrency = settings.get("nano_concurrency", 2)
        if type(self.concurrency) is not int or self.concurrency not in {2, 3, 4}:
            raise ValueError("Nano chỉ hỗ trợ lựa chọn 2, 3 hoặc 4 câu song song.")
        self.engine_capacity = self.concurrency if engine_capacity is None else engine_capacity
        if type(self.engine_capacity) is not int or not self.concurrency <= self.engine_capacity <= 4:
            raise ValueError("Dung lượng Nano phải từ số câu đã chọn đến 4.")

    def _switch(self, action):
        self.runtime.mkdir(exist_ok=True)
        # Start-Process can leave pipe handles inherited by the long-lived
        # backend on Windows. Files let us wait for PowerShell itself to exit.
        with (self.runtime / "srt-backend-switch.log").open("w+", encoding="utf-8", errors="replace") as output:
            result = subprocess.run(
                ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                 str(self.root / "nano_trial/switch-backend.ps1"), "-Action", action],
                cwd=self.root, stdout=output, stderr=subprocess.STDOUT,
                timeout=60, creationflags=subprocess.CREATE_NO_WINDOW,
            )
            output.seek(0)
            details = output.read()[-1500:]
        if result.returncode:
            raise RuntimeError(f"Không {('dừng' if action == 'Stop' else 'khởi động lại')} được backend: {details}")

    def _read_events(self, path):
        with path.open("w", encoding="utf-8") as output:
            for line in self.process.stdout:
                output.write(line)
                output.flush()
                if line.startswith("NANO_EVENT "):
                    try:
                        self.events.put(json.loads(line[len("NANO_EVENT "):]))
                    except ValueError:
                        log.exception("Invalid Nano response")

    def _send(self, value):
        self.check()
        if self.closed or self.process.poll() is not None:
            raise RuntimeError("Nano đã dừng. Xem log .runtime/srt-nano-*.error.log.")
        self.process.stdin.write(json.dumps(value, ensure_ascii=False) + "\n")
        self.process.stdin.flush()

    def _receive(self, timeout):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self.check()
            try:
                event = self.events.get(timeout=.25)
            except queue.Empty:
                if self.process.poll() is not None:
                    raise RuntimeError("Nano đã dừng. Xem log .runtime/srt-nano-*.error.log.")
                continue
            if event["type"] == "error":
                raise RuntimeError(f"Nano-vLLM: {event['message']}")
            return event
        raise TimeoutError("Nano-vLLM xử lý quá thời gian; hãy kiểm tra VRAM và log .runtime/srt-nano-*.error.log.")

    def _exchange(self, value, timeout):
        self._send(value)
        return self._receive(timeout)

    def __enter__(self):
        try:
            if not nano_available(self.root):
                raise RuntimeError("Chưa cài Nano-vLLM. Chạy install-nano-vllm.ps1 trước.")
            self.check()
            self.progress("Đang chuyển sang Nano-vLLM và giải phóng VRAM…")
            self._switch("Stop")
            self.restore_required = self.restore_backend
            self.check()
            self.runtime.mkdir(exist_ok=True)
            self.work = Path(tempfile.mkdtemp(prefix="srt-nano-", dir=self.runtime))
            self.stderr = self.work.with_suffix(".error.log").open("w", encoding="utf-8")
            environment = {**os.environ, "PYTHONUTF8": "1", "HF_HUB_OFFLINE": "1",
                           "TRITON_CACHE_DIR": str(self.runtime / "nano-triton"),
                           "TORCHINDUCTOR_CACHE_DIR": str(self.runtime / "nano-inductor")}
            self.process = subprocess.Popen(
                [str(self.root / ".venv-nano/Scripts/python.exe"), "-u", str(self.root / "nano_trial/srt_worker.py")],
                cwd=self.root, env=environment, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=self.stderr, text=True, encoding="utf-8", bufsize=1,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            self.reader = threading.Thread(target=self._read_events, args=(self.work.with_suffix(".log"),), daemon=True)
            self.reader.start()
            self.progress("Đang nạp Nano-vLLM, giọng mẫu và chuẩn bị kernel/CUDA Graph…")
            event = self._exchange({"model": str(self.root / "pretrained_models/VoxCPM2"),
                                   "reference": str(self.reference) if self.reference is not None else None,
                                   "transcript": self.voice.get("transcript", ""),
                                   "steps": self.mode["dit_steps"], "use_prompt_text": self.mode["use_prompt_text"],
                                   "cfg": self.settings["cfg_value"], "seed": self.settings["seed"],
                                   "concurrency": self.concurrency,
                                   "engine_capacity": self.engine_capacity,
                                   "work_directory": str(self.work)}, 300)
            if event["type"] != "ready":
                raise RuntimeError("Nano chưa sẵn sàng sinh âm thanh.")
            self.progress(f"Nano-vLLM sẵn sàng · sinh liên tục tối đa {self.concurrency} câu song song.")
            return self
        except BaseException:
            self.close(force=True)
            raise

    def configure(self, reference, voice, settings, mode, check, progress):
        """Reconfigure an idle worker without reloading its model or graph pool."""
        if mode["dit_steps"] != self.mode["dit_steps"]:
            raise ValueError("Đổi số bước sinh cần chuẩn bị lại phiên Nano.")
        concurrency = settings.get("nano_concurrency", 2)
        if type(concurrency) is not int or not 2 <= concurrency <= self.engine_capacity:
            raise ValueError("Số câu song song vượt dung lượng phiên Nano.")
        self.check, self.progress = check, progress
        event = self._exchange({"op": "configure", "reference": str(reference) if reference is not None else None,
                                "transcript": voice.get("transcript", ""),
                                "use_prompt_text": mode["use_prompt_text"],
                                "cfg": settings["cfg_value"], "seed": settings["seed"],
                                "concurrency": concurrency}, 300)
        if event != {"type": "configured"}:
            raise RuntimeError("Nano chưa cập nhật xong giọng mẫu và cấu hình.")
        self.reference, self.voice, self.settings, self.mode = reference, dict(voice), dict(settings), dict(mode)
        self.concurrency = concurrency

    def synthesize_batch(self, texts, voice, settings):
        event = self._exchange({"id": uuid.uuid4().hex, "items": [self.split_text(text) for text in texts]}, 330)
        if event["type"] != "audio" or len(event["paths"]) != len(texts):
            raise RuntimeError("Nano trả về số câu không hợp lệ.")
        return [self._read_audio(path) for path in event["paths"]]

    def _read_audio(self, value):
        path = Path(value)
        if path.resolve().parent != self.work.resolve() or path.resolve() != path.absolute():
            raise RuntimeError("Nano trả về đường dẫn ngoài lượt chạy.")
        audio, rate = sf.read(path, dtype="float32")
        if rate != 48000 or audio.ndim != 1 or not len(audio) or not np.isfinite(audio).all():
            raise RuntimeError("Âm thanh Nano không hợp lệ.")
        path.unlink()
        return audio, rate

    def iter_synthesize(self, texts, voice, settings):
        command_id = uuid.uuid4().hex
        completed = False
        try:
            self._send({"op": "stream", "id": command_id, "items": [self.split_text(text) for text in texts]})
            for index in range(len(texts)):
                event = self._receive(330)
                if event.get("type") != "cue" or event.get("id") != command_id or event.get("index") != index:
                    raise RuntimeError("Nano trả về sai thứ tự câu hoặc lượt chạy.")
                yield self._read_audio(event["path"])
                self._send({"op": "ack", "id": command_id, "index": index})
            event = self._receive(330)
            if event != {"type": "done", "id": command_id, "count": len(texts)}:
                raise RuntimeError("Nano chưa hoàn tất toàn bộ file SRT.")
            completed = True
        finally:
            if not completed:
                # An interrupted stream cannot be reused by the next file.
                self.close(force=True)

    def close(self, force=False):
        if self.closed:
            return
        self.closed = True
        try:
            if self.process:
                if self.process.poll() is None:
                    if not force:
                        self.process.stdin.close()
                        try:
                            self.process.wait(timeout=35)
                        except subprocess.TimeoutExpired:
                            force = True
                    if force and self.process.poll() is None:
                        subprocess.run(["taskkill", "/PID", str(self.process.pid), "/T", "/F"],
                                       capture_output=True, timeout=20, creationflags=subprocess.CREATE_NO_WINDOW)
                        self.process.wait(timeout=20)
                if self.reader:
                    self.reader.join(timeout=5)
                for stream in (self.process.stdin, self.process.stdout):
                    stream.close()
            if self.stderr:
                self.stderr.close()
            if self.work and self.work.resolve() == self.work.absolute() and self.work.parent.resolve() == self.runtime.resolve():
                for path in self.work.iterdir():
                    if path.is_file() and path.resolve().parent == self.work.resolve():
                        path.unlink()
                self.work.rmdir()
        finally:
            if self.restore_required:
                self.restore_required = False
                self.progress("Đang khởi động lại backend thường…")
                self._switch("Start")
                deadline = time.monotonic() + 45
                while time.monotonic() < deadline:
                    try:
                        if httpx.get("http://127.0.0.1:8808/", timeout=2).status_code == 200:
                            break
                    except httpx.HTTPError:
                        pass
                    time.sleep(.3)
                else:
                    raise RuntimeError("Backend thường chưa khởi động lại. Chạy start-voxcpm.ps1 để mở lại.")

    def __exit__(self, kind, error, traceback):
        self.close(force=kind is not None)


class NanoRuntime:
    """Own one Nano worker across runs, serialized with the app's GPU executor.

    The operation lock is separate from the status lock, so status requests do
    not wait for model loading or a complete SRT run. Callers normally already
    share the app's single-worker executor; the lock also protects shutdown.
    """

    def __init__(self, root, split_text):
        self.root, self.split_text = Path(root), split_text
        self._lock = threading.RLock()
        self._status_lock = threading.Lock()
        self._shutdown = threading.Event()
        self._worker = None
        self._warmed_worker = None
        self._configured_key = None
        self._closed = False
        self._standard_started = False
        self._status = {"state": "idle", "message": "Nano-vLLM đang chờ chuẩn bị.", "pid": None}

    def _update(self, **values):
        with self._status_lock:
            self._status.update(values)

    def snapshot(self):
        with self._status_lock:
            worker = self._worker
            if self._status["state"] == "ready" and not self._worker_is_alive(worker):
                # poll() is a nonblocking local process check. Never take the
                # operation lock or tear down files/processes in an API read.
                self._status.update(state="idle", message="Nano-vLLM đã dừng; sẽ chuẩn bị lại khi cần.",
                                    pid=None, voice_id=None, read_mode=None, steps=None,
                                    nano_concurrency=None, has_reference=False)
            return dict(self._status)

    def _progress(self, message, report=None):
        values = {"message": message}
        if message.startswith("Đang nạp Nano"):
            values["state"] = "warming"
        self._update(**values)
        if report is not None:
            report(message)

    @staticmethod
    def _noop():
        pass

    @staticmethod
    def _key(reference, voice, settings, mode):
        if reference is None:
            fingerprint = None
        else:
            path = Path(reference).resolve()
            details = path.stat()
            fingerprint = (str(path), details.st_size, details.st_mtime_ns,
                           details.st_ctime_ns, details.st_dev, details.st_ino)
        return (fingerprint, voice.get("transcript", ""), mode["use_prompt_text"],
                settings["cfg_value"], settings["seed"], settings.get("nano_concurrency", 2))

    @staticmethod
    def _worker_is_alive(worker):
        return (worker is not None and not worker.closed
                and worker.process is not None and worker.process.poll() is None)

    def _alive(self):
        return self._worker_is_alive(self._worker)

    def _drop(self, *, force=False):
        worker, self._worker = self._worker, None
        self._warmed_worker = None
        self._configured_key = None
        if worker is not None:
            # Persistent ownership never starts the ordinary backend on close.
            worker.restore_required = False
            worker.close(force=force)
        self._update(pid=None, voice_id=None, read_mode=None, steps=None, nano_concurrency=None, has_reference=False)

    def _idle(self):
        if self._worker is not None:
            self._worker.check = self._noop
            self._worker.progress = self._progress

    def _prepare(self, reference, voice, settings, mode, check, progress):
        key = self._key(reference, voice, settings, mode)
        if self._alive() and self._worker.mode["dit_steps"] != mode["dit_steps"]:
            progress("Đang chuẩn bị Nano cho chế độ đọc mới…")
            self._drop()
        if not self._alive():
            self._drop(force=True)
            self._standard_started = False
            self._update(state="loading", message="Đang chuẩn bị Nano-vLLM…")
            self._worker = NanoSrtSession(
                self.root, reference, dict(voice), dict(settings), dict(mode), self.split_text,
                check, lambda message: self._progress(message, progress),
                restore_backend=False, engine_capacity=4,
            )
            self._worker.__enter__()
        else:
            self._worker.check, self._worker.progress = check, lambda message: self._progress(message, progress)
            if key != self._configured_key:
                self._update(state="warming", message="Đang cập nhật giọng mẫu và cấu hình Nano…")
                progress("Đang cập nhật giọng mẫu và cấu hình Nano…")
                self._worker.configure(reference, voice, settings, mode, check, self._worker.progress)
        self._configured_key = key
        self._update(pid=getattr(self._worker.process, "pid", None), steps=mode["dit_steps"],
                     nano_concurrency=settings.get("nano_concurrency", 2), voice_id=voice.get("id"),
                     read_mode=settings.get("read_mode"), has_reference=reference is not None)
        return self._worker

    def preload(self, reference, voice, settings, mode):
        """Load and warm first-cue decoding once, on the shared GPU executor.

        A short batch exercises the selected simultaneous decode shape before
        reporting readiness. Its WAVs are consumed/deleted by synthesize_batch;
        nothing is added to voice/history stores. Real requests still carry
        their own explicit seed and full reference unchanged.
        """
        with self.session(reference, voice, settings, mode, _preload=True) as worker:
            if reference is not None and self._warmed_worker is not worker:
                self._update(state="warming", message="Đang chạy thử Nano để chuẩn bị câu đầu…")
                worker.synthesize_batch(["Xin chào."] * settings.get("nano_concurrency", 2), voice or {}, settings)
                self._warmed_worker = worker
        return self.snapshot()

    @contextmanager
    def session(self, reference, voice, settings, mode, check=None, progress=None, *, _preload=False):
        requested_check, progress = check or self._noop, progress or (lambda message: None)

        def check():
            if self._shutdown.is_set():
                raise RuntimeError("Nano-vLLM đang đóng cùng ứng dụng.")
            requested_check()

        while not self._lock.acquire(timeout=.25):
            check()
        try:
            # Check before touching an already healthy idle worker. A queued run
            # cancelled while acquiring the lock must not evict that worker.
            check()
            if self._closed:
                raise RuntimeError("Nano-vLLM đã đóng cùng ứng dụng.")
            try:
                worker = self._prepare(reference, voice or {}, settings, mode, check, progress)
                self._update(state="warming" if _preload else "busy",
                             message="Đang hoàn tất chuẩn bị Nano-vLLM…" if _preload else "Nano-vLLM đang sinh giọng đọc.")
                yield worker
            except BaseException as error:
                try:
                    self._drop(force=True)
                finally:
                    self._update(state="error", message=str(error) or "Phiên Nano đã dừng; sẽ chuẩn bị lại ở lượt tiếp theo.")
                raise
            else:
                if self._alive():
                    if not _preload:
                        self._warmed_worker = worker
                    self._idle()
                    self._update(state="ready", message="Nano-vLLM đã sẵn sàng." if reference is not None else "Nano-vLLM đã sẵn sàng; hãy chọn giọng đọc.")
                else:
                    self._drop(force=True)
                    self._update(state="idle", message="Nano-vLLM sẽ chuẩn bị lại ở lượt tiếp theo.")
        finally:
            self._lock.release()

    def release_for_standard(self):
        """Yield GPU ownership for ordinary reading/design; keep it until needed."""
        with self._lock:
            if self._closed:
                raise RuntimeError("Nano-vLLM đã đóng cùng ứng dụng.")
            self._drop()
            if self._standard_started:
                try:
                    self._standard_started = httpx.get("http://127.0.0.1:8808/", timeout=2).status_code == 200
                except httpx.HTTPError:
                    self._standard_started = False
            if not self._standard_started:
                self._update(state="released", message="Đang chuyển GPU sang đọc văn bản/tạo giọng…")
                controller = NanoSrtSession(
                    self.root, None, {}, {"cfg_value": 2, "seed": 42},
                    {"dit_steps": 10, "use_prompt_text": True}, self.split_text,
                    self._noop, self._progress, restore_backend=False,
                )
                try:
                    controller._switch("Start")
                    deadline = time.monotonic() + 45
                    while time.monotonic() < deadline:
                        try:
                            if httpx.get("http://127.0.0.1:8808/", timeout=2).status_code == 200:
                                break
                        except httpx.HTTPError:
                            pass
                        time.sleep(.3)
                    else:
                        raise RuntimeError("Backend đọc văn bản chưa sẵn sàng. Xem log .runtime/server-error.log.")
                except BaseException as error:
                    self._update(state="error", message=str(error))
                    raise
                self._standard_started = True
            self._update(state="released", message="GPU đang dùng cho đọc văn bản/tạo giọng; Nano sẽ chuẩn bị lại khi đọc SRT.")

    def close(self):
        """Close the owned Nano process at application shutdown, without restore."""
        # Wake a loading/warming _receive loop before waiting for its operation
        # lock; a stalled preload must not defer shutdown for its full timeout.
        self._shutdown.set()
        with self._lock:
            self._closed = True
            try:
                self._drop(force=True)
            finally:
                self._update(state="idle", message="Nano-vLLM đã đóng.")
