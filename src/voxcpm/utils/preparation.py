"""Prepare the shared model ahead of requests without overlapping GPU jobs."""
from functools import wraps
import logging
import threading
import time

log = logging.getLogger(__name__)


def serialized_inference(function):
    @wraps(function)
    def serialized(self, *args, **kwargs):
        with self.preparation.inference_lock:
            return function(self, *args, **kwargs)
    return serialized


class ModelPreparation:
    def __init__(self):
        self.inference_lock = threading.RLock()
        self._lock = threading.Lock()
        self._thread = None
        self._status = {"state": "idle", "message": "Mô hình sẽ nạp ở lần đọc đầu.", "seconds": 0.0}

    def status(self):
        with self._lock:
            value = dict(self._status)
        if value.get("started") is not None and value["state"] in {"loading", "warming"}:
            value["seconds"] = time.perf_counter() - value.pop("started")
        else:
            value.pop("started", None)
        return value

    def update(self, state, message):
        with self._lock:
            self._status.update(state=state, message=message)

    def start(self, prepare):
        with self._lock:
            if self._thread is not None:
                return False
            self._status.update(state="loading", message="Đang nạp mô hình trước khi đọc…", started=time.perf_counter())
            self._thread = threading.Thread(target=self._run, args=(prepare,), name="voxcpm-preload", daemon=True)
            self._thread.start()
            return True

    def _run(self, prepare):
        try:
            with self.inference_lock:
                prepare()
            self.update("ready", "Mô hình và CUDA Graph đã sẵn sàng.")
        except Exception as error:
            log.exception("Background model preparation failed; normal requests can retry")
            self.update("error", f"Chuẩn bị trước chưa hoàn tất; lần đọc sẽ thử lại: {error}")
        finally:
            with self._lock:
                self._status["seconds"] = time.perf_counter() - self._status["started"]
