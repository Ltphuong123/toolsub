import errno
import json
import math
import re
import shutil
import sqlite3
import threading
import time
import uuid
from collections import OrderedDict
from contextlib import closing
from io import BytesIO
from pathlib import Path
from urllib.parse import unquote

import anyio
import numpy as np
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field
from starlette.requests import ClientDisconnect

from voice_studio.subtitle_line import OutlinedSubtitleLine


SAMPLE_MS = 500
BRIGHT_TEXT_LUMA = 190
HAN = re.compile(r"[\u3400-\u9fff\U00020000-\U000323af]")
NUMBER_LINE = re.compile(r"(?=[\d\s,.%:/+\-]*\d)[\d\s,.%:/+\-]+")
LUMA_FORMATS = {"yuv420p", "yuv422p", "yuv444p", "yuvj420p", "yuvj422p", "yuvj444p", "nv12", "gray"}
REVIEW_SCORE = 0.65
LINE_REVIEW_SCORE = 0.82
PROGRESS_INTERVAL = 0.6
VIDEO_TYPES = {
    ".mp4": "video/mp4", ".m4v": "video/mp4", ".mov": "video/quicktime",
    ".webm": "video/webm", ".mkv": "video/x-matroska", ".avi": "video/x-msvideo",
    ".ts": "video/mp2t", ".mts": "video/mp2t", ".m2ts": "video/mp2t",
    ".mpg": "video/mpeg", ".mpeg": "video/mpeg", ".flv": "video/x-flv",
    ".wmv": "video/x-ms-wmv", ".3gp": "video/3gpp", ".ogv": "video/ogg",
}


class LocalVideoRequest(BaseModel):
    path: str = Field(min_length=1, max_length=4096)


class VideoSource(BaseModel):
    path: str | None = Field(default=None, min_length=1, max_length=4096)
    upload_id: uuid.UUID | None = None


class PreviewRequest(VideoSource):
    seconds: float = Field(default=0, ge=0, le=1_000_000)


class ScanRequest(VideoSource):
    roi: tuple[float, float, float, float]
    ignore: list[str] = Field(default_factory=list, max_length=32)
    bright_text: bool = False
    displayed_roi: bool = False
    detailed_ocr: bool = False
    outlined_ocr: bool = False


def local_file(value):
    path = Path(value.strip().strip('"'))
    if not path.is_absolute() or str(path).startswith(("\\\\", "//")) or not path.is_file():
        raise HTTPException(400, "Hãy nhập đường dẫn đầy đủ đến một file video trên máy.")
    return path.resolve()


def open_video(path):
    import av

    return av.open(str(path), mode="r", options={"protocol_whitelist": "file"})


def describe_video(path):
    with open_video(path) as container:
        stream = video_stream(container)
        duration_ms = round(stream.duration * stream.time_base * 1000) if stream.duration else 0
        return duration_ms or round((container.duration or 0) / 1000)


def video_stream(container):
    streams = container.streams.video
    if not streams:
        raise ValueError("File không có luồng hình ảnh.")
    return next((stream for stream in streams if not stream.disposition & stream.disposition.attached_pic), streams[0])


def frames_at(container, stream, start_ms):
    origin = stream.start_time or 0
    tick = stream.time_base
    if start_ms:
        container.seek(origin + int(start_ms / 1000 / tick), stream=stream, backward=True)
    stream.thread_type = "AUTO"
    for frame in container.decode(stream):
        if frame.pts is not None:
            frame_ms = round((frame.pts - origin) * tick * 1000)
            if frame_ms >= 0:
                yield frame_ms, frame


def crop_bounds(roi, width, height):
    x1, y1, x2, y2 = roi
    return int(x1 * width), int(y1 * height), math.ceil(x2 * width), math.ceil(y2 * height)


def raw_roi(roi, turns):
    x1, y1, x2, y2 = roi
    if turns == 1:
        return 1 - y2, x1, 1 - y1, x2
    if turns == 2:
        return 1 - x2, 1 - y2, 1 - x1, 1 - y1
    if turns == 3:
        return y1, 1 - x2, y2, 1 - x1
    return roi


def display_turns(frame):
    return round(frame.rotation / 90) % 4


def luma_crop(frame, roi, turns=0):
    if frame.format.name not in LUMA_FORMATS:
        frame = frame.reformat(format="gray")
    x1, y1, x2, y2 = crop_bounds(roi, frame.width, frame.height)
    plane = frame.planes[0]
    pixels = np.frombuffer(plane, dtype=np.uint8).reshape(-1, plane.line_size)
    crop = pixels[y1:y2, x1:x2]
    return np.rot90(crop, turns) if turns else crop


def sample_pixels(pixels):
    height, width = pixels.shape
    return pixels[::max(1, height // 56), ::max(1, width // 512)]


def fingerprint(frame, roi, bright_text, turns):
    sample = sample_pixels(luma_crop(frame, roi, turns))
    if bright_text:
        return (sample >= BRIGHT_TEXT_LUMA).astype(np.int16) * 255
    return sample.astype(np.int16)


def changed(previous, current):
    if previous is None or previous.shape != current.shape:
        return True
    difference = current - previous
    strong_edges = np.abs(np.diff(difference, axis=1)) >= 32
    return np.count_nonzero(strong_edges) >= max(3, strong_edges.size * 0.002)


def subtitle_key(text):
    return re.sub(r"[^\w]", "", text).casefold()


def is_subtitle_text(text, ignored):
    return subtitle_key(text) not in ignored and bool(HAN.search(text) or NUMBER_LINE.fullmatch(text))


def make_reader(detailed=False):
    from rapidocr import LangDet, LangRec, ModelType, OCRVersion, RapidOCR

    return RapidOCR(params={
        "Global.use_cls": False,
        "Global.text_score": 0.32,
        "Global.width_height_ratio": 8 if detailed else 32,
        "EngineConfig.onnxruntime.intra_op_num_threads": 2,
        "EngineConfig.onnxruntime.inter_op_num_threads": 1,
        "Det.lang_type": LangDet.CH,
        "Det.model_type": ModelType.MOBILE,
        "Det.ocr_version": OCRVersion.PPOCRV4,
        # A subtitle strip needs much less artificial enlargement than a page of text.
        "Det.limit_side_len": 736 if detailed else 128,
        "Rec.lang_type": LangRec.CH,
        "Rec.model_type": ModelType.MOBILE,
        "Rec.ocr_version": OCRVersion.PPOCRV4,
    })


def read_frame(reader, frame, roi, ignored, bright_text, turns=0, detail_reader=None):
    if bright_text:
        image = (luma_crop(frame, roi, turns) >= BRIGHT_TEXT_LUMA).astype(np.uint8) * 255
        if not image.any():
            return "", 0
    else:
        x1, y1, x2, y2 = crop_bounds(roi, frame.width, frame.height)
        image = frame.to_ndarray(format="bgr24")[y1:y2, x1:x2]
        if turns:
            image = np.rot90(image, turns)
        image = np.ascontiguousarray(image)
    text, score = recognize_image(reader, image, ignored)
    if detail_reader is not None and score < REVIEW_SCORE:
        detail_text, detail_score = recognize_image(detail_reader(), image, ignored)
        if detail_score > score:
            return detail_text, detail_score
    return text, score


def recognize_image(reader, image, ignored):
    result = reader(image, use_det=True, use_cls=False)
    if result.boxes is None or result.txts is None:
        return "", 0
    words = []
    for box, text, score in zip(result.boxes, result.txts, result.scores):
        text = " ".join(text.split())
        if not is_subtitle_text(text, ignored):
            continue
        words.append((float(np.min(box[:, 0])), text, float(score)))
    words.sort()
    return " ".join(word[1] for word in words), min((word[2] for word in words), default=0)


def recognize_line_image(reader, image, ignored):
    result = reader(image, use_det=False, use_cls=False)
    if result.txts:
        text = " ".join(result.txts[0].split())
        if is_subtitle_text(text, ignored):
            return text, float(result.scores[0])
    return "", 0


def recognize_outlined_line(reader, letters, original, ignored):
    primary = recognize_line_image(reader, letters, ignored)
    if primary[1] >= LINE_REVIEW_SCORE:
        return primary
    alternate = recognize_line_image(reader, original, ignored)
    result = max(primary, alternate, key=lambda match: match[1])
    if 0 < result[1] < LINE_REVIEW_SCORE:
        detected = recognize_image(reader, letters, ignored)
        return max(result, detected, key=lambda match: match[1])
    return result


def update_cues(state, at, text, score):
    cue = state["pending"]
    if cue and subtitle_key(cue[2]) == subtitle_key(text):
        if score > cue[3]:
            cue[2:] = [text, score]
        return
    if cue and at > cue[0]:
        cue[1] = at
        state["cues"].append(cue)
    state["pending"] = [at, at, text, score] if text else None


def timestamp(ms):
    seconds, fraction = divmod(ms, 1000)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02},{fraction:03}"


def format_srt(cues):
    return "".join(
        f"{index}\n{timestamp(start)} --> {timestamp(end)}\n{text}\n\n"
        for index, (start, end, text, _) in enumerate(cues, 1)
    )


def jpeg_frame(frame, size):
    from PIL import Image

    turns = display_turns(frame)
    limit_width, limit_height = size[::-1] if turns % 2 else size
    scale = min(1, limit_width / frame.width, limit_height / frame.height)
    pixels = frame.to_ndarray(format="rgb24", width=max(1, round(frame.width * scale)),
                              height=max(1, round(frame.height * scale)))
    picture = Image.fromarray(np.rot90(pixels, turns))
    output = BytesIO()
    picture.save(output, format="JPEG", quality=84)
    return output.getvalue()


def video_frame_at(path, target):
    with open_video(path) as container:
        stream = video_stream(container)
        frame = None
        for at, frame in frames_at(container, stream, target):
            if at >= target:
                break
        if frame is None:
            raise ValueError("Không tìm thấy khung hình tại thời điểm này.")
        return at, frame


def progress_fields(state):
    pending = state["pending"]
    cues = state["cues"]
    return {
        "cursor_ms": state["cursor_ms"], "duration_ms": state["duration_ms"],
        "count": state["count"] + len(cues), "ocr_calls": state["ocr_calls"],
        "review_count": state["review_count"] + sum(cue[3] < REVIEW_SCORE for cue in cues),
        "frames_scanned": state.get("frames_scanned"), "scan_from_ms": state.get("scan_from_ms", 0),
        "current_text": pending[2] if pending else "",
    }


class ScanProgress:
    def __init__(self, state):
        self.id = state["id"]
        self.started = time.monotonic()
        self.start_cursor = max(0, state["cursor_ms"])
        self.previous_elapsed_ms = state.get("elapsed_ms") or 0
        self.snapshot = None
        self.frame = None

    def elapsed_ms(self):
        return self.previous_elapsed_ms + round((time.monotonic() - self.started) * 1000)

    def publish(self, state, frame):
        self.snapshot = progress_fields(state)
        if frame is not None:
            self.frame = (state["cursor_ms"], frame)

    def live_fields(self):
        fields = dict(self.snapshot or {})
        elapsed_ms = self.elapsed_ms()
        speed = 0
        if fields:
            interval = elapsed_ms - self.previous_elapsed_ms
            if interval >= 1000:
                speed = max(0, fields["cursor_ms"] - self.start_cursor) / interval
        remaining = fields.get("duration_ms", 0) - fields.get("cursor_ms", 0)
        return {
            **fields, "elapsed_ms": elapsed_ms, "speed": speed or None,
            "eta_ms": round(remaining / speed) if speed and remaining > 0 else None,
        }


def scan(state, save, reader, stop, detail_reader=None, publish=None):
    path = Path(state["path"])
    stat = path.stat()
    if [stat.st_size, stat.st_mtime_ns] != state["source"]:
        raise ValueError("Video đã thay đổi. Hãy bắt đầu lượt tách mới.")
    cursor = state["cursor_ms"]
    roi = tuple(state["roi"])
    displayed_roi = state.get("displayed_roi", False)
    turns = None
    crop = roi
    bright_text = state.get("bright_text", False)
    outlined = state.get("outlined_ocr", False)
    line = None
    ignored = {subtitle_key(text) for text in state["ignore"]}
    previous = observed = None
    last_text, last_score = ("", 0)
    sample_slot = -1
    last_ms = cursor
    last_save = time.monotonic()
    last_publish = 0
    last_frame = None
    if state.get("frames_scanned") is None:
        state["frames_scanned"] = 0
        state["scan_from_ms"] = max(0, cursor)
    with open_video(path) as container:
        stream = video_stream(container)
        frame_step = round(1000 / float(stream.average_rate or 25))
        duration_ms = round(stream.duration * stream.time_base * 1000) if stream.duration else 0
        state["duration_ms"] = duration_ms or round((container.duration or 0) / 1000)
        if publish:
            publish(state, None)
        for at, frame in frames_at(container, stream, max(0, cursor)):
            if stop.is_set():
                state["status"] = "paused"
                if publish:
                    publish(state, last_frame)
                save(state)
                return
            if at <= last_ms:
                continue
            if turns is None:
                turns = display_turns(frame) if displayed_roi else 0
                crop = raw_roi(roi, turns)
                if outlined:
                    width, height = (frame.height, frame.width) if turns % 2 else (frame.width, frame.height)
                    line = OutlinedSubtitleLine(width, height)
            line_images = line.crop(luma_crop(frame, crop, turns)) if line else None
            if line:
                current = (sample_pixels(line_images[0]).astype(np.int16) if line_images is not None
                           else np.empty((0, 0), dtype=np.int16))
            else:
                current = fingerprint(frame, crop, bright_text, turns)
            slot = at // SAMPLE_MS
            if slot != sample_slot or changed(previous, current) or changed(observed, current):
                if observed is None or not np.array_equal(observed, current):
                    if line is None:
                        last_text, last_score = read_frame(reader, frame, crop, ignored, bright_text, turns, detail_reader)
                        state["ocr_calls"] += 1
                    elif line_images is not None:
                        last_text, last_score = recognize_outlined_line(reader, *line_images, ignored)
                        state["ocr_calls"] += 1
                    else:
                        last_text, last_score = "", 0
                update_cues(state, at, last_text, last_score)
                observed = current
                sample_slot = slot
            previous = current
            last_ms = at
            state["cursor_ms"] = at
            state["frames_scanned"] += 1
            last_frame = frame
            now = time.monotonic()
            if publish and now - last_publish >= PROGRESS_INTERVAL:
                publish(state, frame)
                last_publish = now
            if now - last_save >= 3:
                save(state)
                last_save = now
    if last_ms < 0:
        raise ValueError("Không đọc được khung hình có mốc thời gian.")
    end = last_ms + max(1, frame_step)
    if duration_ms > last_ms:
        end = duration_ms
    update_cues(state, end, "", 0)
    state["status"] = "done"
    if publish:
        publish(state, last_frame)
    save(state)


def subtitle_router(directory, activity=None):
    router = APIRouter(prefix="/api/video-subtitles")
    lock = threading.Lock()
    activity = activity if activity is not None else threading.Event()
    active = None
    stop = None
    monitor = None
    readers = {}
    uploads = directory / "uploads"
    media_sources = OrderedDict()

    def job_file(job_id):
        return directory / f"{job_id}.sqlite3"

    def upload_info(upload_id):
        try:
            info = json.loads((uploads / f"{upload_id.hex}.json").read_text(encoding="utf-8"))
            path = uploads / f"{upload_id.hex}{info['suffix']}"
            if path.is_file():
                return path, info["name"]
        except FileNotFoundError:
            pass
        raise HTTPException(404, "Bản sao video chưa sẵn sàng. Hãy chọn lại video.")

    def resolve_source(source):
        if source.path and source.upload_id is None:
            path = local_file(source.path)
            return path, path.name
        if source.upload_id is not None and not source.path:
            return upload_info(source.upload_id)
        raise HTTPException(400, "Hãy chọn một video.")

    def remove_upload(upload_id, path):
        path.unlink(missing_ok=True)
        (uploads / f"{upload_id}.json").unlink(missing_ok=True)

    def load(job_id, *, download=False, review=False):
        path = job_file(job_id.hex)
        if not path.is_file():
            raise HTTPException(404, "Không tìm thấy lượt tách phụ đề.")
        with closing(sqlite3.connect(path)) as connection:
            row = connection.execute("SELECT document FROM job WHERE id = 1").fetchone()
            if row is None:
                raise HTTPException(404, "Không tìm thấy lượt tách phụ đề.")
            state = json.loads(row[0])
            state["cues"] = []
            if download and state["status"] == "done":
                query = "SELECT start_ms, end_ms, text, score FROM cues WHERE (? = 0 OR score < ?) ORDER BY id"
                state["cues"] = connection.execute(query, (int(review), REVIEW_SCORE)).fetchall()
            return state

    def save(state):
        directory.mkdir(parents=True, exist_ok=True)
        path = job_file(state["id"])
        metadata = {key: value for key, value in state.items() if key != "cues"}
        cues = state["cues"]
        metadata["count"] = state.get("count", 0) + len(cues)
        metadata["review_count"] = state.get("review_count", 0) + sum(cue[3] < REVIEW_SCORE for cue in cues)
        with closing(sqlite3.connect(path)) as connection, connection:
            connection.execute("CREATE TABLE IF NOT EXISTS job (id INTEGER PRIMARY KEY, document TEXT NOT NULL)")
            connection.execute("""
                CREATE TABLE IF NOT EXISTS cues (
                    id INTEGER PRIMARY KEY, start_ms INTEGER, end_ms INTEGER, text TEXT, score REAL
                )
            """)
            connection.executemany("INSERT INTO cues (start_ms, end_ms, text, score) VALUES (?, ?, ?, ?)", cues)
            connection.execute("INSERT OR REPLACE INTO job VALUES (1, ?)", (json.dumps(metadata, ensure_ascii=False),))
        state.update(metadata)
        cues.clear()

    def view(state):
        status = state["status"]
        if status == "running" and active != state["id"]:
            status = "paused"
        tracker = monitor
        if tracker is not None and tracker.id != state["id"]:
            tracker = None
        fields = progress_fields(state)
        elapsed_ms = state.get("elapsed_ms")
        end = (state["duration_ms"] or state["cursor_ms"]) if status == "done" else state["cursor_ms"]
        scanned = max(0, end - fields["scan_from_ms"])
        average_speed = scanned / elapsed_ms if elapsed_ms and scanned else None
        fields.update(elapsed_ms=elapsed_ms, speed=average_speed, eta_ms=None)
        frame = tracker.frame if tracker else None
        if frame is not None:
            frame_ms = frame[0]
        elif state["cursor_ms"] >= 0 and Path(state["path"]).is_file():
            frame_ms = state["cursor_ms"]
        else:
            frame_ms = None
        phase = None
        if status == "running" and tracker is not None:
            fields.update(tracker.live_fields())
            signal = stop
            phase = "pausing" if signal and signal.is_set() else "scanning" if tracker.snapshot else "opening"
        return {
            "id": state["id"], "status": status, "error": state.get("error"),
            "file": state.get("filename") or Path(state["path"]).name,
            "phase": phase, "frame_ms": frame_ms, "preview_roi": state["roi"] if state.get("displayed_roi") else None,
            **fields,
        }

    def get_reader(detailed):
        if detailed not in readers:
            try:
                readers[detailed] = make_reader(detailed)
            except Exception as error:
                raise RuntimeError(f"Không khởi tạo được mô hình OCR. Hãy chạy install-video-ocr.cmd. {error}") from error
        return readers[detailed]

    def run(state, signal, tracker):
        nonlocal active, stop

        def save_progress(checkpoint):
            checkpoint["elapsed_ms"] = tracker.elapsed_ms()
            save(checkpoint)

        try:
            detailed = state.get("detailed_ocr", False)
            scan(state, save_progress, get_reader(detailed), signal,
                 None if detailed else lambda: get_reader(True), tracker.publish)
            if state["status"] == "done" and state.get("uploaded"):
                try:
                    remove_upload(state["id"], Path(state["path"]))
                except OSError:
                    # The SRT is already saved. Keep the source if Windows still holds it open.
                    pass
        except Exception as error:
            # Keep the last complete checkpoint if recognition failed mid-frame.
            state = load(uuid.UUID(hex=state["id"]))
            state.update(status="failed", error=str(error))
            # The preview must agree with the position a retry will actually resume from.
            tracker.frame = None
            save_progress(state)
        finally:
            with lock:
                active = None
                stop = None
                activity.clear()

    def start(state=None, *, resume_id=None):
        nonlocal active, stop, monitor
        try:
            import rapidocr
            import onnxruntime
        except (ImportError, OSError) as error:
            raise HTTPException(503, "Chưa mở được RapidOCR. Hãy chạy install-video-ocr.cmd rồi thử lại.") from error
        with lock:
            if active is not None:
                raise HTTPException(409, "Đang có một video được tách phụ đề.")
            if resume_id is not None:
                state = load(resume_id)
                if view(state)["status"] not in ("paused", "failed"):
                    raise HTTPException(409, "Lượt tách hiện không thể tiếp tục.")
            elif state.get("uploaded"):
                if job_file(state["id"]).exists():
                    raise HTTPException(409, "Video này đã có lượt tách. Hãy tiếp tục lượt đã lưu.")
                upload_info(uuid.UUID(hex=state["id"]))
            active = state["id"]
            signal = stop = threading.Event()
            tracker = ScanProgress(state)
            if monitor is not None and monitor.id == tracker.id:
                tracker.frame = monitor.frame
            monitor = tracker
            activity.set()
        state.update(status="running", error=None)
        try:
            save(state)
            response = view(state)
            thread = threading.Thread(target=run, args=(state, signal, tracker), daemon=True)
            thread.start()
        except Exception:
            with lock:
                active = None
                stop = None
                activity.clear()
            raise
        return response

    @router.post("/media")
    def register_media(request: LocalVideoRequest):
        path = local_file(request.path)
        content_type = VIDEO_TYPES.get(path.suffix.lower())
        if not content_type:
            raise HTTPException(400, "Định dạng này chỉ hỗ trợ lấy ảnh xem trước.")
        try:
            duration_ms = describe_video(path)
            stat = path.stat()
        except (OSError, ValueError) as error:
            raise HTTPException(400, "Không mở được video để phát.") from error
        token = uuid.uuid4().hex
        with lock:
            media_sources[token] = (path, content_type, stat)
            if len(media_sources) > 32:
                media_sources.popitem(last=False)
        return {"url": f"/api/video-subtitles/media/{token}", "duration_ms": duration_ms}

    @router.api_route("/media/{token}", methods=["GET", "HEAD"])
    def media(token: uuid.UUID):
        with lock:
            source = media_sources.get(token.hex)
            if source is not None:
                media_sources.move_to_end(token.hex)
        if source is None:
            raise HTTPException(404, "Hãy mở lại video.")
        path, content_type, registered_stat = source
        try:
            current_stat = path.stat()
            if (registered_stat.st_size, registered_stat.st_mtime_ns) != (current_stat.st_size, current_stat.st_mtime_ns):
                raise FileNotFoundError(path)
        except OSError as error:
            raise HTTPException(404, "Video đã thay đổi. Hãy mở lại video.") from error
        return FileResponse(path, media_type=content_type, stat_result=current_stat,
                            headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})

    @router.post("/uploads", status_code=201)
    async def upload(request: Request):
        name = unquote(request.headers.get("x-video-name", "")).replace("\\", "/").split("/")[-1].strip()
        suffix = Path(name).suffix.lower()
        if suffix not in VIDEO_TYPES:
            raise HTTPException(415, "Định dạng video chưa được hỗ trợ.")
        expected = request.headers.get("content-length", "")
        expected = int(expected) if expected.isascii() and expected.isdecimal() and len(expected) < 20 else None
        uploads.mkdir(parents=True, exist_ok=True)
        if expected is not None and expected > shutil.disk_usage(uploads).free:
            raise HTTPException(507, "Ổ đĩa không đủ chỗ để chép video. Hãy dùng đường dẫn video.")
        upload_id = uuid.uuid4().hex
        path = uploads / f"{upload_id}{suffix}"
        info = uploads / f"{upload_id}.json"
        received = 0
        complete = False
        try:
            async with await anyio.open_file(path, "xb") as output:
                async for chunk in request.stream():
                    await output.write(chunk)
                    received += len(chunk)
            if not received or (expected is not None and received != expected):
                raise HTTPException(400, "Video chưa được chép đầy đủ.")
            await anyio.to_thread.run_sync(describe_video, path)
            info.write_text(json.dumps({"name": name, "suffix": suffix}, ensure_ascii=False), encoding="utf-8")
            complete = True
        except ClientDisconnect:
            return Response(status_code=499)
        except OSError as error:
            if error.errno == errno.ENOSPC or shutil.disk_usage(uploads).free < 1024 * 1024:
                raise HTTPException(507, "Không đủ chỗ để chép video. Hãy dùng đường dẫn video.") from error
            raise HTTPException(400, "Không mở được video đã chọn.") from error
        except ValueError as error:
            raise HTTPException(400, "Không tìm thấy hình ảnh trong video đã chọn.") from error
        finally:
            if not complete:
                remove_upload(upload_id, path)
        return {"upload_id": upload_id}

    @router.delete("/uploads/{upload_id}", status_code=204)
    def discard(upload_id: uuid.UUID):
        with lock:
            if active == upload_id.hex or job_file(upload_id.hex).exists():
                raise HTTPException(409, "Lượt tách đang giữ video này.")
            path, _ = upload_info(upload_id)
            remove_upload(upload_id.hex, path)
        return Response(status_code=204)

    @router.post("/preview")
    def preview(request: PreviewRequest):
        path, _ = resolve_source(request)
        try:
            _, frame = video_frame_at(path, round(request.seconds * 1000))
            content = jpeg_frame(frame, (1024, 768))
        except Exception as error:
            raise HTTPException(400, f"Không mở được ảnh xem trước. {error}") from error
        return Response(content, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @router.post("/jobs", status_code=202)
    def create(request: ScanRequest):
        x1, y1, x2, y2 = request.roi
        if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1 and x2 - x1 >= 0.025 and y2 - y1 >= 0.01):
            raise HTTPException(400, "Hãy khoanh một vùng có đủ cả chiều rộng và chiều cao của dòng phụ đề.")
        path, filename = resolve_source(request)
        stat = path.stat()
        return start({
            "id": request.upload_id.hex if request.upload_id else uuid.uuid4().hex,
            "path": str(path), "filename": filename, "uploaded": request.upload_id is not None,
            "source": [stat.st_size, stat.st_mtime_ns],
            "roi": request.roi, "ignore": request.ignore, "bright_text": request.bright_text,
            "displayed_roi": request.displayed_roi, "detailed_ocr": request.detailed_ocr and not request.outlined_ocr,
            "outlined_ocr": request.outlined_ocr,
            "cursor_ms": -1, "duration_ms": 0,
            "cues": [], "pending": None, "ocr_calls": 0, "frames_scanned": 0, "elapsed_ms": 0,
        })

    @router.get("/jobs/{job_id}")
    def status(job_id: uuid.UUID):
        return view(load(job_id))

    @router.get("/jobs/{job_id}/frame")
    def scan_frame(job_id: uuid.UUID):
        tracker = monitor
        live = tracker.frame if tracker is not None and tracker.id == job_id.hex else None
        try:
            if live is not None:
                at, frame = live
            else:
                state = load(job_id)
                path = Path(state["path"])
                stat = path.stat()
                if state["cursor_ms"] < 0 or [stat.st_size, stat.st_mtime_ns] != state["source"]:
                    raise ValueError("Chưa có ảnh tại mốc đã quét.")
                at, frame = video_frame_at(path, state["cursor_ms"])
            jpeg = jpeg_frame(frame, (800, 560))
        except (OSError, ValueError) as error:
            raise HTTPException(404, "Chưa có khung hình để theo dõi lượt tách này.") from error
        return Response(jpeg, media_type="image/jpeg", headers={
            "Cache-Control": "no-store", "X-Frame-Ms": str(at),
        })

    @router.post("/jobs/{job_id}/resume", status_code=202)
    def resume(job_id: uuid.UUID):
        return start(resume_id=job_id)

    @router.post("/jobs/{job_id}/pause", status_code=202)
    def pause(job_id: uuid.UUID):
        with lock:
            if active != job_id.hex or stop is None:
                raise HTTPException(409, "Lượt tách hiện không chạy.")
            stop.set()
        return {"id": job_id.hex}

    @router.get("/jobs/{job_id}/srt")
    def download(job_id: uuid.UUID, review: bool = False):
        state = load(job_id, download=True, review=review)
        if state["status"] != "done":
            raise HTTPException(409, "Lượt tách chưa hoàn tất.")
        filename = "phu-de-can-kiem-tra.srt" if review else "phu-de-tieng-trung.srt"
        return Response(format_srt(state["cues"]), media_type="application/x-subrip; charset=utf-8",
                        headers={"Content-Disposition": f'attachment; filename="{filename}"'})

    return router
