import importlib.util
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from urllib.parse import quote

import av
import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient

from voice_studio import video_subtitles as subtitles
from voice_studio.subtitle_line import OutlinedSubtitleLine


class VideoSubtitleTests(unittest.TestCase):
    def test_fast_changes_survive_pause_and_resume(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1] / ".runtime") as folder:
            path = Path(folder) / "rapid.mkv"
            with av.open(str(path), "w") as video:
                stream = video.add_stream("ffv1", rate=25)
                stream.width, stream.height, stream.pix_fmt = 160, 90, "yuv420p"
                for index in range(20):
                    pixels = np.zeros((90, 160), dtype=np.uint8)
                    if index < 9:
                        offset = 10 + 30 * (index // 3)
                        pixels[65:85, offset:offset + 10] = 255
                    frame = av.VideoFrame.from_ndarray(pixels, format="gray")
                    for packet in stream.encode(frame):
                        video.mux(packet)
                for packet in stream.encode():
                    video.mux(packet)

            stat = path.stat()
            state = {
                "path": str(path), "source": [stat.st_size, stat.st_mtime_ns], "ignore": [],
                "roi": (0, 0.65, 1, 1), "cursor_ms": -1, "pending": None, "cues": [], "ocr_calls": 0,
            }
            stop = threading.Event()
            texts = {10: "甲", 40: "乙", 70: "丙"}

            def recognize(_reader, frame, roi, _ignored, _bright, _turns, _detail_reader):
                locations = np.flatnonzero(subtitles.luma_crop(frame, roi).max(axis=0) > 200)
                if not locations.size:
                    return "", 0
                text = texts[locations[0]]
                if text == "乙":
                    stop.set()
                return text, 0.9

            with patch.object(subtitles, "read_frame", side_effect=recognize):
                subtitles.scan(state, lambda _: None, None, stop)
                self.assertEqual(state["status"], "paused")
                self.assertEqual(state["cursor_ms"], 120)
                self.assertEqual(state["frames_scanned"], 4)
                subtitles.scan(state, lambda _: None, None, threading.Event())

            self.assertEqual(state["status"], "done")
            self.assertEqual(state["frames_scanned"], 20)
            self.assertEqual([cue[:3] for cue in state["cues"]],
                             [[0, 120, "甲"], [120, 240, "乙"], [240, 360, "丙"]])
            self.assertLess(state["ocr_calls"], 20)

    def test_srt_timestamps_beyond_ten_hours(self):
        self.assertEqual(subtitles.format_srt([[36_000_001, 36_000_042, "你好", 0.9]]),
                         "1\n10:00:00,001 --> 10:00:00,042\n你好\n\n")

    def test_local_media_seek_and_staged_video_preview(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1] / ".runtime") as folder:
            root = Path(folder)
            path = root / "视频.mp4"
            with av.open(str(path), "w") as video:
                stream = video.add_stream("mpeg4", rate=25)
                stream.width, stream.height, stream.pix_fmt = 160, 90, "yuv420p"
                pixels = np.zeros((90, 160), dtype=np.uint8)
                for packet in stream.encode(av.VideoFrame.from_ndarray(pixels, format="gray")):
                    video.mux(packet)
                for packet in stream.encode():
                    video.mux(packet)
            data = path.read_bytes()
            directory = root / "jobs"
            app = FastAPI()
            app.include_router(subtitles.subtitle_router(directory))
            api = "/api/video-subtitles"
            with TestClient(app) as client:
                media = client.post(f"{api}/media", json={"path": str(path)})
                self.assertEqual(media.status_code, 200, media.text)
                url = media.json()["url"]
                byte_range = client.get(url, headers={"Range": "bytes=4-15"})
                self.assertEqual(byte_range.status_code, 206)
                self.assertEqual(byte_range.content, data[4:16])
                self.assertEqual(client.head(url).headers["accept-ranges"], "bytes")
                self.assertFalse(directory.exists())

                uploaded = client.post(f"{api}/uploads", content=data, headers={"X-Video-Name": quote(path.name)})
                self.assertEqual(uploaded.status_code, 201, uploaded.text)
                upload_id = uploaded.json()["upload_id"]
                source = {"upload_id": upload_id}
                preview = client.post(f"{api}/preview", json=source)
                self.assertEqual(preview.status_code, 200, preview.text[:100] if not preview.is_success else "")
                self.assertEqual(preview.headers["content-type"], "image/jpeg")
                self.assertEqual(client.delete(f"{api}/uploads/{upload_id}").status_code, 204)
                self.assertEqual(list((directory / "uploads").iterdir()), [])
                self.assertEqual(client.post(f"{api}/preview", json=source).status_code, 404)

    def test_display_rectangle_maps_back_to_raw_frame(self):
        pixels = np.zeros((64, 96), dtype=np.uint8)
        pixels[16:32, 48:72] = 200
        displayed = (0.25, 0.25, 0.5, 0.5)
        frame = av.VideoFrame.from_ndarray(pixels, format="gray")
        rotated_crop = subtitles.luma_crop(frame, subtitles.raw_roi(displayed, 1), 1)
        self.assertEqual(rotated_crop.shape, (24, 16))
        self.assertTrue(np.all(rotated_crop == 200))

    def test_weak_ocr_uses_detailed_retry_and_blank_mask_needs_no_model(self):
        roi = (0, 0, 1, 1)
        box = np.array([[0, 0], [10, 0], [10, 10], [0, 10]])

        def output(text, score):
            return SimpleNamespace(boxes=[box], txts=[text], scores=[score])

        fast = Mock(side_effect=[output("您好", 0.5), output("你好", 0.95)])
        detail = Mock(return_value=Mock(return_value=output("你好", 0.9)))
        frame = av.VideoFrame.from_ndarray(np.full((32, 64), 220, dtype=np.uint8), format="gray")
        self.assertEqual(subtitles.read_frame(fast, frame, roi, set(), True, detail_reader=detail), ("你好", 0.9))
        self.assertEqual(subtitles.read_frame(fast, frame, roi, set(), True, detail_reader=detail), ("你好", 0.95))
        blank = av.VideoFrame.from_ndarray(np.zeros((32, 64), dtype=np.uint8), format="gray")
        self.assertEqual(subtitles.read_frame(fast, blank, roi, set(), True, detail_reader=detail), ("", 0))
        detail.assert_called_once()
        self.assertEqual(fast.call_count, 2)

    @unittest.skipUnless(importlib.util.find_spec("cv2"), "requires the video OCR dependencies")
    def test_outline_line_rejects_side_text_and_still_finds_wide_middle_text(self):
        pixels = np.full((120, 640), 30, dtype=np.uint8)
        pixels[62:85, 520:620] = 240
        detector = OutlinedSubtitleLine(640, 360)
        self.assertIsNone(detector.crop(pixels))
        for left in range(172, 454, 23):
            pixels[60:86, left:left+16] = 245
        line = detector.crop(pixels)
        self.assertIsNotNone(line)
        letters, _ = line
        self.assertLess(letters.shape[1], 320)
        self.assertGreater(letters.shape[1], 285)

    def test_punctuation_signals_do_not_become_numeric_subtitles(self):
        self.assertFalse(subtitles.is_subtitle_text("/.", set()))
        self.assertTrue(subtitles.is_subtitle_text("12.5%", set()))
        self.assertTrue(subtitles.is_subtitle_text("嗯", set()))

    def test_live_progress_combines_checkpoint_and_unsaved_results(self):
        checkpoint = {
            "id": "scan", "cursor_ms": 1000, "elapsed_ms": 4000, "duration_ms": 8000,
            "count": 3, "ocr_calls": 5, "review_count": 1, "frames_scanned": 25,
            "cues": [], "pending": None,
        }
        with patch.object(subtitles.time, "monotonic", side_effect=[100, 102]):
            tracker = subtitles.ScanProgress(checkpoint)
            frame = object()
            tracker.publish({
                **checkpoint, "cursor_ms": 5000, "frames_scanned": 125, "ocr_calls": 8,
                "cues": [[1000, 3000, "你好", 0.5]], "pending": [3000, 3000, "再见", 0.83],
            }, frame)
            report = tracker.live_fields()
        self.assertEqual(tracker.frame, (5000, frame))
        self.assertEqual(report["elapsed_ms"], 6000)
        self.assertEqual(report["speed"], 2)
        self.assertEqual(report["eta_ms"], 1500)
        self.assertEqual((report["count"], report["review_count"]), (4, 2))
        self.assertEqual(report["current_text"], "再见")
