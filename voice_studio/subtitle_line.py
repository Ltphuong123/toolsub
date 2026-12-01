import numpy as np


class OutlinedSubtitleLine:
    """Locate one centered line of bright text with a dark outline."""

    def __init__(self, width, height):
        import cv2

        self.cv = cv2
        scale = min(width / 2560, height / 1440)
        self.outline = np.ones((self._odd(11 * scale),) * 2, np.uint8)
        self.join_characters = np.ones((self._odd(13 * scale), self._odd(45 * scale)), np.uint8)
        self.min_height = max(8, round(32 * scale))
        self.min_width = max(6, round(26 * scale))
        self.center_slack = max(4, round(15 * scale))
        self.padding = max(2, round(4 * scale))

    @staticmethod
    def _odd(size):
        return max(3, round(size) | 1)

    def crop(self, pixels):
        cv = self.cv
        # Bright texture alone changes with the scene. Text has dark pixels beside its strokes.
        dark_nearby = cv.erode(pixels, self.outline)
        strokes = cv.bitwise_and(cv.inRange(pixels, 205, 255), cv.inRange(dark_nearby, 0, 89))
        joined = cv.dilate(strokes, self.join_characters)
        _, _, boxes, _ = cv.connectedComponentsWithStats(joined, connectivity=8)
        height, width = pixels.shape
        middle = width / 2
        boxes = boxes[1:]
        left, _, box_width, box_height, _ = boxes.T
        candidates = boxes[(box_height >= self.min_height) & (box_width >= self.min_width)
                           & (left - self.center_slack <= middle)
                           & (left + box_width + self.center_slack >= middle)]
        if not candidates.size:
            return None
        x, y, w, h, _ = map(int, candidates[candidates[:, 4].argmax()])
        pad = self.padding
        rows = slice(max(0, y - pad), min(height, y + h + pad))
        columns = slice(max(0, x - pad), min(width, x + w + pad))
        original = pixels[rows, columns]
        # At small sizes the outline mask can remove the center of a fine stroke.
        letters = cv.inRange(original, 190, 255) if h <= 48 else strokes[rows, columns]
        return letters, original
