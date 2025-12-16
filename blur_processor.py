import cv2

class BlurProcessor:
    def __init__(self, mode="gaussian"):
        self.mode = mode  # "gaussian" | "mosaic" | "off"

    def set_mode(self, mode):
        self.mode = mode

    def _apply_gaussian(self, roi):
        return cv2.GaussianBlur(roi, (31, 31), 15)

    def _apply_mosaic(self, roi, pixel_size=12):
        h, w = roi.shape[:2]
        # küçült → büyüt (nearest) = mozaik
        small = cv2.resize(roi, (max(1, w // pixel_size), max(1, h // pixel_size)),
                           interpolation=cv2.INTER_LINEAR)
        mosaic = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
        return mosaic

    def apply_blur(self, frame, faces):
        if self.mode == "off":
            return frame

        for (x, y, w, h) in faces:
            x = max(0, x); y = max(0, y)
            w = max(0, w); h = max(0, h)

            roi = frame[y:y+h, x:x+w]
            if roi.size == 0:
                continue

            if self.mode == "gaussian":
                processed = self._apply_gaussian(roi)
            elif self.mode == "mosaic":
                processed = self._apply_mosaic(roi, pixel_size=12)
            else:
                processed = roi

            frame[y:y+h, x:x+w] = processed

        return frame