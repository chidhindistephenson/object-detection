import cv2
import numpy as np
from config import MIN_BLOB_AREA

class BlobDetector:
    def __init__(self):
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=500,
            varThreshold=25,
            detectShadows=False
        )

        self.kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (5, 5)
        )

    def detect(self, frame):
        fgmask = self.bg_subtractor.apply(frame)

        # Remove noise
        fgmask = cv2.morphologyEx(
            fgmask, cv2.MORPH_OPEN, self.kernel
        )
        fgmask = cv2.morphologyEx(
            fgmask, cv2.MORPH_CLOSE, self.kernel
        )

        contours, _ = cv2.findContours(
            fgmask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        blobs = []

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < MIN_BLOB_AREA:
                continue

            x, y, w, h = cv2.boundingRect(cnt)
            blobs.append((x, y, w, h))

        return blobs, fgmask
