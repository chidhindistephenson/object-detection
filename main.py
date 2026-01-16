import cv2
from core.video import VideoStream
from core.preprocess import preprocess_frame
from detection.blob_detector import BlobDetector
from tracking.tracker import CentroidTracker

def main():
    video = VideoStream()
    blob_detector = BlobDetector()
    tracker = CentroidTracker(max_distance=60)

    while True:
        frame = video.read()
        if frame is None:
            break

        processed = preprocess_frame(frame)
        blobs, fgmask = blob_detector.detect(processed)
        tracks = tracker.update(blobs)

        for track in tracks.values():
            x, y, w, h = track.bbox
            cx, cy = track.centroid

            # CHOOSE COLOR BASED ON STATE
            color = (255, 0, 0) if track.is_stationary else (0, 255, 0)

            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(
                frame,
                f"ID {track.id}",
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2
            )
            cv2.circle(frame, (cx, cy), 4, (0, 0, 255), -1)

        cv2.imshow("Tracked Objects", frame)
        cv2.imshow("Foreground Mask", fgmask)

        if cv2.waitKey(1) & 0xFF == 27:
            break

    video.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
