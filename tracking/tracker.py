import numpy as np
from scipy.spatial.distance import cdist
from config import MAX_LOST_FRAMES

class Track:
    def __init__(self, object_id, centroid, bbox):
        self.id = object_id
        self.centroid = centroid
        self.prev_centroid = centroid
        self.bbox = bbox

        self.lost_frames = 0
        self.stationary_frames = 0
        self.is_stationary = False

    def update_position(self, centroid, bbox, motion_threshold=5):
        dx = centroid[0] - self.prev_centroid[0]
        dy = centroid[1] - self.prev_centroid[1]
        motion = (dx ** 2 + dy ** 2) ** 0.5

        if motion < motion_threshold:
            self.stationary_frames += 1
        else:
            self.stationary_frames = 0
            self.is_stationary = False

        if self.stationary_frames > 10:
            self.is_stationary = True

        self.prev_centroid = self.centroid
        self.centroid = centroid
        self.bbox = bbox
        self.lost_frames = 0


class CentroidTracker:
    def __init__(self, max_distance=50):
        self.next_id = 0
        self.tracks = {}
        self.max_distance = max_distance

    def register(self, centroid, bbox):
        self.tracks[self.next_id] = Track(
            self.next_id, centroid, bbox
        )
        self.next_id += 1

    def deregister(self, object_id):
        del self.tracks[object_id]

    def update(self, detections):
        """
        detections: list of (x, y, w, h)
        """
        if len(detections) == 0:
            for track in self.tracks.values():
                track.lost_frames += 1
            self._remove_lost()
            return self.tracks

        input_centroids = np.array([
            (x + w // 2, y + h // 2)
            for (x, y, w, h) in detections
        ])

        if len(self.tracks) == 0:
            for i, bbox in enumerate(detections):
                self.register(input_centroids[i], bbox)
            return self.tracks

        object_ids = list(self.tracks.keys())
        object_centroids = np.array(
            [self.tracks[obj_id].centroid for obj_id in object_ids]
        )

        distances = cdist(object_centroids, input_centroids)

        rows = distances.min(axis=1).argsort()
        cols = distances.argmin(axis=1)[rows]

        used_rows = set()
        used_cols = set()

        for row, col in zip(rows, cols):
            if row in used_rows or col in used_cols:
                continue

            if distances[row, col] > self.max_distance:
                continue

            object_id = object_ids[row]
            self.tracks[object_id].update_position(
                input_centroids[col],
                detections[col]
            )


            used_rows.add(row)
            used_cols.add(col)

        unused_cols = set(range(len(detections))) - used_cols
        for col in unused_cols:
            self.register(input_centroids[col], detections[col])

        for row in set(range(len(object_ids))) - used_rows:
            self.tracks[object_ids[row]].lost_frames += 1

        self._remove_lost()
        return self.tracks

    def _remove_lost(self):
        for object_id in list(self.tracks.keys()):
            track = self.tracks[object_id]

            if track.is_stationary:
               continue

            if track.lost_frames > MAX_LOST_FRAMES:
                self.deregister(object_id)

