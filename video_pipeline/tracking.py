"""Seguimiento de rostros por IoU y suavizado EMA."""

from __future__ import annotations

from collections import deque


def iou(box_a, box_b):
    """Intersección sobre unión de dos cajas [x1, y1, x2, y2]."""
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    return inter / (area_a + area_b - inter + 1e-6)


class FaceTracker:
    """Seguidor de caras por IoU con suavizado EMA de la caja."""

    def __init__(
        self,
        max_age: int = 15,
        iou_thresh: float = 0.3,
        alpha: float = 0.6,
        history_size: int = 10,
    ):
        self.tracks = {}  # id -> {bbox, age, history}
        self.next_id = 0
        self.max_age = max_age
        self.iou_thresh = iou_thresh
        self.alpha = alpha
        self.history_size = history_size

    def update(self, detections):
        # detections: list of bbox
        matched = set()
        for tid, track in list(self.tracks.items()):
            best_iou = 0
            best_det = None
            best_idx = -1
            for i, det in enumerate(detections):
                if i in matched:
                    continue
                candidate = iou(track["bbox"], det)
                if candidate > best_iou:
                    best_iou = candidate
                    best_det = det
                    best_idx = i
            if best_iou > self.iou_thresh:
                # smooth bbox con EMA
                track["bbox"] = [
                    self.alpha * track["bbox"][k] + (1 - self.alpha) * best_det[k]
                    for k in range(4)
                ]
                track["age"] = 0
                track["history"].append(track["bbox"])
                matched.add(best_idx)
            else:
                track["age"] += 1
                if track["age"] > self.max_age:
                    del self.tracks[tid]
        for i, det in enumerate(detections):
            if i not in matched:
                self.tracks[self.next_id] = {
                    "bbox": det,
                    "age": 0,
                    "history": deque([det], maxlen=self.history_size),
                }
                self.next_id += 1
        return self.tracks


class FaceTrackerKalman:
    """Seguidor con suavizado EMA sobre caja y landmarks."""

    def __init__(self, alpha: float = 0.7, max_age: int = 15, iou_thresh: float = 0.3):
        self.tracks = {}
        self.next_id = 0
        self.alpha = alpha
        self.max_age = max_age
        self.iou_thresh = iou_thresh

    def update(self, detections):  # detections: list of dict {bbox,kps,face_obj}
        matched = set()
        for tid, track in list(self.tracks.items()):
            best_iou = 0
            best_idx = -1
            for i, det in enumerate(detections):
                if i in matched:
                    continue
                candidate = iou(track["bbox"], det["bbox"])
                if candidate > best_iou:
                    best_iou = candidate
                    best_idx = i
            if best_iou > self.iou_thresh:
                # EMA smoothing
                old_bbox = track["bbox"]
                new_bbox = detections[best_idx]["bbox"]
                track["bbox"] = [
                    self.alpha * old + (1 - self.alpha) * new
                    for old, new in zip(old_bbox, new_bbox, strict=True)
                ]

                old_kps = track["kps"]
                new_kps = detections[best_idx]["kps"]
                track["kps"] = [
                    [
                        self.alpha * old + (1 - self.alpha) * new
                        for old, new in zip(old_row, new_row, strict=True)
                    ]
                    for old_row, new_row in zip(old_kps, new_kps, strict=True)
                ]

                track["face_obj"] = detections[best_idx]["face_obj"]
                track["age"] = 0
                matched.add(best_idx)
            else:
                track["age"] += 1
                if track["age"] > self.max_age:
                    del self.tracks[tid]
        for i, det in enumerate(detections):
            if i not in matched:
                self.tracks[self.next_id] = {
                    "bbox": det["bbox"],
                    "kps": det["kps"],
                    "face_obj": det["face_obj"],
                    "age": 0,
                    "history": deque([det["bbox"]], maxlen=10),
                }
                self.next_id += 1
        return list(self.tracks.values())
