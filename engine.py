"""Core YOLO + ByteTrack + Perspective KNN land transport detection, counting, and Excel export."""
from __future__ import annotations

import math
import os
import subprocess
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd

# COCO & VisDrone vehicle classes
COCO_VEHICLE_IDS = {1, 2, 3, 5, 7}
VISDRONE_VEHICLE_NAMES = {"pedestrian", "people", "bicycle", "car", "van", "truck", "tricycle", "awning-tricycle", "bus", "motor"}
VISDRONE_MOTOR_NAMES = {"motor", "bicycle", "tricycle", "awning-tricycle", "pedestrian", "people"}
VEHICLE_CLASSES = ("motor", "mobil", "minibus", "bus")

# Distinct BGR colors per transport class
VEHICLE_COLORS_BGR = {
    "motor": (11, 158, 245),    # Amber
    "mobil": (74, 110, 31),     # Botanical Green
    "minibus": (176, 108, 43),  # River Blue
    "bus": (41, 56, 185),       # Crimson Terracotta
}

_YOLO_CACHE: Dict[str, object] = {}
_YOLO_LOCK = threading.Lock()


def _get_yolo_model(model_path: str, yolo_cls):
    """Cache loaded YOLO weights across web requests to avoid repeat disk + CUDA load delays."""
    key = os.path.abspath(model_path) if os.path.isfile(model_path) else model_path
    with _YOLO_LOCK:
        m = _YOLO_CACHE.get(key)
        if m is None:
            m = yolo_cls(model_path)
            _YOLO_CACHE[key] = m
        return m

PALETTE_BGR = [
    (74, 110, 31),    # Botanical Green
    (176, 108, 43),   # River Blue
    (11, 158, 245),   # Amber
    (41, 56, 185),    # Crimson
    (182, 212, 6),    # Cyan
    (153, 72, 236),   # Pink
    (20, 184, 166),   # Teal
]


@dataclass
class LineConfig:
    """Normalized [0..1] endpoints of the virtual counting line (perspective road-exit corridor)."""
    x1: float = 0.18
    y1: float = 0.79
    x2: float = 0.72
    y2: float = 0.64


@dataclass
class JobConfig:
    video_path: str
    model_path: str = "yolov8s-visdrone.pt"
    model_mode: str = "pretrained"  # "pretrained" | "custom"
    conf: float = 0.09
    imgsz: int = 704
    start_sec: float = 0.0
    end_sec: float = 65.0
    frame_stride: int = 2
    line: LineConfig = field(default_factory=LineConfig)
    draw_trails: bool = True
    output_dir: str = "outputs"
    analysis_stage: str = "tahap8"  # "tahap1".."tahap8"
    wide_scan: bool = False  # Dual-Model (VisDrone 768 + YOLO11s 640) handles corridor cleanly at higher FPS
    use_knn: bool = True  # Perspective-normalized 4-class KNN + MOG2 motor rescue
    # Tugas 2: Frame Processing & Background Subtraction parameters
    motion_method: str = "mog2"  # "mog2" | "knn" | "diff"
    motion_thresh: Optional[int] = None
    min_motion_area: int = 500
    bin_thresh: int = 127
    edge_method: str = "sobel"  # "sobel" | "canny"
    edge_thresh: int = 50
    use_clahe: bool = False
    track_unclassified_motion: bool = False


def _signed_distance_and_t(
    px: float, py: float, ax: float, ay: float, bx: float, by: float
) -> Tuple[float, float]:
    """Return signed perpendicular distance (px) to line AB and projection t along segment."""
    dx = bx - ax
    dy = by - ay
    seg_len_sq = dx * dx + dy * dy
    if seg_len_sq < 1e-6:
        return 0.0, 0.0
    seg_len = math.sqrt(seg_len_sq)
    # Cross product gives signed area -> divide by length for pixel distance
    signed_dist = (dx * (py - ay) - dy * (px - ax)) / seg_len
    t = ((px - ax) * dx + (py - ay) * dy) / seg_len_sq
    return signed_dist, t


def _direction_label(ax: float, ay: float, bx: float, by: float, prev_side: int, curr_side: int) -> str:
    """Human-readable crossing direction derived from line orientation and side transition."""
    dx = abs(bx - ax)
    dy = abs(by - ay)
    if dy >= dx:
        # Mostly vertical line -> Left/Right crossing
        # If line goes top->bottom (by > ay), signed_dist > 0 is LEFT of vector (ax->bx, ay->by) in screen coords
        going_right = (by >= ay and prev_side > curr_side) or (by < ay and prev_side < curr_side)
        return "Kiri -> Kanan" if going_right else "Kanan -> Kiri"
    # Mostly horizontal line -> Top/Bottom crossing
    going_down = (bx >= ax and prev_side < curr_side) or (bx < ax and prev_side > curr_side)
    return "Atas -> Bawah" if going_down else "Bawah -> Atas"


def classify_motion(speed_px_s: float, frame_width: int) -> str:
    """Classify vehicle speed normalized to 1280px reference width."""
    scale = max(0.4, frame_width / 1280.0)
    norm_speed = speed_px_s / scale
    if norm_speed < 12.0:
        return "Berhenti / Macet"
    if norm_speed < 70.0:
        return "Melaju Normal"
    return "Melaju Cepat"


def _nms_xyxy(boxes_xyxy: list, scores: list, iou_thresh: float) -> List[int]:
    """Fast C++ OpenCV NMS on [x1, y1, x2, y2] boxes (avoids PyTorch tensor overhead on CPU)."""
    if not boxes_xyxy:
        return []
    rects = [[float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])] for b in boxes_xyxy]
    idxs = cv2.dnn.NMSBoxes(rects, [float(s) for s in scores], 0.0, iou_thresh)
    return [int(i) for i in np.array(idxs).reshape(-1)] if len(idxs) > 0 else []


def _is_twin_vehicle_box(
    b1: tuple, b2: tuple, s1: float, s2: float, same_motor: bool, roi_w: float, roi_h: float
) -> bool:
    """Detect same-vehicle twin/sub-box/rider-stack duplicates across merge, tracker, and draw."""
    x1, y1, x2, y2 = b1
    u1, v1, u2, v2 = b2
    w1, h1 = max(1.0, x2 - x1), max(1.0, y2 - y1)
    w2, h2 = max(1.0, u2 - u1), max(1.0, v2 - v1)
    a1, a2 = w1 * h1, w2 * h2
    iw = max(0.0, min(x2, u2) - max(x1, u1))
    ih = max(0.0, min(y2, v2) - max(y1, v1))
    iv = iw * ih
    iou = iv / max(1.0, a1 + a2 - iv)
    cont = iv / min(a1, a2)
    ox = iw / min(w1, w2)
    if same_motor:
        if iou > 0.30 or cont > 0.38:
            return True
        cx1, cx2 = (x1 + x2) * 0.5, (u1 + u2) * 0.5
        if max(w1, w2) < 0.14 * roi_w and max(a1, a2) < 5500.0:
            if ox >= 0.55 and abs(cx1 - cx2) <= max(9.0, 0.48 * max(w1, w2)):
                # Only merge rider-torso/helmet splits with real vertical overlap & weaker/smaller/slimmer sub-box, keeping tandem scooters separate
                y_ov = min(y2, v2) - max(y1, v1)
                if (y_ov >= 0.20 * min(h1, h2) and (min(s1, s2) < 0.24 or min(h1, h2) < 0.65 * max(h1, h2))) or (
                    y_ov >= 0.0 and min(w1, w2) < 0.52 * max(w1, w2)
                ):
                    if (max(y2, v2) - min(y1, v1)) <= max(max(w1, w2) * 3.8, max(h1, h2) * 1.95):
                        return True
        return False
    if iou > 0.36 or cont > 0.50:
        return True
    return bool(ox >= 0.80 and cont >= 0.40 and min(s1, s2) < 0.18 and max(s1, s2) >= 0.45)


def _dedup_boxes_with_containment(
    boxes_xyxy: list,
    scores: list,
    iou_thresh: float,
    cont_thresh: float,
    same_motor: Optional[bool] = None,
    roi_w: float = 1280.0,
    roi_h: float = 720.0,
) -> List[int]:
    """Greedy NMS that also suppresses inner fragments/cabins and rider stacks."""
    if not boxes_xyxy:
        return []
    order = sorted(range(len(boxes_xyxy)), key=lambda i: float(scores[i]), reverse=True)
    areas = [max(1.0, (b[2] - b[0]) * (b[3] - b[1])) for b in boxes_xyxy]
    keep: List[int] = []
    for i in order:
        bi = boxes_xyxy[i]
        ai = areas[i]
        dup = False
        for j in keep:
            bj = boxes_xyxy[j]
            if same_motor is not None:
                if _is_twin_vehicle_box(bj, bi, float(scores[j]), float(scores[i]), same_motor, roi_w, roi_h):
                    dup = True
                    break
                continue
            ix1 = max(bi[0], bj[0])
            iy1 = max(bi[1], bj[1])
            ix2 = min(bi[2], bj[2])
            iy2 = min(bi[3], bj[3])
            if ix2 > ix1 and iy2 > iy1:
                inter = (ix2 - ix1) * (iy2 - iy1)
                if (inter / max(1.0, ai + areas[j] - inter)) > iou_thresh or (inter / min(ai, areas[j])) > cont_thresh:
                    dup = True
                    break
        if not dup:
            keep.append(i)
    return keep


def detect_content_roi(frame: np.ndarray) -> Tuple[int, int, int, int]:
    """Trim black pillarbox borders and top CCTV timestamp band to zoom into active road."""
    h, w = frame.shape[:2]
    col_mean = frame.mean(axis=(0, 2))
    active_x = np.where(col_mean > 14.0)[0]
    rx1 = int(active_x[0]) if len(active_x) > 0 else 0
    rx2 = int(active_x[-1]) + 1 if len(active_x) > 0 else w
    if rx2 - rx1 < int(w * 0.4):
        rx1, rx2 = 0, w
    ry1 = int(h * 0.13)
    ry2 = h
    return rx1, ry1, rx2, ry2


def is_in_road_corridor(cxn: float, cyn: float, bhn: float = 0.0, is_pillarboxed: bool = True) -> bool:
    """Return True when normalized ROI center falls inside active road asphalt."""
    if cyn < 0.14 or cyn > 0.99:
        return False
    if is_pillarboxed:
        # Exclude left Pos Polisi/shophouse facade & sidewalk, right zebra curb & trees, and GAJAHMADA watermark
        if cyn >= 0.14 and cxn < max(0.055, 0.145 - 0.105 * cyn):
            return False
        if cxn > 0.32 and cyn < (0.840 * cxn - 0.012 if cxn > 0.415 else 0.14 + 2.07 * (cxn - 0.32)):
            return False
        if cxn > 0.85 and cyn < 0.73:
            return False
        if cxn > 0.86 and cyn > 0.62 and bhn >= 0.055:
            return False
        if cxn > 0.88 and cyn > 0.72:
            return False
        if cxn > 0.82 and cyn > 0.78 and bhn < 0.085:
            return False
        if cxn > 0.64 and cyn > 0.89 and bhn < 0.125:
            return False
    return True


def _build_road_corridor_mask(w: int, h: int, is_pillarboxed: bool) -> Optional[np.ndarray]:
    """Vectorized road mask matching is_in_road_corridor plus static watermark suppression."""
    if not is_pillarboxed or w <= 0 or h <= 0:
        return None
    xx = np.linspace(0.5 / w, 1.0 - 0.5 / w, w, dtype=np.float32)[None, :]
    yy = np.linspace(0.5 / h, 1.0 - 0.5 / h, h, dtype=np.float32)[:, None]
    ok = (yy >= 0.14) & (yy <= 0.99)
    ok = ok & ~((yy >= 0.14) & (xx < np.maximum(0.055, 0.145 - 0.105 * yy)))
    palm_bound = np.where(xx > 0.415, 0.840 * xx - 0.012, 0.14 + 2.07 * (xx - 0.32))
    ok &= ~((xx > 0.32) & (yy < palm_bound))
    ok &= ~((xx > 0.85) & (yy < 0.73))
    ok &= ~((xx > 0.88) & (yy > 0.72))
    ok &= ~((xx > 0.82) & (yy > 0.78))
    ok &= ~((xx > 0.64) & (yy > 0.90))  # static bottom-right GAJAHMADA watermark
    return (ok.astype(np.uint8) * 255)


def extract_crop_visual_features(crop_bgr: Optional[np.ndarray]) -> np.ndarray:
    """Extract 7 visual cues [red, blue_yel, hv_edge, taper, dark_glass, edge_dens, lum_std] on a 16x16 patch."""
    if crop_bgr is None or crop_bgr.size == 0 or crop_bgr.shape[0] < 4 or crop_bgr.shape[1] < 4:
        return np.zeros(7, dtype=np.float32)
    p = cv2.resize(crop_bgr, (16, 16), interpolation=cv2.INTER_AREA)
    b = p[:, :, 0].astype(np.float32)
    g = p[:, :, 1].astype(np.float32)
    r = p[:, :, 2].astype(np.float32)

    red_ratio = float(((r > 110.0) & ((r - g) > 35.0) & ((r - b) > 35.0)).mean())
    blue_yel = float((((b > 115.0) & ((b - r) > 25.0)) | ((r > 140.0) & (g > 120.0) & ((r - b) > 45.0))).mean())

    gray = 0.114 * b + 0.587 * g + 0.299 * r
    dx = np.abs(np.diff(gray, axis=1))
    dy = np.abs(np.diff(gray, axis=0))
    mx = float(dx.mean())
    my = float(dy.mean())
    hv_ratio = my / (mx + my + 1e-4)

    edge_col_top = dx[:5, :].mean(axis=0)
    edge_col_bot = dx[7:14, :].mean(axis=0)
    top_thr = max(4.0, 0.45 * float(edge_col_top.max()))
    bot_thr = max(4.0, 0.45 * float(edge_col_bot.max()))
    w_top = int(np.sum(edge_col_top >= top_thr))
    w_bot = max(1, int(np.sum(edge_col_bot >= bot_thr)))
    taper = float(np.clip(w_top / w_bot, 0.25, 1.40))

    dark_glass = float(np.clip((gray[9:14, 3:13].mean() - gray[2:7, 3:13].mean()) / 128.0, -0.8, 0.8))
    edge_dens = float(np.clip((mx + my) / 96.0, 0.0, 1.5))
    lum_std = float(np.clip(gray[2:14, 2:14].std() / 64.0, 0.0, 1.5))
    return np.array([red_ratio, blue_yel, hv_ratio, taper, dark_glass, edge_dens, lum_std], dtype=np.float32)


class TrafficKNNClassifier:
    """Weighted K-Nearest Neighbors classifier in 12D scraped + PP 55/2012 perspective feature space."""

    _PROTOS = np.array([
        [0.045, 0.115, 0.005, 1.80, 0.0, 0.00, 0.00, 0.40, 0.65, 0.00, 0.45, 0.45],
        [0.070, 0.140, 0.010, 1.38, 0.0, 0.00, 0.00, 0.42, 0.68, 0.00, 0.45, 0.45],
        [0.060, 0.120, 0.007, 1.50, 0.4, 0.00, 0.00, 0.42, 0.65, 0.00, 0.45, 0.45],
        [0.095, 0.125, 0.012, 0.92, 1.0, 0.00, 0.00, 0.56, 0.68, 0.12, 0.35, 0.40],
        [0.115, 0.155, 0.018, 1.05, 1.0, 0.00, 0.00, 0.58, 0.70, 0.12, 0.35, 0.40],
        [0.130, 0.140, 0.018, 0.80, 1.0, 0.00, 0.00, 0.58, 0.68, 0.10, 0.35, 0.40],
        [0.155, 0.250, 0.039, 1.22, 1.0, 0.00, 0.00, 0.56, 0.72, 0.14, 0.35, 0.40],
        [0.145, 0.315, 0.046, 1.48, 1.8, 0.00, 0.05, 0.55, 0.88, 0.05, 0.40, 0.42],
        [0.155, 0.335, 0.052, 1.52, 1.8, 0.00, 0.06, 0.55, 0.90, 0.05, 0.40, 0.42],
        [0.165, 0.365, 0.060, 1.62, 2.2, 0.00, 0.05, 0.56, 0.92, 0.05, 0.40, 0.42],
        [0.205, 0.370, 0.076, 1.28, 2.2, 0.18, 0.00, 0.58, 0.92, 0.04, 0.42, 0.45],
        [0.220, 0.395, 0.087, 1.32, 3.0, 0.22, 0.00, 0.58, 0.95, 0.04, 0.42, 0.45],
        [0.245, 0.455, 0.111, 1.38, 3.0, 0.30, 0.00, 0.60, 0.95, 0.04, 0.42, 0.45],
        [0.250, 0.470, 0.118, 1.45, 3.0, 0.05, 0.02, 0.58, 0.92, 0.04, 0.42, 0.45],
    ], dtype=np.float32)

    _LABELS = (
        "motor", "motor", "motor",
        "mobil", "mobil", "mobil", "mobil",
        "minibus", "minibus", "minibus",
        "bus", "bus", "bus", "bus",
    )
    _WEIGHTS = np.array([16.0, 10.0, 32.0, 1.4, 2.0, 5.5, 1.8, 1.4, 2.2, 1.0, 0.8, 0.6], dtype=np.float32)
    _DATASET_X: Optional[np.ndarray] = None
    _DATASET_XW: Optional[np.ndarray] = None
    _DATASET_XW6: Optional[np.ndarray] = None
    _DATASET_Y: Optional[Tuple[str, ...]] = None
    _DATASET_W: Optional[np.ndarray] = None
    _LOADED: bool = False

    @classmethod
    def _ensure_loaded(cls) -> Tuple[np.ndarray, np.ndarray, Tuple[str, ...], np.ndarray]:
        if not cls._LOADED:
            cls._LOADED = True
            npz_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "knn_vehicle_dataset.npz")
            if os.path.isfile(npz_path):
                try:
                    data = np.load(npz_path, allow_pickle=False)
                    X_raw = data["X"].astype(np.float32)
                    y_raw = tuple(str(v) for v in data["y"].tolist())
                    w_raw = data["weights"].astype(np.float32)
                    if X_raw.ndim == 2 and X_raw.shape[1] == 12 and len(y_raw) == len(X_raw):
                        cls._DATASET_X, cls._DATASET_Y, cls._DATASET_W = X_raw, y_raw, w_raw
                except Exception:
                    cls._DATASET_X = None
            if cls._DATASET_X is None:
                cls._DATASET_X, cls._DATASET_Y, cls._DATASET_W = cls._PROTOS, cls._LABELS, cls._WEIGHTS
            cls._DATASET_XW = np.ascontiguousarray(cls._DATASET_X * cls._DATASET_W[None, :], dtype=np.float32)
            cls._DATASET_XW6 = np.ascontiguousarray(cls._DATASET_XW[:, :6], dtype=np.float32)
        return cls._DATASET_XW, cls._DATASET_XW6, cls._DATASET_Y, cls._DATASET_W

    @classmethod
    def classify(
        cls,
        x1: float, y1: float, x2: float, y2: float,
        roi_w: int, roi_h: int,
        base_label: str = "car",
        red_ratio: float = 0.0,
        crop_bgr: Optional[np.ndarray] = None,
        k: int = 5,
    ) -> str:
        bw = max(1.0, x2 - x1)
        bh = max(1.0, y2 - y1)
        yn = ((y1 + y2) * 0.5) / max(1, roi_h)
        persp = max(0.22, yn + 0.05)
        nw = (bw / max(1, roi_w)) / persp
        nh = (bh / max(1, roi_h)) / persp
        area = nw * nh
        aspect = bh / bw

        bl = base_label.lower()
        if bl in {"motorcycle", "motorbike", "bicycle", "motor", "tricycle", "awning-tricycle", "pedestrian", "people"}:
            if area < 0.0115 and nw < 0.080 and aspect >= 1.02:
                return "motor"
            if bl in {"motorcycle", "motorbike", "bicycle", "motor"} and yn > 0.72 and area < 0.0185 and nw < 0.125:
                return "motor"
            # Wide square boxes on center queue lanes behind cables (nw >= 0.082, asp < 0.98) behave as occluded cars
            if 0.22 <= yn <= 0.75 and aspect < 0.98 and nw >= 0.082:
                prior = 0.95
            else:
                prior = 0.0 if nw < 0.088 else 0.9
        elif bl == "motion":
            if area < 0.0115 and nw < 0.080 and aspect >= 1.02:
                return "motor"
            prior = 0.4
        elif bl == "van":
            prior = 1.6
        elif bl == "truck":
            prior = 2.2
        elif bl == "bus":
            prior = 3.0
        else:
            prior = 1.0

        # Physical lower guard before visual feature extraction avoids resizing tiny motor crops per frame
        if (nw < 0.078 and area < 0.0105) or (prior <= 0.45 and nw < 0.084 and area < 0.0115 and aspect >= 1.02):
            return "motor"

        xw12, xw6, y_ref, weights = cls._ensure_loaded()
        has_crop = (crop_bgr is not None and crop_bgr.size > 0 and crop_bgr.shape[0] >= 4 and crop_bgr.shape[1] >= 4)
        if has_crop:
            vis_f = extract_crop_visual_features(crop_bgr)
            eff_red = max(float(red_ratio), float(vis_f[0]))
            vis_f[0] = eff_red
            qw = np.concatenate([np.array([nw, nh, area, aspect, prior], dtype=np.float32), vis_f]) * weights
            diff = xw12 - qw
            dists2 = np.einsum("ij,ij->i", diff, diff)
            taper_val = float(vis_f[3])
        else:
            eff_red = float(red_ratio)
            qw6 = np.array([nw, nh, area, aspect, prior, eff_red], dtype=np.float32) * weights[:6]
            diff = xw6 - qw6
            dists2 = np.einsum("ij,ij->i", diff, diff)
            taper_val = 0.85

        crop_lum = float(crop_bgr.mean()) if has_crop else 0.0
        allow_motor = not (area >= 0.014 or nw >= 0.095 or (0.22 <= yn <= 0.75 and aspect < 0.98 and nw >= 0.082))
        if bl in {"motorcycle", "motorbike", "bicycle", "motor"} and yn > 0.72 and area < 0.0185 and nw < 0.125:
            allow_motor = True
        allow_bus = bool(
            (prior >= 2.0 and eff_red >= 0.18 and area >= 0.072 and nh >= 0.38 and nw >= 0.195)
            or (area >= 0.120 and nh >= 0.44 and nw >= 0.220 and bw >= 0.080 * roi_w and bh >= 0.130 * roi_h)
        )
        allow_minibus = bool(
            (prior >= 1.5 or (prior >= 1.0 and crop_lum >= 135.0))
            and eff_red < 0.08
            and (
                (has_crop and area >= 0.068 and nw >= 0.162 and nh >= 0.405 and aspect >= 1.52 and (taper_val >= 0.80 or nh >= 0.415 or prior >= 2.0))
                or ((not has_crop) and area >= 0.044 and nw >= 0.150 and nh >= 0.290)
            )
        )
        if allow_minibus and prior >= 1.5 and has_crop:
            return "minibus"
        allowed = np.ones(len(y_ref), dtype=bool)
        if not allow_motor or not allow_bus or not allow_minibus:
            for i, lbl in enumerate(y_ref):
                if (lbl == "motor" and not allow_motor) or (lbl == "bus" and not allow_bus) or (lbl == "minibus" and not allow_minibus):
                    allowed[i] = False
        cand_idx = np.where(allowed)[0]
        if len(cand_idx) == 0:
            cand_idx = np.arange(len(y_ref))
        cand_d2 = dists2[cand_idx]
        take = min(k, len(cand_idx))
        if len(cand_d2) > take:
            top_rel = np.argpartition(cand_d2, take - 1)[:take]
            order = cand_idx[top_rel]
        else:
            order = cand_idx
        votes: Dict[str, float] = {}
        for idx in order:
            lbl = y_ref[int(idx)]
            votes[lbl] = votes.get(lbl, 0.0) + 1.0 / (math.sqrt(float(dists2[int(idx)])) + 1e-4)
        return max(votes.items(), key=lambda kv: kv[1])[0]


class LineCounter:
    """Stateful line-crossing counter with hysteresis deadzone to prevent double counting."""

    def __init__(self, ax: float, ay: float, bx: float, by: float, deadzone_px: float = 8.0, cooldown_sec: float = 3.0):
        self.ax, self.ay, self.bx, self.by = ax, ay, bx, by
        self.deadzone = deadzone_px
        self.cooldown_sec = cooldown_sec
        self.last_side: Dict[int, int] = {}
        self.last_cross_time: Dict[int, float] = {}

    def update(self, track_id: int, cx: float, cy: float, video_sec: float, can_commit: bool = True) -> Optional[str]:
        dist, t = _signed_distance_and_t(cx, cy, self.ax, self.ay, self.bx, self.by)
        if abs(dist) < self.deadzone:
            return None
        curr_side = 1 if dist > 0 else -1
        prev_side = self.last_side.get(track_id)
        if prev_side is None:
            self.last_side[track_id] = curr_side
            return None
        if prev_side == curr_side:
            return None
        if not can_commit:
            return None
        # Only count crossings inside the extended road corridor without corrupting last_side on out-of-range spikes
        if not (-0.12 <= t <= 1.38):
            return None
        self.last_side[track_id] = curr_side
        prev_t = self.last_cross_time.get(track_id, -999.0)
        if video_sec - prev_t < self.cooldown_sec:
            return None
        self.last_cross_time[track_id] = video_sec
        return _direction_label(self.ax, self.ay, self.bx, self.by, prev_side, curr_side)


def apply_clahe_bgr(frame: np.ndarray, clip_limit: float = 1.8) -> np.ndarray:
    """Enhance local contrast on Lab L-channel so low-contrast fauna stand out from terrain."""
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    l_eq = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8)).apply(l_ch)
    return cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2BGR)


def merge_rects(
    rects: List[Tuple[int, int, int, int]], pad_x: int = 12, pad_y: int = 20
) -> List[Tuple[int, int, int, int]]:
    """Merge nearby contour rectangles from Tugas 2 so fragmented limbs form one animal ROI."""
    boxes = [[x, y, x + w, y + h] for x, y, w, h in rects]
    changed = True
    while changed:
        changed = False
        out: List[List[int]] = []
        while boxes:
            ax1, ay1, ax2, ay2 = boxes.pop(0)
            i = 0
            while i < len(boxes):
                bx1, by1, bx2, by2 = boxes[i]
                if not (
                    ax2 + pad_x < bx1
                    or bx2 + pad_x < ax1
                    or ay2 + pad_y < by1
                    or by2 + pad_y < ay1
                ):
                    ax1, ay1 = min(ax1, bx1), min(ay1, by1)
                    ax2, ay2 = max(ax2, bx2), max(ay2, by2)
                    boxes.pop(i)
                    changed = True
                else:
                    i += 1
            out.append([ax1, ay1, ax2, ay2])
        boxes = out
    return [(b[0], b[1], b[2] - b[0], b[3] - b[1]) for b in boxes]


class CentroidTracker:
    """Lightweight Euclidean centroid tracker with optional coarse-class & IoU consistency."""

    def __init__(
        self,
        max_disappeared: int = 10,
        max_distance: float = 75.0,
        motor_cls_ids: Optional[set] = None,
        bounds: Optional[Tuple[float, float, float, float]] = None,
    ) -> None:
        self.next_id = 1
        self.objects: Dict[int, Tuple[int, int, int, int, int, int]] = {}
        self.origins: Dict[int, Tuple[int, int]] = {}
        self.disappeared: Dict[int, int] = {}
        self.hits: Dict[int, int] = {}
        self.velocities: Dict[int, Tuple[float, float]] = {}
        self.scores: Dict[int, float] = {}
        self.cls_ids: Dict[int, Optional[int]] = {}
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance
        self.motor_cls_ids = set(motor_cls_ids) if motor_cls_ids is not None else set()
        self.bounds = bounds

    def _register(self, rect: Tuple[int, int, int, int, int, int], score: float = 0.65, cls_id: Optional[int] = None) -> None:
        oid = self.next_id
        self.next_id += 1
        self.objects[oid] = rect
        self.origins[oid] = (rect[0], rect[1])
        self.disappeared[oid] = 0
        self.hits[oid] = 1
        self.velocities[oid] = (0.0, 0.0)
        self.scores[oid] = float(score)
        self.cls_ids[oid] = cls_id

    def _deregister(self, oid: int) -> None:
        self.objects.pop(oid, None)
        self.origins.pop(oid, None)
        self.disappeared.pop(oid, None)
        self.hits.pop(oid, None)
        self.velocities.pop(oid, None)
        self.scores.pop(oid, None)
        self.cls_ids.pop(oid, None)

    def _retire_if_exited(self, oid: int) -> bool:
        dis = self.disappeared.get(oid, 0)
        if dis > self.max_disappeared:
            self._deregister(oid)
            return True
        if self.bounds is not None and dis >= 2:
            _ocx, _ocy, ox, oy, ow, oh = self.objects[oid]
            _ovx, ovy = self.velocities.get(oid, (0.0, 0.0))
            bx1, by1, bx2, by2 = self.bounds
            if (oy + oh >= by2 - 12.0 and ovy > 0.0) or oy <= by1 + 6.0 or ox <= bx1 + 6.0 or (ox + ow >= bx2 - 6.0):
                self._deregister(oid)
                return True
        return False

    def net_displacement(self, oid: int) -> float:
        obj = self.objects.get(oid)
        orig = self.origins.get(oid)
        if not obj or not orig:
            return 0.0
        return math.hypot(obj[0] - orig[0], obj[1] - orig[1])

    def update(
        self,
        rects: List[Tuple[int, int, int, int]],
        scores: Optional[List[float]] = None,
        cls_ids: Optional[List[int]] = None,
    ) -> Dict[int, Tuple[int, int, int, int, int, int]]:
        if not rects:
            for oid in list(self.disappeared):
                self.disappeared[oid] += 1
                self._retire_if_exited(oid)
            return self.objects

        inputs = [(x + w // 2, y + h // 2, x, y, w, h) for x, y, w, h in rects]
        if not self.objects:
            for di, r in enumerate(inputs):
                sc_i = float(scores[di]) if (scores is not None and di < len(scores)) else 0.65
                cl_i = int(cls_ids[di]) if (cls_ids is not None and di < len(cls_ids)) else None
                self._register(r, sc_i, cl_i)
            return self.objects

        from scipy.optimize import linear_sum_assignment

        obj_ids = list(self.objects)
        cost = np.full((len(obj_ids), len(inputs)), 1e6, dtype=np.float32)
        for ti, oid in enumerate(obj_ids):
            ocx, ocy, ox, oy, ow, oh = self.objects[oid]
            oa = max(1.0, ow * oh)
            ovx, ovy = self.velocities.get(oid, (0.0, 0.0))
            spd = math.hypot(ovx, ovy)
            steps = min(4, self.disappeared.get(oid, 0) + 1)
            pcx, pcy = ocx + ovx * steps * (0.85 ** (steps - 1)), ocy + ovy * steps * (0.85 ** (steps - 1))
            # Keep search radius proportional and reject backward snaps onto trailing platoon objects
            lim = min(self.max_distance, max(54.0, max(ow, oh) * 1.45))
            rev_lim = -max(14.0, max(ow, oh) * 0.25) * spd
            check_dir = (self.hits.get(oid, 1) >= 2 and spd > 3.0)
            ocl = self.cls_ids.get(oid)
            om = (ocl in self.motor_cls_ids) if (ocl is not None and self.motor_cls_ids) else None
            for di, (dcx, dcy, dx, dy, dw, dh) in enumerate(inputs):
                if check_dir and (ovx * (dcx - ocx) + ovy * (dcy - ocy)) < rev_lim:
                    continue
                d = math.hypot(pcx - dcx, pcy - dcy)
                da = max(1.0, dw * dh)
                if d > lim or (max(oa, da) / min(oa, da)) > 3.8:
                    continue
                ix1, iy1 = max(ox, dx), max(oy, dy)
                ix2, iy2 = min(ox + ow, dx + dw), min(oy + oh, dy + dh)
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                iou = inter / max(1.0, oa + da - inter)
                dcl = int(cls_ids[di]) if (cls_ids is not None and di < len(cls_ids)) else None
                dm = (dcl in self.motor_cls_ids) if (dcl is not None and self.motor_cls_ids) else None
                if om is not None and dm is not None and om != dm and iou < 0.42:
                    continue
                if iou < 0.04 and d > max(28.0, 0.65 * min(ow, oh)) and oa > 1600 and self.disappeared.get(oid, 0) == 0:
                    continue
                cost[ti, di] = max(0.0, d - 16.0 * iou)

        rows, cols = linear_sum_assignment(cost)
        used_rows, used_cols = set(), set()
        for row, col in zip(rows, cols):
            if cost[row, col] > self.max_distance:
                continue
            oid = obj_ids[row]
            ocx, ocy = self.objects[oid][:2]
            dcx, dcy = inputs[col][:2]
            gap = self.disappeared.get(oid, 0) + 1
            nvx, nvy = (dcx - ocx) / gap, (dcy - ocy) / gap
            ovx, ovy = self.velocities.get(oid, (0.0, 0.0))
            self.velocities[oid] = (nvx, nvy) if self.hits.get(oid, 1) <= 1 else (0.5 * ovx + 0.5 * nvx, 0.5 * ovy + 0.5 * nvy)
            self.objects[oid] = inputs[col]
            self.disappeared[oid] = 0
            self.hits[oid] = self.hits.get(oid, 0) + 1
            if scores is not None and col < len(scores):
                self.scores[oid] = float(scores[col])
            if cls_ids is not None and col < len(cls_ids):
                self.cls_ids[oid] = int(cls_ids[col])
            used_rows.add(row)
            used_cols.add(col)

        for row in set(range(len(obj_ids))) - used_rows:
            oid = obj_ids[row]
            self.disappeared[oid] += 1
            self._retire_if_exited(oid)

        for col in set(range(len(inputs))) - used_cols:
            sc_i = float(scores[col]) if (scores is not None and col < len(scores)) else 0.65
            cl_i = int(cls_ids[col]) if (cls_ids is not None and col < len(cls_ids)) else None
            self._register(inputs[col], sc_i, cl_i)

        return self.objects


class UnifiedVehicleTracker:
    """Velocity-predicted IoU + Euclidean assignment tracker with short-occlusion coasting."""

    def __init__(
        self,
        max_disappeared: int = 32,
        max_distance: float = 80.0,
        motor_cls_ids: Optional[set] = None,
        bounds: Optional[Tuple[float, float, float, float]] = None,
        coast_frames: int = 4,
    ) -> None:
        self.next_id = 1
        self.tracks: Dict[int, dict] = {}
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance
        self.motor_cls_ids = set(motor_cls_ids or set())
        self.bounds = bounds
        self.coast_frames = coast_frames

    def _register(self, x1: float, y1: float, x2: float, y2: float, score: float, cls_id: int) -> None:
        tid = self.next_id
        self.next_id += 1
        cy = (y1 + y2) * 0.5
        self.tracks[tid] = {
            "box": (x1, y1, x2, y2),
            "cx": (x1 + x2) * 0.5,
            "cy": cy,
            "fcy": cy,
            "vx": 0.0,
            "vy": 0.0,
            "sc": score,
            "ci": cls_id,
            "dis": 0,
            "hits": 1,
            "crossed": False,
        }

    def mark_crossed(self, tid: int) -> None:
        if tid in self.tracks:
            self.tracks[tid]["crossed"] = True

    def _exited_road(self, cx: float, cy: float, vy: float) -> bool:
        if self.bounds is None:
            return False
        bx1, by1, bx2, by2 = self.bounds
        return (cy > by2 - 12.0 and vy >= 0.0) or cx < bx1 + 6.0 or cx > bx2 - 6.0 or cy < by1

    def _active(self) -> List[Tuple[int, float, float, float, float, float, int, bool]]:
        cands = []
        for tid, tr in self.tracks.items():
            dis = tr["dis"]
            # Allow dis==0 (so frame-1 side anchors populate LineCounter) and coast confirmed hits>=2 up to coast_frames
            if dis > self.coast_frames or (dis > 0 and tr["hits"] < 2):
                continue
            bx1, by1, bx2, by2 = tr["box"]
            if dis == 0:
                cands.append((tid, bx1, by1, bx2, by2, tr["sc"], tr["ci"], False, tr["hits"]))
            else:
                decay = 0.90 ** dis
                dx = tr["vx"] * dis * decay
                dy = tr["vy"] * dis * decay
                pcx, pcy = tr["cx"] + dx, tr["cy"] + dy
                if self._exited_road(pcx, pcy, tr["vy"]):
                    continue
                cands.append((tid, bx1 + dx, by1 + dy, bx2 + dx, by2 + dy, tr["sc"], tr["ci"], True, tr["hits"]))

        if len(cands) <= 1:
            return [c[:8] for c in cands]

        # Rank live/veteran/higher-conf tracks first and drop overlapping twin tracks & interior car fragments
        cands.sort(key=lambda c: (1 if c[7] else 0, -c[8], -c[5], c[0]))
        rw_b = (self.bounds[2] - self.bounds[0]) if self.bounds is not None else 880.0
        rh_b = (self.bounds[3] - self.bounds[1]) if self.bounds is not None else 627.0
        kept: List[Tuple[int, float, float, float, float, float, int, bool]] = []
        for cand in cands:
            tid, cx1, cy1, cx2, cy2, csc, cci, cflag, _chits = cand
            ca = max(1.0, (cx2 - cx1) * (cy2 - cy1))
            c_is_m = cci in self.motor_cls_ids
            dup_twin = False
            for _lid, lx1, ly1, lx2, ly2, lsc, lci, lflag in kept:
                la = max(1.0, (lx2 - lx1) * (ly2 - ly1))
                l_is_m = lci in self.motor_cls_ids
                if c_is_m == l_is_m:
                    if _is_twin_vehicle_box((lx1, ly1, lx2, ly2), (cx1, cy1, cx2, cy2), lsc, csc, c_is_m, rw_b, rh_b):
                        dup_twin = True
                        break
                    continue
                iv = max(0.0, min(cx2, lx2) - max(cx1, lx1)) * max(0.0, min(cy2, ly2) - max(cy1, ly1))
                if iv <= 0.0:
                    continue
                if c_is_m and not l_is_m and (iv / ca) > (0.42 if lsc >= 0.14 else 0.58):
                    dup_twin = True
                    break
                if (not c_is_m) and l_is_m and cflag and (iv / la) > 0.36:
                    dup_twin = True
                    break
            if not dup_twin:
                kept.append((tid, cx1, cy1, cx2, cy2, csc, cci, cflag))
        kept.sort(key=lambda c: c[0])
        return kept

    def update(self, dets: List[Tuple[float, float, float, float, float, int]]) -> List[Tuple[int, float, float, float, float, float, int, bool]]:
        from scipy.optimize import linear_sum_assignment

        if not self.tracks:
            for d in dets:
                self._register(*d)
            return self._active()

        if not dets:
            for tid in list(self.tracks):
                tr = self.tracks[tid]
                tr["dis"] += 1
                if tr["dis"] > self.max_disappeared or (tr["dis"] >= 2 and self._exited_road(tr["cx"], tr["cy"], tr["vy"])):
                    del self.tracks[tid]
            return self._active()

        tids = list(self.tracks)
        cost = np.full((len(tids), len(dets)), 1e6, dtype=np.float32)
        for ti, tid in enumerate(tids):
            tr = self.tracks[tid]
            tr_is_motor = tr["ci"] in self.motor_cls_ids
            steps = min(5, tr["dis"] + 1)
            decay = 0.90 ** tr["dis"]
            px = tr["cx"] + tr["vx"] * steps * decay
            py = tr["cy"] + tr["vy"] * steps * decay
            bx1, by1, bx2, by2 = tr["box"]
            ba = max(1.0, (bx2 - bx1) * (by2 - by1))
            if tr_is_motor:
                lim = min(145.0, max(52.0, max(bx2 - bx1, by2 - by1) * 1.05) + min(tr["dis"], 8) * 4.5)
            else:
                lim = min(185.0, max(58.0, max(bx2 - bx1, by2 - by1) * 0.95) + min(tr["dis"], 10) * 4.5)
            back_tol = max(16.0, (by2 - by1) * 0.24)
            for di, (x1, y1, x2, y2, d_sc, d_ci) in enumerate(dets):
                dcx, dcy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
                dist = math.hypot(px - dcx, py - dcy)
                if dist > lim:
                    continue
                ix1, iy1 = max(bx1, x1), max(by1, y1)
                ix2, iy2 = min(bx2, x2), min(by2, y2)
                iou = 0.0
                da = max(1.0, (x2 - x1) * (y2 - y1))
                if ix2 > ix1 and iy2 > iy1:
                    inter = (ix2 - ix1) * (iy2 - iy1)
                    iou = inter / max(1.0, ba + da - inter)
                # Block coasted tracks from hijacking dots already owned by an active nearby vehicle (#525->#550)
                if tr["dis"] >= 2 and (d_sc < 0.16 or dist > 55.0) and iou < 0.20:
                    owned = any(
                        oid != tid
                        and otr["dis"] == 0
                        and otr["hits"] >= 4
                        and (tr_is_motor == (otr["ci"] in self.motor_cls_ids))
                        and math.hypot(otr["cx"] - dcx, otr["cy"] - dcy) < 42.0
                        for oid, otr in self.tracks.items()
                    )
                    if owned:
                        continue
                # Prevent stopped/queue car tracks from hijacking giant buses while letting growing bikes stay tracked
                if tr["hits"] >= 3 and iou < 0.50 and (max(ba, da) / max(1.0, min(ba, da))) > 3.4:
                    continue
                # Prevent crossed or coasting tracks from jumping backward onto trailing platoon vehicles
                if tr.get("crossed") and dcy < tr["cy"] - 6.0 and iou < 0.48:
                    continue
                if tr["dis"] >= 5 and iou == 0.0 and dcy < tr["cy"] - 6.0:
                    continue
                if tr["vy"] > 1.2 and dcy < tr["cy"] - 10.0 and iou < 0.48:
                    continue
                if dcy < tr["cy"] - back_tol and iou < 0.42:
                    continue
                cls_mismatch = bool(self.motor_cls_ids and (tr_is_motor != (d_ci in self.motor_cls_ids)))
                if cls_mismatch and (tr["hits"] >= 2 or d_sc < 0.35 or iou < 0.72):
                    continue
                cost[ti, di] = dist - iou * 45.0 + (32.0 if cls_mismatch else 0.0)

        r_idx, c_idx = linear_sum_assignment(cost)
        matched_t, matched_d = set(), set()
        for r, c in zip(r_idx, c_idx):
            tid = tids[r]
            tr = self.tracks[tid]
            bx1, by1, bx2, by2 = tr["box"]
            if tr["ci"] in self.motor_cls_ids:
                pair_lim = min(145.0, max(52.0, max(bx2 - bx1, by2 - by1) * 1.05) + min(tr["dis"], 8) * 4.5)
            else:
                pair_lim = min(185.0, max(58.0, max(bx2 - bx1, by2 - by1) * 0.95) + min(tr["dis"], 10) * 4.5)
            if cost[r, c] > pair_lim:
                continue
            x1, y1, x2, y2, sc, ci = dets[c]
            dcx, dcy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
            gap = tr["dis"] + 1
            nvx, nvy = (dcx - tr["cx"]) / gap, (dcy - tr["cy"]) / gap
            if tr["hits"] == 1:
                tr["vx"], tr["vy"] = nvx, nvy
            else:
                tr["vx"] = 0.55 * tr["vx"] + 0.45 * nvx
                tr["vy"] = 0.55 * tr["vy"] + 0.45 * nvy
            tr["cx"], tr["cy"] = dcx, dcy
            tr["box"] = (x1, y1, x2, y2)
            tr["sc"], tr["ci"] = sc, ci
            tr["dis"] = 0
            tr["hits"] += 1
            matched_t.add(r)
            matched_d.add(c)

        for ti, tid in enumerate(tids):
            if ti not in matched_t:
                tr = self.tracks[tid]
                tr["dis"] += 1
                if tr["dis"] > self.max_disappeared or (tr["dis"] >= 2 and self._exited_road(tr["cx"], tr["cy"], tr["vy"])):
                    del self.tracks[tid]

        rw_b = (self.bounds[2] - self.bounds[0]) if self.bounds is not None else 880.0
        rh_b = (self.bounds[3] - self.bounds[1]) if self.bounds is not None else 627.0
        for di, d in enumerate(dets):
            if di not in matched_d:
                dx1, dy1, dx2, dy2, dsc, dci = d
                da = max(1.0, (dx2 - dx1) * (dy2 - dy1))
                d_is_m = dci in self.motor_cls_ids
                dup_live = False
                for tr in self.tracks.values():
                    if tr["dis"] > min(2, self.coast_frames) or (tr["dis"] > 0 and tr["hits"] < 2):
                        continue
                    tx1, ty1, tx2, ty2 = tr["box"]
                    if tr["dis"] > 0:
                        decay = 0.90 ** tr["dis"]
                        dx_t, dy_t = tr["vx"] * tr["dis"] * decay, tr["vy"] * tr["dis"] * decay
                        tx1, ty1, tx2, ty2 = tx1 + dx_t, ty1 + dy_t, tx2 + dx_t, ty2 + dy_t
                    ta = max(1.0, (tx2 - tx1) * (ty2 - ty1))
                    t_is_m = tr["ci"] in self.motor_cls_ids
                    if t_is_m == d_is_m:
                        if _is_twin_vehicle_box((tx1, ty1, tx2, ty2), (dx1, dy1, dx2, dy2), tr["sc"], dsc, d_is_m, rw_b, rh_b):
                            dup_live = True
                            break
                    elif d_is_m and not t_is_m:
                        iv = max(0.0, min(dx2, tx2) - max(dx1, tx1)) * max(0.0, min(dy2, ty2) - max(dy1, ty1))
                        if (iv / da) > 0.42 and (tr["hits"] >= 2 or tr["sc"] >= 0.14):
                            dup_live = True
                            break
                if not dup_live:
                    self._register(*d)

        return self._active()


class MotionAnalyzer:
    """Tugas 2 pipeline: active-ROI Gray -> CLAHE/Blur -> Adaptive Binary / Sobel99.5 / Shadow-Texture MOG2 -> Split."""

    def __init__(
        self,
        method: str = "mog2",
        width: int = 1280,
        height: int = 720,
        motion_thresh: Optional[int] = None,
        min_area: int = 700,
        bin_thresh: int = 127,
        edge_method: str = "sobel",
        edge_thresh: int = 50,
        roi: Optional[Tuple[int, int, int, int]] = None,
        use_clahe: bool = False,
    ) -> None:
        self.method = method if method in {"mog2", "knn", "diff", "off"} else "mog2"
        self.orig_w = max(1, int(width))
        self.orig_h = max(1, int(height))
        if roi is not None:
            rx1 = max(0, min(self.orig_w - 1, int(roi[0])))
            ry1 = max(0, min(self.orig_h - 1, int(roi[1])))
            rx2 = max(rx1 + 1, min(self.orig_w, int(roi[2])))
            ry2 = max(ry1 + 1, min(self.orig_h, int(roi[3])))
            self.roi = (rx1, ry1, rx2, ry2)
        else:
            self.roi = (0, 0, self.orig_w, self.orig_h)
        self.roi_w = max(1, self.roi[2] - self.roi[0])
        self.roi_h = max(1, self.roi[3] - self.roi[1])

        # Focus compute solely on the active road corridor at <=560px width for crisp detail
        self.proc_w = min(self.roi_w, 560)
        self.proc_h = max(64, int(round(self.roi_h * (self.proc_w / self.roi_w))) & ~1)
        self.sx = self.roi_w / self.proc_w
        self.sy = self.roi_h / self.proc_h
        self.use_clahe = bool(use_clahe)
        self._clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))

        scale = max(0.35, self.proc_w / 640.0)
        self.pad_x = 2
        self.pad_y = max(3, int(round(5 * scale)))
        self.noise_area = max(16.0, 22.0 * (scale ** 2))
        self.min_area = max(46.0, min(115.0, float(min_area) * (scale ** 2) * 0.25))
        self.bin_thresh = int(bin_thresh)
        self.edge_method = edge_method
        self.edge_thresh = int(edge_thresh)
        self.thresh = int(motion_thresh) if motion_thresh is not None else (28 if self.method == "diff" else 200)

        self.k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self.k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 4))
        self.k_close_bin = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 3))
        self.road_mask = _build_road_corridor_mask(self.proc_w, self.proc_h, self.roi[0] >= 40)
        self._road_pixels = max(1, cv2.countNonZero(self.road_mask)) if self.road_mask is not None else (self.proc_w * self.proc_h)
        self.prev_blur: Optional[np.ndarray] = None
        self.backsub = None
        if self.method == "mog2":
            self.backsub = cv2.createBackgroundSubtractorMOG2(history=400, varThreshold=13, detectShadows=True)
        elif self.method == "knn":
            self.backsub = cv2.createBackgroundSubtractorKNN(history=400, dist2Threshold=320.0, detectShadows=True)

    @staticmethod
    def _has_ridge_neck(dt: np.ndarray, p1: Tuple[int, int], p2: Tuple[int, int]) -> bool:
        """Return True when two distance peaks are separated by a deep pinch/valley (<48% of smaller peak)."""
        x1, y1 = p1
        x2, y2 = p2
        v1, v2 = float(dt[y1, x1]), float(dt[y2, x2])
        thresh = 0.48 * min(v1, v2)
        xs = np.linspace(x1, x2, 16).round().astype(np.int32)
        ys = np.linspace(y1, y2, 16).round().astype(np.int32)
        return float(dt[ys, xs].min()) < thresh

    def _split_multi_vehicle_rects(self, mask: np.ndarray, contours: list) -> List[Tuple[int, int, int, int]]:
        """Split touching vehicle clumps only when deep distance valleys separate peaks; keep single cars/buses intact."""
        pre_rects: List[Tuple[int, int, int, int]] = []
        peak_kernel = np.ones((7, 7), dtype=np.uint8)
        for c in contours:
            c_area = cv2.contourArea(c)
            if c_area < self.noise_area:
                continue
            bx, by, bw, bh = cv2.boundingRect(c)
            persp = max(0.22, ((by + bh * 0.5) / max(1, self.proc_h)) + 0.05)
            nw = (bw / max(1, self.proc_w)) / persp
            nh = (bh / max(1, self.proc_h)) / persp
            if nw > 0.145 or (nw * nh) > 0.042:
                sub = mask[by:by + bh, bx:bx + bw]
                dt = cv2.distanceTransform(sub, cv2.DIST_L2, 5)
                max_dt = float(dt.max())
                if max_dt >= 4.0:
                    min_peak_dt = max(3.6, min(6.2, 0.28 * max_dt))
                    peak_mask = (dt == cv2.dilate(dt, peak_kernel)) & (dt >= min_peak_dt)
                    py_idx, px_idx = np.where(peak_mask)
                    if len(px_idx) >= 2:
                        order = np.argsort(-dt[py_idx, px_idx])
                        min_sep_sq = max(12.0, 18.0 * persp) ** 2
                        peaks: List[Tuple[int, int]] = []
                        for oi in order:
                            px_i, py_i = int(px_idx[oi]), int(py_idx[oi])
                            if not all((px_i - qx) ** 2 + (py_i - qy) ** 2 >= min_sep_sq for qx, qy in peaks):
                                continue
                            # Only accept a secondary peak when separated from existing peaks by a true valley/neck
                            if peaks and not all(self._has_ridge_neck(dt, (px_i, py_i), q) for q in peaks):
                                continue
                            peaks.append((px_i, py_i))
                            if len(peaks) >= 8:
                                break
                        if len(peaks) >= 2:
                            fg_y, fg_x = np.where(sub > 0)
                            if len(fg_x) > 0:
                                p_arr = np.array(peaks, dtype=np.float32)
                                d2 = (fg_x[:, None].astype(np.float32) - p_arr[None, :, 0]) ** 2 + (
                                    fg_y[:, None].astype(np.float32) - p_arr[None, :, 1]
                                ) ** 2
                                labels = np.argmin(d2, axis=1)
                                added = 0
                                for j in range(len(peaks)):
                                    sel = (labels == j)
                                    if int(sel.sum()) < self.noise_area:
                                        continue
                                    xs, ys = fg_x[sel], fg_y[sel]
                                    rx_s = bx + int(xs.min())
                                    ry_s = by + int(ys.min())
                                    rw_s = int(xs.max() - xs.min()) + 1
                                    rh_s = int(ys.max() - ys.min()) + 1
                                    pre_rects.append((rx_s, ry_s, rw_s, rh_s))
                                    added += 1
                                if added > 0:
                                    continue
            pre_rects.append((bx, by, bw, bh))
        return pre_rects

    @staticmethod
    def _merge_vertical_parts(rects: List[Tuple[int, int, int, int]], max_merge_h: int = 80) -> List[Tuple[int, int, int, int]]:
        """Reunite tiny vertically split parts within one vehicle without chaining queue towers."""
        if len(rects) <= 1:
            return rects
        items = sorted(rects, key=lambda r: (r[1], r[0]))
        used = [False] * len(items)
        merged: List[Tuple[int, int, int, int]] = []
        for i, (ax, ay, aw, ah) in enumerate(items):
            if used[i]:
                continue
            used[i] = True
            ux1, uy1, ux2, uy2 = ax, ay, ax + aw, ay + ah
            acx = ax + aw * 0.5
            for j in range(i + 1, len(items)):
                if used[j]:
                    continue
                bx, by, bw, bh = items[j]
                bcx = bx + bw * 0.5
                if abs(acx - bcx) > 0.45 * max(4.0, float(min(ux2 - ux1, bw))):
                    continue
                v_gap = max(by - uy2, uy1 - (by + bh))
                if v_gap > max(4.0, 0.14 * max(uy2 - uy1, bh)):
                    continue
                if max(uy2, by + bh) - min(uy1, by) > max_merge_h:
                    continue
                if max(ux2, bx + bw) - min(ux1, bx) > 1.3 * max(ux2 - ux1, bw):
                    continue
                ux1 = min(ux1, bx)
                uy1 = min(uy1, by)
                ux2 = max(ux2, bx + bw)
                uy2 = max(uy2, by + bh)
                acx = (ux1 + ux2) * 0.5
                used[j] = True
            merged.append((ux1, uy1, ux2 - ux1, uy2 - uy1))
        return merged

    def step(self, frame_bgr: np.ndarray, compute_layers: bool = False) -> dict:
        rx1, ry1, rx2, ry2 = self.roi
        crop = frame_bgr[ry1:ry2, rx1:rx2] if self.roi != (0, 0, self.orig_w, self.orig_h) else frame_bgr
        small = (
            cv2.resize(crop, (self.proc_w, self.proc_h), interpolation=cv2.INTER_AREA)
            if (crop.shape[1] != self.proc_w or crop.shape[0] != self.proc_h)
            else crop
        )
        gray_raw = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        gray = self._clahe.apply(gray_raw) if self.use_clahe else gray_raw
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        grad_mag: Optional[np.ndarray] = None
        if self.method in {"mog2", "knn"} or compute_layers:
            gx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)
            grad_mag = cv2.magnitude(gx, gy)

        if self.method == "off":
            mask = np.zeros_like(gray)
            rects: List[Tuple[int, int, int, int]] = []
            scores: List[float] = []
            raw_contours = 0
        else:
            if self.method == "diff":
                if self.prev_blur is None:
                    self.prev_blur = blurred.astype(np.float32)
                    raw_mask = np.zeros_like(gray)
                else:
                    raw_mask = cv2.absdiff(cv2.convertScaleAbs(self.prev_blur), blurred)
                    cv2.accumulateWeighted(blurred, self.prev_blur, 0.14)
                _, mask = cv2.threshold(raw_mask, self.thresh, 255, cv2.THRESH_BINARY)
            else:
                raw_mask = self.backsub.apply(blurred)
                fg_strong = (raw_mask >= self.thresh)
                # Recover dark motorcycles/SUVs tagged as shadow (127) via strong edge texture
                grad_tex = (grad_mag >= 52.0) if grad_mag is not None else np.zeros_like(gray, dtype=bool)
                mask = np.where(fg_strong | ((raw_mask >= 100) & grad_tex), 255, 0).astype(np.uint8)

            if self.road_mask is not None:
                mask = cv2.bitwise_and(mask, self.road_mask)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.k_close)

            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            raw_contours = len(contours)
            pre_rects = self._split_multi_vehicle_rects(mask, contours)
            merged_small = self._merge_vertical_parts(pre_rects, max_merge_h=max(48, int(round(0.22 * self.proc_h))))
            cand = []
            for rx, ry, rw, rh in merged_small:
                persp = max(0.22, ((ry + rh * 0.5) / max(1, self.proc_h)) + 0.05)
                if (rw * rh) < (self.min_area * max(0.45, persp)):
                    continue
                if rw < 6 or rh < 7 or (persp > 0.65 and min(rw, rh) < 9) or (rw > rh * 3.6 and rh < 14):
                    continue
                fill = cv2.countNonZero(mask[ry:ry + rh, rx:rx + rw]) / max(1, rw * rh)
                if fill < 0.28:
                    continue
                cand.append((rx, ry, rw, rh, round(float(np.clip(0.36 + 0.56 * fill, 0.35, 0.94)), 3)))

            # Suppress internal sub-fragments (e.g. car hood/roof) sitting >=60% inside a larger vehicle box
            cand.sort(key=lambda item: item[2] * item[3], reverse=True)
            rects = []
            scores = []
            kept_small: List[Tuple[int, int, int, int]] = []
            for rx, ry, rw, rh, sc_v in cand:
                a_i = float(rw * rh)
                inside_big = False
                for ox, oy, ow, oh in kept_small:
                    if float(ow * oh) < 1.8 * a_i:
                        continue
                    ix = max(0, min(rx + rw, ox + ow) - max(rx, ox))
                    iy = max(0, min(ry + rh, oy + oh) - max(ry, oy))
                    if (ix * iy) / max(1.0, a_i) >= 0.60:
                        inside_big = True
                        break
                if inside_big:
                    continue
                kept_small.append((rx, ry, rw, rh))
                scores.append(sc_v)
                rects.append((
                    rx1 + int(round(rx * self.sx)),
                    ry1 + int(round(ry * self.sy)),
                    max(1, int(round(rw * self.sx))),
                    max(1, int(round(rh * self.sy))),
                ))

        fg_percent = float(cv2.countNonZero(mask)) * 100.0 / self._road_pixels
        out = {
            "gray": gray,
            "mask": mask,
            "proc_w": self.proc_w,
            "proc_h": self.proc_h,
            "rects": rects,
            "scores": scores,
            "fg_percent": round(fg_percent, 2),
            "contour_count": raw_contours,
        }
        if compute_layers:
            # Local background subtraction isolates both dark and bright vehicles from sunny/shaded asphalt
            bg_illum = cv2.GaussianBlur(blurred, (35, 35), 0)
            illum_diff = cv2.absdiff(blurred, bg_illum)
            diff_th = int(np.clip(28 + (self.bin_thresh - 127) * 0.28, 12, 110))
            _, binary = cv2.threshold(illum_diff, diff_th, 255, cv2.THRESH_BINARY)
            binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, self.k_open)
            binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, self.k_close_bin)
            if self.road_mask is not None:
                binary = cv2.bitwise_and(binary, self.road_mask)

            if self.edge_method == "canny":
                lo = max(16, int(self.edge_thresh * 0.8))
                edges = cv2.Canny(blurred, lo, min(255, int(lo * 2.5)))
            else:
                assert grad_mag is not None
                vals = grad_mag[self.road_mask > 0] if self.road_mask is not None else grad_mag
                ref_g = float(np.percentile(vals, 99.8)) if vals.size > 0 else 0.0
                if ref_g <= 1e-3:
                    ref_g = float(grad_mag.max())
                sobel_u8 = np.clip(grad_mag / ref_g * 255.0, 0, 255).astype(np.uint8) if ref_g > 0 else np.zeros_like(gray)
                sobel_th = min(220, int(round(self.edge_thresh * 1.4))) if self.edge_thresh > 0 else 0
                edges = cv2.threshold(sobel_u8, sobel_th, 255, cv2.THRESH_BINARY)[1] if sobel_th > 0 else sobel_u8
            if self.road_mask is not None:
                edges = cv2.bitwise_and(edges, self.road_mask)

            out["binary"] = binary
            out["edges"] = edges
            out["bin_percent"] = round(float(cv2.countNonZero(binary)) * 100.0 / self._road_pixels, 2)
        return out

    def warmup(self, cap: cv2.VideoCapture, target_frame: int, max_frames: int = 24) -> None:
        if self.method == "off" or target_frame <= 0:
            return
        w_start = max(0, target_frame - max_frames * 2)
        cap.set(cv2.CAP_PROP_POS_FRAMES, w_start)
        for i in range(target_frame - w_start):
            if not cap.grab():
                break
            if i % 2 == 0:
                ok, w_frame = cap.retrieve()
                if ok and w_frame is not None:
                    self.step(w_frame, compute_layers=False)


def inspect_tugas2_frame(
    video_path: str,
    sec: float = 45.0,
    method: str = "mog2",
    bin_thresh: int = 127,
    edge_method: str = "sobel",
    edge_thresh: int = 50,
    min_area: int = 700,
    use_clahe: bool = True,
) -> dict:
    """Compute all 6 Tugas 2 inspection layers + metrics on a target video timestamp."""
    import base64

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Gagal membuka video: {video_path}")
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
        target_idx = min(max(0, int(sec * fps)), max(0, total - 1))

        ok0, f0 = cap.read()
        roi = detect_content_roi(f0) if ok0 and f0 is not None else (0, 0, w, h)
        analyzer = MotionAnalyzer(
            method=method if method != "off" else "mog2",
            width=w,
            height=h,
            min_area=min_area,
            bin_thresh=bin_thresh,
            edge_method=edge_method,
            edge_thresh=edge_thresh,
            roi=roi,
            use_clahe=use_clahe,
        )
        analyzer.warmup(cap, target_idx, max_frames=12 if method == "diff" else 24)
        cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
        ok, frame = cap.read()
        if not ok or frame is None:
            raise RuntimeError("Gagal membaca frame pada detik tersebut.")

        proc_frame = apply_clahe_bgr(frame) if use_clahe else frame
        res = analyzer.step(frame, compute_layers=True)

        moving_img = proc_frame.copy()
        for rx, ry, rw, rh in res["rects"]:
            cv2.rectangle(moving_img, (rx, ry), (rx + rw, ry + rh), (34, 197, 94), 2)

        def _enc(img: np.ndarray) -> str:
            small = cv2.resize(img, (640, max(180, int(round(640 * h / max(1, w))))))
            ok_j, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 80])
            return base64.b64encode(buf.tobytes()).decode("ascii") if ok_j else ""

        return {
            "sec": round(target_idx / fps, 2),
            "frame_idx": target_idx,
            "method": analyzer.method,
            "edge_method": edge_method,
            "use_clahe": use_clahe,
            "fg_percent": res["fg_percent"],
            "bin_percent": res["bin_percent"],
            "contour_count": res["contour_count"],
            "merged_boxes": len(res["rects"]),
            "layers": {
                "orig": _enc(proc_frame),
                "gray": _enc(res["gray"]),
                "binary": _enc(res["binary"]),
                "edges": _enc(res["edges"]),
                "mask": _enc(res["mask"]),
                "motion": _enc(moving_img),
            },
        }
    finally:
        cap.release()


class BrowserVideoWriter:
    """Write browser-compatible H.264 MP4 via imageio-ffmpeg pipe, falling back to OpenCV mp4v."""

    def __init__(self, out_path: str, width: int, height: int, fps: float):
        self.out_path = out_path
        self.width = width
        self.height = height
        self.fps = max(1.0, fps)
        self.proc: Optional[subprocess.Popen] = None
        self.cv_writer: Optional[cv2.VideoWriter] = None
        self.codec_used = "unknown"

        try:
            import imageio_ffmpeg
            ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
            cmd = [
                ffmpeg_exe,
                "-y",
                "-f", "rawvideo",
                "-vcodec", "rawvideo",
                "-pix_fmt", "bgr24",
                "-s", f"{width}x{height}",
                "-r", f"{self.fps:.2f}",
                "-i", "-",
                "-an",
                "-c:v", "libx264",
                "-preset", "superfast",
                "-crf", "28",
                "-maxrate", "900k",
                "-bufsize", "1800k",
                "-g", "15",
                "-keyint_min", "15",
                "-sc_threshold", "0",
                "-threads", "0",
                "-pix_fmt", "yuv420p",
                "-movflags", "+faststart",
                out_path,
            ]
            creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
            self.proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=creationflags,
            )
            self.codec_used = "h264 (ffmpeg)"
        except Exception:
            self.proc = None
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self.cv_writer = cv2.VideoWriter(out_path, fourcc, self.fps, (width, height))
            self.codec_used = "mp4v (opencv fallback)"

    def write(self, frame: np.ndarray) -> None:
        if self.proc is not None and self.proc.stdin is not None:
            self.proc.stdin.write(frame.tobytes())
        elif self.cv_writer is not None:
            self.cv_writer.write(frame)

    def close(self) -> None:
        if self.proc is not None:
            try:
                if self.proc.stdin:
                    self.proc.stdin.close()
                self.proc.wait(timeout=30)
            except Exception:
                self.proc.kill()
        if self.cv_writer is not None:
            self.cv_writer.release()


def _fmt_time(sec: float) -> str:
    sec_i = max(0, int(sec))
    return f"{sec_i // 60:02d}:{sec_i % 60:02d}"


def _build_traffic_insights(
    meta: dict,
    crossing_events: List[dict],
    track_summaries: List[dict],
) -> dict:
    """Compute layperson-friendly proportions, interval waves, movement breakdowns, and conclusions."""
    stage = str(meta.get("analysis_stage", "tahap8"))
    stage_names = {
        "tahap1": "Tahap 1 (Video Asli)",
        "tahap2": "Tahap 2 (Hapus Background)",
        "tahap3": "Tahap 3 (Grayscale)",
        "tahap4": "Tahap 4 (Canny)",
        "tahap5": "Tahap 5 (Moving Object)",
        "tahap6": "Tahap 6 (Bounding Box)",
        "tahap7": "Tahap 7 (Centeroid)",
        "tahap8": "Tahap 8 (Yolo/Bytrack/KNN)",
    }
    stage_human = stage_names.get(stage, stage)

    n_cross = len(crossing_events)
    n_tracks = len(track_summaries)
    cross_counts: Dict[str, int] = defaultdict(int)
    cross_confs: Dict[str, List[float]] = defaultdict(list)
    dir_counts: Dict[str, int] = defaultdict(int)
    for ev in crossing_events:
        sp = str(ev.get("Jenis Kendaraan", "mobil")).lower()
        cross_counts[sp] += 1
        cross_confs[sp].append(float(ev.get("Confidence", 0.0) or 0.0))
        dir_counts[str(ev.get("Arah Lintasan", "-"))] += 1

    track_counts: Dict[str, int] = defaultdict(int)
    track_confs: Dict[str, List[float]] = defaultdict(list)
    motion_counts: Dict[str, int] = defaultdict(int)
    speeds: List[float] = []
    durs: List[float] = []
    for ts in track_summaries:
        sp = str(ts.get("Jenis Kendaraan", "mobil")).lower()
        track_counts[sp] += 1
        track_confs[sp].append(float(ts.get("Avg Confidence", 0.0) or 0.0))
        motion_counts[str(ts.get("Status Gerak", "Melaju Normal"))] += 1
        speeds.append(float(ts.get("Kecepatan Rata-rata (px/s)", 0.0) or 0.0))
        durs.append(float(ts.get("Durasi Terlihat (s)", 0.0) or 0.0))
    if not track_summaries and crossing_events:
        for ev in crossing_events:
            motion_counts[str(ev.get("Status Gerak", "Melaju Normal"))] += 1
            speeds.append(float(ev.get("Kecepatan (px/s)", 0.0) or 0.0))

    extra_species = sorted(sp for sp in set(cross_counts) | set(track_counts) if sp not in VEHICLE_CLASSES)
    species_order = [*VEHICLE_CLASSES, *extra_species]

    # Rank classes by crossing volume (or tracked count on non-counting stages) for plain-language labels
    rank_basis = cross_counts if n_cross > 0 else track_counts
    ranked_non_zero = [sp for sp, c in sorted(rank_basis.items(), key=lambda x: (-x[1], x[0])) if c > 0]
    prop_rows = []
    for sp in species_order:
        mc = cross_counts.get(sp, 0)
        tc = track_counts.get(sp, 0)
        confs = cross_confs[sp] if cross_confs[sp] else track_confs[sp]
        avg_c = (sum(confs) / len(confs)) if confs else 0.0
        if sp in ranked_non_zero:
            idx_r = ranked_non_zero.index(sp)
            note = "Paling Dominan" if idx_r == 0 else ("Terbanyak Kedua" if idx_r == 1 else "Minoritas")
        else:
            note = "Tidak Terdeteksi"
        prop_rows.append({
            "species": sp,
            "label": sp.capitalize(),
            "melintas": mc,
            "pct_melintas": (mc / n_cross) if n_cross > 0 else 0.0,
            "terlacak": tc,
            "pct_terlacak": (tc / n_tracks) if n_tracks > 0 else 0.0,
            "avg_conf": avg_c,
            "keterangan": note,
        })

    # Interval wave breakdown matching web dashboard (15s for <=120s clips, 60s for longer clips)
    start_sec = float(meta.get("start_sec", 0.0) or 0.0)
    analyzed_dur = float(meta.get("analyzed_dur", 0.0) or 0.0)
    end_sec = float(meta.get("end_sec", 0.0) or 0.0)
    dur = max(1.0, analyzed_dur if analyzed_dur > 0 else max(1.0, end_sec - start_sec))
    step_sec = 15 if dur <= 120.0 else 60
    n_buckets = max(2, math.ceil(dur / step_sec))
    interval_rows = []
    for bi in range(n_buckets):
        bs = start_sec + bi * step_sec
        be = min(start_sec + dur, bs + step_sec)
        lbl = f"{_fmt_time(bs)} - {_fmt_time(be)}" if step_sec < 60 else f"Menit {bi + 1}"
        row_iv: Dict[str, object] = {"Rentang": lbl}
        for sp in species_order:
            row_iv[sp] = 0
        row_iv["Total"] = 0
        interval_rows.append(row_iv)

    for ev in crossing_events:
        t_parts = str(ev.get("Waktu Video", "0:0")).split(":")
        try:
            sec_ev = int(t_parts[0]) * 60 + float(t_parts[1])
        except Exception:
            sec_ev = start_sec
        idx_b = min(n_buckets - 1, max(0, int((sec_ev - start_sec) // step_sec)))
        sp_ev = str(ev.get("Jenis Kendaraan", "mobil")).lower()
        if sp_ev in interval_rows[idx_b]:
            interval_rows[idx_b][sp_ev] = int(interval_rows[idx_b][sp_ev]) + 1
        interval_rows[idx_b]["Total"] = int(interval_rows[idx_b]["Total"]) + 1

    avg_spd = (sum(speeds) / len(speeds)) if speeds else 0.0
    avg_dur = (sum(durs) / len(durs)) if durs else 0.0
    all_confs = [c for lst in (cross_confs if n_cross > 0 else track_confs).values() for c in lst]
    overall_conf = float(meta.get("avg_confidence", (sum(all_confs) / len(all_confs)) if all_confs else 0.0) or 0.0)

    conclusions: List[Tuple[str, str]] = []
    if n_cross > 0:
        ratio_pct = (n_cross / max(1, n_tracks)) * 100.0 if n_tracks > 0 else 100.0
        untracked_tail = max(0, n_tracks - n_cross)
        conclusions.append((
            "Volume & Efektivitas Hitung",
            f"Selama {dur:.1f} detik video, tercatat {n_cross} kendaraan melintasi garis virtual dari {n_tracks} ID unik terlacak "
            f"({ratio_pct:.1f}% terhitung menyeberang; {untracked_tail} kendaraan sisanya belum melewati garis saat video selesai)."
        ))
        top_sp = ranked_non_zero[0] if ranked_non_zero else "motor"
        top_cnt = cross_counts[top_sp]
        top_pct = (top_cnt / n_cross) * 100.0
        rest_parts = [
            f"{sp.capitalize()} {cross_counts[sp]} ({(cross_counts[sp] / n_cross) * 100.0:.1f}%)"
            for sp in ranked_non_zero[1:]
        ]
        rest_txt = ", diikuti " + ", ".join(rest_parts) if rest_parts else ""
        conclusions.append((
            "Proporsi & Dominasi Jenis",
            f"Arus lalu lintas didominasi {top_sp.capitalize()} sebanyak {top_cnt} unit ({top_pct:.1f}%){rest_txt}."
        ))
        top_dir, top_dir_cnt = max(dir_counts.items(), key=lambda x: x[1])
        peak_row = max(interval_rows, key=lambda r: int(r["Total"]))
        conclusions.append((
            "Arah & Waktu Puncak",
            f"Mayoritas kendaraan bergerak {top_dir} ({top_dir_cnt} dari {n_cross} lintasan, {(top_dir_cnt / n_cross) * 100.0:.1f}%). "
            f"Volume tertinggi terjadi pada rentang {peak_row['Rentang']} dengan {peak_row['Total']} kendaraan melintas."
        ))
        fast_c = motion_counts.get("Melaju Cepat", 0)
        norm_c = motion_counts.get("Melaju Normal", 0)
        slow_c = motion_counts.get("Berhenti / Macet", 0)
        m_tot = max(1, fast_c + norm_c + slow_c)
        flow_desc = "lancar terkendali" if ((fast_c + norm_c) / m_tot) >= 0.75 else "padat / melambat"
        conclusions.append((
            "Pergerakan & Kelancaran",
            f"Dari {n_tracks or n_cross} kendaraan teramati, rata-rata melaju {avg_spd:.1f} px/s selama rata-rata {avg_dur:.1f} detik "
            f"({fast_c} Melaju Cepat, {norm_c} Melaju Normal, {slow_c} Berhenti/Macet) sehingga kondisi arus tergolong {flow_desc}."
        ))
    elif n_tracks > 0:
        top_sp = ranked_non_zero[0] if ranked_non_zero else "motor"
        conclusions.append((
            "Hasil Tahap Pembelajaran",
            f"{stage_human} melacak {n_tracks} kendaraan unik (terbanyak {top_sp.capitalize()} {track_counts[top_sp]} unit) dengan rata-rata kecepatan {avg_spd:.1f} px/s. "
            f"Penghitungan melintas garis aktif pada Tahap 8 (Yolo/Bytrack/KNN)."
        ))
    else:
        conclusions.append((
            "Hasil Prapemrosesan Citra",
            f"{stage_human} berjalan tanpa penghitungan garis ({float(meta.get('avg_fg_percent', 0.0)):.1f}% area gerak, {float(meta.get('avg_bin_percent', 0.0)):.1f}% piksel tepi). "
            f"Gunakan Tahap 8 (Yolo/Bytrack/KNN) untuk mendeteksi, mengklasifikasikan, dan menghitung kendaraan."
        ))

    conclusions.append((
        "Kinerja Model & Sistem",
        f"Diproses menggunakan {meta.get('model_name', '-')} pada {meta.get('device', 'CPU')} dengan kecepatan {float(meta.get('proc_fps', 0.0)):.1f} FPS "
        f"dan rata-rata tingkat keyakinan deteksi {overall_conf * 100.0:.1f}%."
    ))

    return {
        "stage_human": stage_human,
        "species_order": species_order,
        "prop_rows": prop_rows,
        "dir_counts": dict(dir_counts),
        "motion_counts": {k: motion_counts.get(k, 0) for k in ("Melaju Cepat", "Melaju Normal", "Berhenti / Macet")},
        "avg_speed": round(avg_spd, 1),
        "avg_dur": round(avg_dur, 1),
        "overall_conf": round(overall_conf, 3),
        "step_sec": step_sec,
        "interval_rows": interval_rows,
        "conclusions": conclusions,
    }


def export_excel_report(
    excel_path: str,
    meta: dict,
    crossing_events: List[dict],
    track_summaries: List[dict],
    comparison_rows: List[dict],
    insights: Optional[dict] = None,
) -> str:
    """Export clean, beginner-friendly 5-worksheet Excel workbook with native charts and executive conclusions."""
    insights = insights or _build_traffic_insights(meta, crossing_events, track_summaries)
    species_order: List[str] = insights["species_order"]
    prop_rows: List[dict] = insights["prop_rows"]
    interval_rows: List[dict] = insights["interval_rows"]
    dir_counts: Dict[str, int] = insights["dir_counts"]
    motion_counts: Dict[str, int] = insights["motion_counts"]
    n_cross = len(crossing_events)
    n_tracks = len(track_summaries)

    df_events = pd.DataFrame(crossing_events)
    if df_events.empty:
        df_events = pd.DataFrame(
            columns=["Waktu Video", "Menit Ke", "Track ID", "Jenis Kendaraan", "Confidence", "Arah Lintasan", "Kecepatan (px/s)", "Status Gerak"]
        )

    # Sheet 2 DataFrame: per_menit (header on A1 for direct DataFrame readers)
    if crossing_events:
        piv = pd.pivot_table(
            df_events,
            index="Menit Ke",
            columns="Jenis Kendaraan",
            values="Track ID",
            aggfunc="count",
            fill_value=0,
        ).reset_index()
        extra_cols = [c for c in piv.columns if c != "Menit Ke" and c not in VEHICLE_CLASSES]
        for vc in VEHICLE_CLASSES:
            if vc not in piv.columns:
                piv[vc] = 0
        species_cols = [*VEHICLE_CLASSES, *extra_cols]
        piv["Total Per Menit"] = piv[species_cols].sum(axis=1)
        piv["Menit Ke"] = piv["Menit Ke"].apply(lambda m: f"Menit {m}")
        df_per_min = piv[["Menit Ke", *species_cols, "Total Per Menit"]]
    else:
        df_per_min = pd.DataFrame(columns=["Menit Ke", *VEHICLE_CLASSES, "Total Per Menit"])

    df_tracks = pd.DataFrame(track_summaries) if track_summaries else pd.DataFrame(
        columns=["Track ID", "Jenis Kendaraan", "Avg Confidence", "Durasi Terlihat (s)", "Jarak Tempuh (px)", "Kecepatan Rata-rata (px/s)", "Status Gerak", "Melintas Garis"]
    )
    df_comp = pd.DataFrame(comparison_rows) if comparison_rows else pd.DataFrame(
        columns=["Model", "Mode", "Tahap", "Rentang (s)", "Total Melintas", "ID Unik", "Avg Confidence", "FPS Proses", "Jenis Terdeteksi"]
    )

    with pd.ExcelWriter(excel_path, engine="xlsxwriter") as writer:
        wb = writer.book
        # Unified Hallmark Almanac + Unslop editorial palette (Segoe UI, cool paper well, 1 Cobalt accent, horizontal rules only)
        FONT = "Segoe UI"
        C_INK = "#141923"
        C_SUB = "#475569"
        C_MUTED = "#64748B"
        C_WELL = "#F4F6F9"
        C_ZEBRA = "#F8FAFC"
        C_RULE = "#E2E8F0"
        C_FIRM = "#1E293B"
        C_ACCENT = "#2563EB"

        f_title = wb.add_format({"font_name": FONT, "bold": True, "font_size": 17, "font_color": C_INK, "valign": "vcenter", "align": "left"})
        f_subtitle = wb.add_format({"font_name": FONT, "font_size": 9.5, "font_color": C_MUTED, "valign": "vcenter", "align": "left", "bottom": 2, "bottom_color": C_FIRM})
        f_sec = wb.add_format({"font_name": FONT, "bold": True, "font_size": 11.5, "font_color": C_INK, "valign": "vcenter", "align": "left", "bottom": 2, "bottom_color": C_FIRM})

        # KPI stat cards (quiet tinted well, top rule only, crisp white divider gap via thick white side border)
        def _mk_kpi(role: str, accent_top: bool = False):
            spec = {
                "font_name": FONT,
                "bg_color": C_WELL,
                "valign": "vcenter",
                "align": "left",
                "indent": 1,
                "left": 5,
                "left_color": "#FFFFFF",
                "right": 5,
                "right_color": "#FFFFFF",
            }
            if role == "lbl":
                spec.update({"font_size": 9, "font_color": C_MUTED, "top": 2, "top_color": C_ACCENT if accent_top else "#CBD5E1"})
            elif role == "val":
                spec.update({"font_size": 17, "bold": True, "font_color": C_ACCENT if accent_top else C_INK, "num_format": "#,##0"})
            else:
                spec.update({"font_size": 8.5, "font_color": C_SUB, "bottom": 1, "bottom_color": C_RULE})
            return wb.add_format(spec)

        k_pri_lbl, k_pri_val, k_pri_sub = _mk_kpi("lbl", True), _mk_kpi("val", True), _mk_kpi("sub", True)
        k_sec_lbl, k_sec_val, k_sec_sub = _mk_kpi("lbl", False), _mk_kpi("val", False), _mk_kpi("sub", False)

        # Clean borderless horizontal-rule table formats
        f_th = wb.add_format({"font_name": FONT, "bold": True, "font_size": 9.5, "font_color": C_SUB, "bg_color": "#FFFFFF", "valign": "vcenter", "align": "right", "bottom": 2, "bottom_color": "#94A3B8", "text_wrap": True})
        f_th_l = wb.add_format({"font_name": FONT, "bold": True, "font_size": 9.5, "font_color": C_SUB, "bg_color": "#FFFFFF", "valign": "vcenter", "align": "left", "bottom": 2, "bottom_color": "#94A3B8"})
        f_th_c = wb.add_format({"font_name": FONT, "bold": True, "font_size": 9.5, "font_color": C_SUB, "bg_color": "#FFFFFF", "valign": "vcenter", "align": "center", "bottom": 2, "bottom_color": "#94A3B8"})

        def _mk(bg: str, align: str = "left", num_fmt: Optional[str] = None, bold: bool = False, wrap: bool = False, fg: str = C_INK, btm: int = 1, btm_col: str = C_RULE, top: int = 0, top_col: str = C_RULE, sz: float = 9.5):
            spec = {"font_name": FONT, "font_size": sz, "font_color": fg, "bg_color": bg, "valign": "vcenter", "align": align, "bold": bold, "text_wrap": wrap, "bottom": btm, "bottom_color": btm_col}
            if top:
                spec.update({"top": top, "top_color": top_col})
            if num_fmt:
                spec["num_format"] = num_fmt
            return wb.add_format(spec)

        bgs = ("#FFFFFF", C_ZEBRA)
        f_txt = [_mk(bg, "left") for bg in bgs]
        f_txt_ind = [wb.add_format({"font_name": FONT, "font_size": 9.5, "font_color": C_INK, "bg_color": bg, "valign": "vcenter", "align": "left", "indent": 1, "bottom": 1, "bottom_color": C_RULE}) for bg in bgs]
        f_lbl = [_mk(bg, "left", bold=True) for bg in bgs]
        f_muted = [_mk(bg, "left", fg=C_SUB, sz=9) for bg in bgs]
        f_wrap = [_mk(bg, "left", wrap=True, fg=C_INK, sz=9.5) for bg in bgs]
        f_ctr = [_mk(bg, "center") for bg in bgs]
        f_int = [_mk(bg, "right", "#,##0") for bg in bgs]
        f_int_b = [_mk(bg, "right", "#,##0", bold=True) for bg in bgs]
        f_dec = [_mk(bg, "right", "0.0") for bg in bgs]
        f_pct = [_mk(bg, "right", "0.0%") for bg in bgs]
        f_tot_l = _mk(C_WELL, "left", bold=True, btm=2, btm_col=C_FIRM, top=1, top_col="#CBD5E1")
        f_subtot_l = _mk(C_WELL, "left", bold=True, btm=1, btm_col="#CBD5E1", top=1, top_col="#CBD5E1")
        f_subtot_l_bot = _mk(C_WELL, "left", bold=True, btm=2, btm_col=C_FIRM)
        f_tot_i = _mk(C_WELL, "right", "#,##0", bold=True, btm=2, btm_col=C_FIRM, top=1, top_col="#CBD5E1")
        f_tot_p = _mk(C_WELL, "right", "0.0%", bold=True, btm=2, btm_col=C_FIRM, top=1, top_col="#CBD5E1")
        f_peak = _mk("#EFF6FF", "center", bold=True, fg="#1D4ED8", sz=8.5)
        f_ok = _mk("#ECFDF5", "center", bold=True, fg="#166534", sz=9)
        f_no = _mk("#FEF2F2", "center", bold=True, fg="#991B1B", sz=9)

        def _clean_chart_chrome(ch, title_txt: str):
            ch.set_title({"name": title_txt, "name_font": {"name": FONT, "size": 10.5, "bold": True, "color": C_INK}})
            ch.set_chartarea({"border": {"none": True}, "fill": {"color": "#FFFFFF"}})
            ch.set_plotarea({"border": {"none": True}, "fill": {"color": "#FFFFFF"}})

        series_cols_hex = [C_ACCENT, "#D97706", "#0D9488", "#64748B", "#0284C7", "#EC4899"]

        # =====================================================================
        # SHEET 1: ringkasan (Calm Editorial Overview + Integrated Charts)
        # Grid B..I fits on a single screen without horizontal scrolling
        # =====================================================================
        ws = wb.add_worksheet("ringkasan")
        writer.sheets["ringkasan"] = ws
        ws.hide_gridlines(2)
        ws.set_landscape()
        ws.fit_to_pages(1, 0)
        ws.set_column("A:A", 3)
        ws.set_column("B:B", 20)
        ws.set_column("C:C", 13)
        ws.set_column("D:D", 16)
        ws.set_column("E:E", 16)
        ws.set_column("F:F", 16)
        ws.set_column("G:G", 16)
        ws.set_column("H:H", 16)
        ws.set_column("I:I", 16)
        ws.set_column("J:J", 3)

        ws.set_row(0, 10)
        ws.set_row(1, 30)
        ws.set_row(2, 22)
        ws.merge_range("B2:I2", "Laporan Pemantauan Lalu Lintas", f_title)
        sub_txt = (
            f"{meta.get('video_name', '-')}   —   Rentang {float(meta.get('start_sec', 0)):.1f}–{float(meta.get('end_sec', 0)):.1f} detik "
            f"({float(meta.get('analyzed_dur', 0)):.1f} dtk)   —   {insights['stage_human']}"
        )
        ws.merge_range("B3:I3", sub_txt, f_subtitle)
        ws.set_row(3, 12)

        # Hero Stat Strip (4 Equal-Width Editorial Wells in B4:I7, zero horizontal scroll)
        ws.set_row(4, 20)
        ws.set_row(5, 30)
        ws.set_row(6, 20)

        active_props = [r for r in prop_rows if (r["melintas"] if n_cross > 0 else r["terlacak"]) > 0]
        top_pr = max(active_props, key=lambda r: r["melintas"] if n_cross > 0 else r["terlacak"]) if active_props else prop_rows[0]
        peak_iv = max(interval_rows, key=lambda r: int(r["Total"])) if interval_rows else {"Rentang": "-", "Total": 0}
        m_sum = max(1, sum(motion_counts.values()))
        fast_pct = (motion_counts["Melaju Cepat"] / m_sum) * 100.0 if sum(motion_counts.values()) else 0.0

        if n_cross > 0:
            c1_lbl = "Kendaraan melintas garis"
            c1_val: object = n_cross
            c1_sub = f"{(n_cross / n_tracks * 100.0):.1f}% dari {n_tracks} kendaraan terlacak" if n_tracks > 0 else "Terhitung melewati garis virtual"
            c2_lbl = "Jenis paling dominan"
            c2_val = f"{top_pr['label']} · {top_pr['melintas']}"
            c2_sub = f"{top_pr['pct_melintas'] * 100.0:.1f}% dari seluruh lintasan"
            c3_lbl = "Kelancaran pergerakan"
            c3_val = f"{insights['avg_speed']:.1f} px/dtk"
            c3_sub = f"{fast_pct:.1f}% melaju cepat · {insights['avg_dur']:.1f} dtk di kamera"
            c4_lbl = "Waktu puncak arus"
            c4_val = str(peak_iv["Rentang"])
            c4_sub = f"{peak_iv['Total']} melintas · keyakinan {insights['overall_conf'] * 100.0:.1f}%"
        elif n_tracks > 0:
            c1_lbl = "Kendaraan terlacak unik"
            c1_val = n_tracks
            c1_sub = "Penghitungan garis aktif di Tahap 8"
            c2_lbl = "Jenis paling sering"
            c2_val = f"{top_pr['label']} · {top_pr['terlacak']}"
            c2_sub = f"{top_pr['pct_terlacak'] * 100.0:.1f}% dari seluruh kendaraan terlacak"
            c3_lbl = "Kelancaran pergerakan"
            c3_val = f"{insights['avg_speed']:.1f} px/dtk"
            c3_sub = f"{fast_pct:.1f}% melaju cepat · {insights['avg_dur']:.1f} dtk"
            c4_lbl = "Keyakinan deteksi"
            c4_val = f"{insights['overall_conf'] * 100.0:.1f}%"
            c4_sub = f"{insights['stage_human']}"
        else:
            c1_lbl = "Area gerak rata-rata"
            c1_val = f"{float(meta.get('avg_fg_percent', 0.0)):.1f}%"
            c1_sub = "Tahap prapemrosesan citra"
            c2_lbl = "Piksel tepi rata-rata"
            c2_val = f"{float(meta.get('avg_bin_percent', 0.0)):.1f}%"
            c2_sub = "Aktif pada tahap deteksi tepi Canny"
            c3_lbl = "Kecepatan proses"
            c3_val = f"{float(meta.get('proc_fps', 0.0)):.1f} FPS"
            c3_sub = str(meta.get("device", "CPU"))
            c4_lbl = "Rekomendasi"
            c4_val = "Tahap 8"
            c4_sub = "Pilih Yolo/Bytrack/KNN untuk hitung"

        cards = [
            (1, c1_lbl, c1_val, c1_sub, True),
            (3, c2_lbl, c2_val, c2_sub, False),
            (5, c3_lbl, c3_val, c3_sub, False),
            (7, c4_lbl, c4_val, c4_sub, False),
        ]
        for col_start, lbl, val, sub, is_pri in cards:
            fl, fv, fs = (k_pri_lbl, k_pri_val, k_pri_sub) if is_pri else (k_sec_lbl, k_sec_val, k_sec_sub)
            ws.merge_range(4, col_start, 4, col_start + 1, lbl, fl)
            ws.merge_range(5, col_start, 5, col_start + 1, val, fv)
            ws.merge_range(6, col_start, 6, col_start + 1, sub, fs)

        ws.set_row(7, 14)

        # Section: Layperson Conclusions right near the top so users immediately understand the outcome
        r_conc = 8
        ws.set_row(r_conc, 25)
        ws.merge_range(r_conc, 1, r_conc, 8, "Hasil analisis dan kesimpulan", f_sec)
        for idx, (c_title, c_body) in enumerate(insights["conclusions"]):
            r_i = r_conc + 1 + idx
            z = idx % 2
            lines_est = max(1, math.ceil(len(c_body) / 96))
            ws.set_row(r_i, max(24, lines_est * 16 + 8))
            ws.merge_range(r_i, 1, r_i, 2, c_title, f_lbl[z])
            ws.merge_range(r_i, 3, r_i, 8, c_body, f_wrap[z])

        r_cur = r_conc + 1 + len(insights["conclusions"])
        ws.set_row(r_cur, 14)
        r_cur += 1

        # Section: Vehicle Proportions (Left B..E) + Horizontal Bar Chart (Right F..I)
        r_prop_sec = r_cur
        ws.set_row(r_prop_sec, 25)
        ws.merge_range(r_prop_sec, 1, r_prop_sec, 4, "Proporsi jenis kendaraan", f_sec)
        ws.merge_range(r_prop_sec, 5, r_prop_sec, 8, "Perbandingan jumlah kendaraan", f_sec)

        r_prop_hdr = r_prop_sec + 1
        ws.set_row(r_prop_hdr, 24)
        ws.write(r_prop_hdr, 1, "Jenis", f_th_l)
        ws.write(r_prop_hdr, 2, "Melintas", f_th)
        ws.write(r_prop_hdr, 3, "Proporsi", f_th)
        ws.write(r_prop_hdr, 4, "Terlacak unik", f_th)

        prop_start = r_prop_hdr + 1
        for idx, pr in enumerate(prop_rows):
            r_i = prop_start + idx
            z = idx % 2
            ws.set_row(r_i, 22)
            ws.write(r_i, 1, pr["label"], f_lbl[z])
            ws.write_number(r_i, 2, int(pr["melintas"]), f_int_b[z] if pr["melintas"] > 0 else f_int[z])
            ws.write_number(r_i, 3, float(pr["pct_melintas"]), f_pct[z])
            ws.write_number(r_i, 4, int(pr["terlacak"]), f_int[z])
        prop_end = prop_start + len(prop_rows) - 1

        r_prop_tot = prop_end + 1
        ws.set_row(r_prop_tot, 23)
        ws.write(r_prop_tot, 1, "Total", f_tot_l)
        ws.write_formula(r_prop_tot, 2, f"=SUM(C{prop_start + 1}:C{prop_end + 1})", f_tot_i, n_cross)
        ws.write_number(r_prop_tot, 3, 1.0 if n_cross > 0 else 0.0, f_tot_p)
        ws.write_formula(r_prop_tot, 4, f"=SUM(E{prop_start + 1}:E{prop_end + 1})", f_tot_i, n_tracks)

        if n_cross > 0 or n_tracks > 0:
            val_col = "C" if n_cross > 0 else "E"
            ch_prop = wb.add_chart({"type": "column"})
            _clean_chart_chrome(ch_prop, "Jumlah Melintas per Jenis" if n_cross > 0 else "Jumlah Terlacak per Jenis")
            ch_prop.add_series({
                "name": "Jumlah",
                "categories": f"=ringkasan!$B${prop_start + 1}:$B${prop_end + 1}",
                "values": f"=ringkasan!${val_col}${prop_start + 1}:${val_col}${prop_end + 1}",
                "fill": {"color": C_ACCENT},
                "data_labels": {"value": True, "font": {"name": FONT, "size": 9, "color": C_INK}},
            })
            ch_prop.set_legend({"none": True})
            ch_prop.set_x_axis({"line": {"color": "#CBD5E1"}, "num_font": {"name": FONT, "size": 9.5, "color": C_INK}})
            ch_prop.set_y_axis({"min": 0, "line": {"none": True}, "major_gridlines": {"visible": True, "line": {"color": C_RULE}}, "num_font": {"name": FONT, "size": 8.5, "color": C_MUTED}})
            ch_prop.set_size({"width": 445, "height": 200})
            ws.insert_chart(r_prop_hdr, 5, ch_prop, {"x_offset": 18, "y_offset": 2})

        r_cur = max(r_prop_tot, r_prop_hdr + 9) + 1
        ws.set_row(r_cur, 14)
        r_cur += 1

        # Section: Crossing & Movement Summary (Left B..E) + Speed Status Bar Chart (Right F..I)
        r_mov_sec = r_cur
        ws.set_row(r_mov_sec, 25)
        ws.merge_range(r_mov_sec, 1, r_mov_sec, 4, "Riwayat melintas & pergerakan individu", f_sec)
        ws.merge_range(r_mov_sec, 5, r_mov_sec, 8, "Distribusi kelancaran gerak", f_sec)

        r_mov_hdr = r_mov_sec + 1
        ws.set_row(r_mov_hdr, 24)
        ws.merge_range(r_mov_hdr, 1, r_mov_hdr, 2, "Kategori arah / gerak", f_th_l)
        ws.write(r_mov_hdr, 3, "Jumlah", f_th)
        ws.write(r_mov_hdr, 4, "Porsi (%)", f_th)

        mov_pct_rows: List[Tuple[str, int, float]] = []
        for d_lbl, d_cnt in sorted(dir_counts.items(), key=lambda x: -x[1]):
            mov_pct_rows.append((f"Arah: {d_lbl}", d_cnt, (d_cnt / n_cross) if n_cross > 0 else 0.0))
        if not mov_pct_rows:
            mov_pct_rows.append(("Arah lintasan", 0, 0.0))
        m_tot_cnt = sum(motion_counts.values())
        m_denom = max(1, m_tot_cnt)
        status_start_offset = len(mov_pct_rows)
        mov_pct_rows.extend([
            ("Melaju cepat", motion_counts["Melaju Cepat"], motion_counts["Melaju Cepat"] / m_denom if m_tot_cnt else 0.0),
            ("Melaju normal", motion_counts["Melaju Normal"], motion_counts["Melaju Normal"] / m_denom if m_tot_cnt else 0.0),
            ("Berhenti / macet", motion_counts["Berhenti / Macet"], motion_counts["Berhenti / Macet"] / m_denom if m_tot_cnt else 0.0),
        ])
        mov_start = r_mov_hdr + 1
        for idx, (m_lbl, m_cnt, m_pct) in enumerate(mov_pct_rows):
            r_i = mov_start + idx
            z = idx % 2
            ws.set_row(r_i, 22)
            ws.merge_range(r_i, 1, r_i, 2, m_lbl, f_lbl[z])
            ws.write_number(r_i, 3, int(m_cnt), f_int[z])
            ws.write_number(r_i, 4, float(m_pct), f_pct[z])

        # Dedicated cleanly labeled scalar rows (no mixed units in Percentage column!)
        r_spd = mov_start + len(mov_pct_rows)
        ws.set_row(r_spd, 22)
        ws.merge_range(r_spd, 1, r_spd, 2, "Kecepatan rata-rata", f_subtot_l)
        ws.write_number(r_spd, 3, float(insights["avg_speed"]), _mk(C_WELL, "right", "0.0", bold=True, btm=1, btm_col="#CBD5E1", top=1, top_col="#CBD5E1"))
        ws.write(r_spd, 4, "px / detik", _mk(C_WELL, "right", fg=C_SUB, btm=1, btm_col="#CBD5E1", top=1, top_col="#CBD5E1"))

        r_dur = r_spd + 1
        ws.set_row(r_dur, 22)
        ws.merge_range(r_dur, 1, r_dur, 2, "Lama rata-rata terlihat", f_subtot_l_bot)
        ws.write_number(r_dur, 3, float(insights["avg_dur"]), _mk(C_WELL, "right", "0.0", bold=True, btm=2, btm_col=C_FIRM))
        ws.write(r_dur, 4, "detik", _mk(C_WELL, "right", fg=C_SUB, btm=2, btm_col=C_FIRM))

        if m_tot_cnt > 0:
            st_r1 = mov_start + status_start_offset + 1
            st_r2 = st_r1 + 2
            ch_mov_sum = wb.add_chart({"type": "column"})
            _clean_chart_chrome(ch_mov_sum, "Sebaran Kecepatan Kendaraan")
            ch_mov_sum.add_series({
                "name": "Kendaraan",
                "categories": f"=ringkasan!$B${st_r1}:$B${st_r2}",
                "values": f"=ringkasan!$D${st_r1}:$D${st_r2}",
                "fill": {"color": C_ACCENT},
                "data_labels": {"value": True, "font": {"name": FONT, "size": 9, "color": C_INK}},
            })
            ch_mov_sum.set_legend({"none": True})
            ch_mov_sum.set_x_axis({"line": {"color": "#CBD5E1"}, "num_font": {"name": FONT, "size": 9.5, "color": C_INK}})
            ch_mov_sum.set_y_axis({"min": 0, "line": {"none": True}, "major_gridlines": {"visible": True, "line": {"color": C_RULE}}, "num_font": {"name": FONT, "size": 8.5, "color": C_MUTED}})
            ch_mov_sum.set_size({"width": 445, "height": 195})
            ws.insert_chart(r_mov_hdr, 5, ch_mov_sum, {"x_offset": 18, "y_offset": 2})

        r_cur = max(r_dur, r_mov_hdr + 8) + 1
        ws.set_row(r_cur, 14)
        r_cur += 1

        # Section: Full-Width Traffic Trend Chart + Clean Interval Breakdown Table Below
        r_iv_sec = r_cur
        ws.set_row(r_iv_sec, 25)
        iv_title = "Tren arus kendaraan per 15 detik" if insights["step_sec"] < 60 else "Tren arus kendaraan per menit"
        ws.merge_range(r_iv_sec, 1, r_iv_sec, 8, iv_title, f_sec)

        has_line = bool(n_cross > 0 and interval_rows)
        r_chart_top = r_iv_sec + 1
        if has_line:
            for cr in range(14):
                ws.set_row(r_chart_top + cr, 19)
            r_iv_hdr = r_chart_top + 14
        else:
            r_iv_hdr = r_chart_top

        ws.set_row(r_iv_hdr, 24)
        iv_headers = ["Rentang waktu", *[sp.capitalize() for sp in species_order], "Total"]
        for ci, h_lbl in enumerate(iv_headers):
            ws.write(r_iv_hdr, 1 + ci, h_lbl, f_th_l if ci == 0 else f_th)
        ws.merge_range(r_iv_hdr, 3 + len(species_order), r_iv_hdr, 8, "Keterangan", f_th_c)

        iv_start = r_iv_hdr + 1
        peak_val = max((int(r.get("Total", 0)) for r in interval_rows), default=0)
        for idx, iv_r in enumerate(interval_rows):
            r_i = iv_start + idx
            z = idx % 2
            ws.set_row(r_i, 21)
            tot_iv = int(iv_r.get("Total", 0))
            is_pk = (tot_iv == peak_val and peak_val > 0)
            ws.write(r_i, 1, str(iv_r["Rentang"]), f_lbl[z] if is_pk else f_txt[z])
            for sci, sp in enumerate(species_order):
                ws.write_number(r_i, 2 + sci, int(iv_r.get(sp, 0)), f_int[z])
            ws.write_number(r_i, 2 + len(species_order), tot_iv, f_int_b[z])
            ws.merge_range(r_i, 3 + len(species_order), r_i, 8, "Puncak arus" if is_pk else "-", f_peak if is_pk else f_ctr[z])
        iv_end = iv_start + len(interval_rows) - 1

        if has_line:
            ch_line = wb.add_chart({"type": "line"})
            _clean_chart_chrome(ch_line, iv_title)
            for sci, sp in enumerate(species_order):
                col_chr = chr(ord("C") + sci)
                ch_line.add_series({
                    "name": f"=ringkasan!${col_chr}${r_iv_hdr + 1}",
                    "categories": f"=ringkasan!$B${iv_start + 1}:$B${iv_end + 1}",
                    "values": f"=ringkasan!${col_chr}${iv_start + 1}:${col_chr}${iv_end + 1}",
                    "line": {"color": series_cols_hex[sci % len(series_cols_hex)], "width": 2.4},
                    "marker": {"type": "circle", "size": 5, "fill": {"color": series_cols_hex[sci % len(series_cols_hex)]}, "border": {"color": "#FFFFFF", "width": 1}},
                })
            ch_line.set_x_axis({"line": {"color": "#CBD5E1"}, "num_font": {"name": FONT, "size": 9, "color": C_SUB}})
            ch_line.set_y_axis({"line": {"none": True}, "major_gridlines": {"visible": True, "line": {"color": C_RULE}}, "num_font": {"name": FONT, "size": 9, "color": C_MUTED}})
            ch_line.set_legend({"position": "top", "font": {"name": FONT, "size": 9, "color": C_SUB}})
            ch_line.set_size({"width": 910, "height": 258})
            ws.insert_chart(r_chart_top, 1, ch_line, {"x_offset": 2, "y_offset": 4})

        # Bottom Section: Technical Video & Model Settings (tucked calmly below for reference)
        r_tech_sec = iv_end + 2
        ws.set_row(r_tech_sec - 1, 14)
        ws.set_row(r_tech_sec, 25)
        ws.merge_range(r_tech_sec, 1, r_tech_sec, 8, "Informasi video & pengaturan teknis", f_sec)
        tech_pairs = [
            ("File video", meta.get("video_name", "-"), "Resolusi & FPS asli", f"{meta.get('width', 0)}x{meta.get('height', 0)} @ {float(meta.get('fps', 0)):.2f} fps"),
            ("Model deteksi AI", f"{meta.get('model_name', '-')} ({meta.get('model_mode', '-')})", "Klasifikasi KNN", "Aktif (motor, mobil, minibus, bus)" if meta.get("use_knn", True) else "Nonaktif"),
            ("Ambang conf & stride", f"{meta.get('conf', 0.09)}  |  Stride {meta.get('frame_stride', 2)}", "Perangkat & kecepatan", f"{meta.get('device', 'CPU')}  ({float(meta.get('proc_fps', 0.0)):.1f} FPS)"),
        ]
        for idx, (l1, v1, l2, v2) in enumerate(tech_pairs):
            r_i = r_tech_sec + 1 + idx
            z = idx % 2
            ws.set_row(r_i, 22)
            ws.write(r_i, 1, l1, f_muted[z])
            ws.merge_range(r_i, 2, r_i, 4, str(v1), f_txt[z])
            ws.write(r_i, 5, l2, f_muted[z])
            ws.merge_range(r_i, 6, r_i, 8, str(v2), f_txt[z])

        # =====================================================================
        # Helper for Clean Data-First Sheets (Header at row 0 so pandas & Excel both work)
        # =====================================================================
        def _write_clean_table(sheet_name: str, df: pd.DataFrame, pct_cols: set, int_cols: set, dec_cols: set, ctr_cols: set) -> "xlsxwriter.worksheet.Worksheet":
            s_ws = wb.add_worksheet(sheet_name)
            writer.sheets[sheet_name] = s_ws
            s_ws.hide_gridlines(2)
            s_ws.freeze_panes(1, 0)
            cols = list(df.columns)
            for ci, cname in enumerate(cols):
                s_ws.write(0, ci, cname, f_th_c if cname in ctr_cols else (f_th if (cname in int_cols or cname in dec_cols or cname in pct_cols) else f_th_l))
            s_ws.set_row(0, 26)
            for ri in range(len(df)):
                row_vals = df.iloc[ri]
                z = ri % 2
                s_ws.set_row(ri + 1, 21)
                for ci, cname in enumerate(cols):
                    val = row_vals[cname]
                    if cname in pct_cols:
                        s_ws.write_number(ri + 1, ci, float(val) if pd.notna(val) else 0.0, f_pct[z])
                    elif cname in int_cols:
                        try:
                            s_ws.write_number(ri + 1, ci, int(val), f_int[z])
                        except Exception:
                            s_ws.write(ri + 1, ci, str(val), f_ctr[z])
                    elif cname in dec_cols:
                        s_ws.write_number(ri + 1, ci, float(val) if pd.notna(val) else 0.0, f_dec[z])
                    elif cname == "Melintas Garis":
                        s_ws.write(ri + 1, ci, str(val), f_ok if str(val) == "Ya" else f_no)
                    elif cname in ctr_cols:
                        s_ws.write(ri + 1, ci, str(val), f_ctr[z])
                    else:
                        s_ws.write(ri + 1, ci, str(val), f_txt_ind[z])
            if len(df) > 0:
                s_ws.autofilter(0, 0, len(df), len(cols) - 1)
            for ci, cname in enumerate(cols):
                col_len = max([len(str(cname))] + [len(str(df.iloc[r, ci])) for r in range(min(250, len(df)))])
                s_ws.set_column(ci, ci, min(46, max(15, col_len + 6)))
            return s_ws

        # SHEET 2: per_menit + Volume Chart
        ws_pm = _write_clean_table(
            "per_menit",
            df_per_min,
            pct_cols=set(),
            int_cols={*VEHICLE_CLASSES, "Total Per Menit", *[c for c in df_per_min.columns if c != "Menit Ke"]},
            dec_cols=set(),
            ctr_cols={"Menit Ke"},
        )
        if not df_per_min.empty:
            ch_pm = wb.add_chart({"type": "column"})
            _clean_chart_chrome(ch_pm, "Volume Kendaraan per Menit")
            sp_pm = [c for c in df_per_min.columns if c not in ("Menit Ke", "Total Per Menit")]
            for sci, sp in enumerate(sp_pm):
                col_idx = df_per_min.columns.get_loc(sp)
                ch_pm.add_series({
                    "name": ["per_menit", 0, col_idx],
                    "categories": ["per_menit", 1, 0, len(df_per_min), 0],
                    "values": ["per_menit", 1, col_idx, len(df_per_min), col_idx],
                    "fill": {"color": series_cols_hex[sci % len(series_cols_hex)]},
                })
            ch_pm.set_x_axis({"line": {"color": "#CBD5E1"}, "num_font": {"name": FONT, "size": 9, "color": C_SUB}})
            ch_pm.set_y_axis({"name": "Jumlah melintas", "line": {"none": True}, "major_gridlines": {"visible": True, "line": {"color": C_RULE}}, "num_font": {"name": FONT, "size": 9, "color": C_MUTED}})
            ch_pm.set_legend({"position": "top", "font": {"name": FONT, "size": 9, "color": C_SUB}})
            ch_pm.set_size({"width": 490, "height": 280})
            ws_pm.insert_chart("H2", ch_pm)

        # SHEET 3: Detail kendaraan (Riwayat Melintas + side Summary Box)
        ws_det = _write_clean_table(
            "Detail kendaraan",
            df_events,
            pct_cols={"Confidence"},
            int_cols={"Menit Ke", "Track ID"},
            dec_cols={"Kecepatan (px/s)"},
            ctr_cols={"Waktu Video", "Arah Lintasan"},
        )
        ws_det.set_column("I:I", 3)
        ws_det.set_column("J:J", 24)
        ws_det.set_column("K:K", 14)
        ws_det.merge_range("J1:K1", "Ringkasan riwayat melintas", f_sec)
        det_cards = [("Total melintas garis", n_cross)] + [
            (f"Total {pr['label']}", pr["melintas"]) for pr in prop_rows
        ] + [(f"Arah: {k}", v) for k, v in sorted(dir_counts.items(), key=lambda x: -x[1])]
        for idx, (lbl, val) in enumerate(det_cards):
            z = idx % 2
            ws_det.write(1 + idx, 9, lbl, f_lbl[z])
            ws_det.write_number(1 + idx, 10, int(val), f_int[z])

        # SHEET 4: Analisis_Pergerakan (Pergerakan Individu + side Summary + Movement Bar Chart)
        ws_trk = _write_clean_table(
            "Analisis_Pergerakan",
            df_tracks,
            pct_cols={"Avg Confidence"},
            int_cols={"Track ID"},
            dec_cols={"Durasi Terlihat (s)", "Jarak Tempuh (px)", "Kecepatan Rata-rata (px/s)"},
            ctr_cols={"Status Gerak", "Melintas Garis"},
        )
        ws_trk.set_column("I:I", 3)
        ws_trk.set_column("J:J", 26)
        ws_trk.set_column("K:K", 14)
        ws_trk.merge_range("J1:K1", "Ringkasan pergerakan individu", f_sec)
        cross_y = sum(1 for t in track_summaries if t.get("Melintas Garis") == "Ya")
        cross_n = max(0, n_tracks - cross_y)
        trk_cards = [
            ("Total ID unik terlacak", n_tracks, f_int),
            ("Berhasil melintas (Ya)", cross_y, f_int),
            ("Belum melintas (Tidak)", cross_n, f_int),
            ("Rata-rata kecepatan (px/s)", insights["avg_speed"], f_dec),
            ("Rata-rata durasi (s)", insights["avg_dur"], f_dec),
            ("Melaju cepat", motion_counts["Melaju Cepat"], f_int),
            ("Melaju normal", motion_counts["Melaju Normal"], f_int),
            ("Berhenti / macet", motion_counts["Berhenti / Macet"], f_int),
        ]
        for idx, (lbl, val, fmt_arr) in enumerate(trk_cards):
            z = idx % 2
            ws_trk.write(1 + idx, 9, lbl, f_lbl[z])
            ws_trk.write_number(1 + idx, 10, float(val) if fmt_arr is f_dec else int(val), fmt_arr[z])
        if sum(motion_counts.values()) > 0:
            ch_mov = wb.add_chart({"type": "column"})
            _clean_chart_chrome(ch_mov, "Distribusi Status Gerak")
            ch_mov.add_series({
                "name": "Kendaraan",
                "categories": ["Analisis_Pergerakan", 6, 9, 8, 9],
                "values": ["Analisis_Pergerakan", 6, 10, 8, 10],
                "fill": {"color": C_ACCENT},
                "data_labels": {"value": True, "font": {"name": FONT, "size": 9, "color": C_INK}},
            })
            ch_mov.set_legend({"none": True})
            ch_mov.set_x_axis({"line": {"color": "#CBD5E1"}, "num_font": {"name": FONT, "size": 9, "color": C_INK}})
            ch_mov.set_y_axis({"min": 0, "line": {"none": True}, "major_gridlines": {"visible": True, "line": {"color": C_RULE}}, "num_font": {"name": FONT, "size": 8.5, "color": C_MUTED}})
            ch_mov.set_size({"width": 415, "height": 230})
            ws_trk.insert_chart("J11", ch_mov, {"x_offset": 0, "y_offset": 4})

        # SHEET 5: Perbandingan_Model
        _write_clean_table(
            "Perbandingan_Model",
            df_comp,
            pct_cols={"Avg Confidence"},
            int_cols={"Total Melintas", "ID Unik"},
            dec_cols={"FPS Proses"},
            ctr_cols={"Mode", "Tahap", "Rentang (s)"},
        )

    return excel_path


def run_detection_job(
    cfg: JobConfig,
    stop_event: threading.Event,
    on_progress: Callable[[dict], None],
    previous_runs: Optional[List[dict]] = None,
) -> dict:
    """Execute YOLO + ByteTrack + Line Crossing + Motion Analysis on the selected video segment."""
    import queue
    import torch
    import torchvision
    from ultralytics import YOLO

    cv2.setNumThreads(min(4, os.cpu_count() or 2))
    stage = cfg.analysis_stage if cfg.analysis_stage in {"tahap1", "tahap2", "tahap3", "tahap4", "tahap5", "tahap6", "tahap7", "tahap8"} else "tahap8"
    needs_yolo = (stage in {"tahap5", "tahap6", "tahap7", "tahap8"})
    needs_motion = (stage in {"tahap2", "tahap3", "tahap4", "tahap5", "tahap6", "tahap7"})

    os.makedirs(cfg.output_dir, exist_ok=True)
    device = "0" if (needs_yolo and torch.cuda.is_available()) else "cpu"
    if device == "0":
        torch.backends.cudnn.benchmark = True
        torch.set_num_threads(2)
    else:
        torch.set_num_threads(min(8, os.cpu_count() or 4))
    device_label = f"CUDA ({torch.cuda.get_device_name(0)})" if device == "0" else "CPU"

    cap = cv2.VideoCapture(cfg.video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Gagal membuka video: {cfg.video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
    total_dur = total_frames / fps if fps > 0 else 0.0

    start_sec = max(0.0, min(cfg.start_sec, max(0.0, total_dur - 1.0)))
    end_sec = min(total_dur, cfg.end_sec) if cfg.end_sec > start_sec else total_dur
    start_frame = int(start_sec * fps)
    end_frame = min(total_frames - 1, int(end_sec * fps))
    stride = max(1, int(cfg.frame_stride))
    eff_fps = fps / stride

    # Pixel coordinates of virtual line (0.5px hysteresis lets tracks reaching d=+1.1 count without noise)
    ax, ay = cfg.line.x1 * width, cfg.line.y1 * height
    bx, by = cfg.line.x2 * width, cfg.line.y2 * height
    counter = LineCounter(ax, ay, bx, by, deadzone_px=0.5, cooldown_sec=2.0)

    # Detect active road ROI (strips black pillarbox bars and top timestamp strip)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    ok_init, init_fr = cap.read()
    if ok_init and init_fr is not None:
        rx1, ry1, rx2, ry2 = detect_content_roi(init_fr)
    else:
        rx1, ry1, rx2, ry2 = 0, 0, width, height
    roi_w, roi_h = max(1, rx2 - rx1), max(1, ry2 - ry1)

    motion_analyzer = None
    motion_tracker = None
    motor_bs = None
    motor_tracker = None
    ko_motor = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    kc_motor = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 4))

    if needs_motion:
        ma_method = cfg.motion_method if cfg.motion_method != "off" else "mog2"
        motion_analyzer = MotionAnalyzer(
            method=ma_method,
            width=width,
            height=height,
            motion_thresh=cfg.motion_thresh,
            min_area=cfg.min_motion_area,
            bin_thresh=cfg.bin_thresh,
            edge_method="canny" if stage == "tahap4" else cfg.edge_method,
            edge_thresh=cfg.edge_thresh,
            roi=(rx1, ry1, rx2, ry2),
            use_clahe=cfg.use_clahe,
        )
        motion_analyzer.warmup(cap, start_frame, max_frames=10 if ma_method == "diff" else 20)

    use_traffic_knn = bool(cfg.use_knn and cfg.model_mode == "pretrained")
    is_visdrone = False
    coco_aux = None
    coco_aux_filter: Optional[List[int]] = None
    vehicle_tracker: Optional[UnifiedVehicleTracker] = None
    motor_cls_ids_active: set = set()
    if needs_yolo:
        model = _get_yolo_model(cfg.model_path, YOLO)
        model_names_lower = {int(k): str(v).lower() for k, v in (model.names or {}).items()}
        is_visdrone = ("van" in model_names_lower.values() and "motor" in model_names_lower.values())
        if cfg.model_mode == "pretrained":
            if is_visdrone:
                filter_classes = sorted(k for k, v in model_names_lower.items() if v in VISDRONE_VEHICLE_NAMES)
                # Engage sharp Dual-Model Fusion with yolo11s.pt every frame (avoids left-lane car drops & SUV->minibus leaks)
                for cand_aux in (
                    os.path.join(os.path.dirname(os.path.abspath(cfg.model_path)), "yolo11s.pt"),
                    os.path.join(os.getcwd(), "yolo11s.pt"),
                    os.path.join(os.path.dirname(os.path.abspath(cfg.model_path)), "yolo11n.pt"),
                    os.path.join(os.getcwd(), "yolo11n.pt"),
                ):
                    if os.path.isfile(cand_aux):
                        coco_aux = _get_yolo_model(cand_aux, YOLO)
                        coco_aux_filter = sorted(COCO_VEHICLE_IDS)
                        break
            else:
                filter_classes = sorted(COCO_VEHICLE_IDS)
        else:
            filter_classes = None

        motor_cls_id = 9 if is_visdrone else 3
        m_cls_set = {k for k, v in model_names_lower.items() if v in VISDRONE_MOTOR_NAMES} if is_visdrone else ({1, 3} if cfg.model_mode == "pretrained" else set())
        motor_cls_ids_active = m_cls_set
        if stage in {"tahap6", "tahap8"}:
            vehicle_tracker = UnifiedVehicleTracker(
                max_disappeared=15,
                max_distance=max(65.0, width * 0.055),
                motor_cls_ids=m_cls_set,
                bounds=(float(rx1), float(ry1), float(rx2), float(ry2)),
                coast_frames=6,
            )
        elif stage == "tahap7":
            motion_tracker = CentroidTracker(
                max_disappeared=10,
                max_distance=max(58.0, width * 0.055),
                motor_cls_ids=m_cls_set,
                bounds=(float(rx1), float(ry1), float(rx2), float(ry2)),
            )

        if use_traffic_knn:
            # Shadow-suppressing MOG2 motorcycle rescue paired with Sobel texture gating
            motor_bs = cv2.createBackgroundSubtractorMOG2(history=250, varThreshold=13, detectShadows=True)
            w_start = max(0, start_frame - 24)
            cap.set(cv2.CAP_PROP_POS_FRAMES, w_start)
            mw_warm = min(roi_w, 384 if cfg.imgsz <= 640 else 416)
            mh_warm = max(64, int(round(roi_h * (mw_warm / roi_w))) & ~1)
            for wi in range(start_frame - w_start):
                if not cap.grab():
                    break
                if wi % 2 == 0:
                    ok_w, w_fr = cap.retrieve()
                    if ok_w and w_fr is not None:
                        w_small = cv2.resize(w_fr[ry1:ry2, rx1:rx2], (mw_warm, mh_warm), interpolation=cv2.INTER_AREA)
                        motor_bs.apply(cv2.GaussianBlur(cv2.cvtColor(w_small, cv2.COLOR_BGR2GRAY), (5, 5), 0))
    else:
        model = None
        filter_classes = None
        motor_cls_id = 9

    use_wide_scan = bool(cfg.wide_scan and roi_w >= 640)
    infer_w = max(64, int(round(min(roi_w, cfg.imgsz) / 32.0)) * 32)
    infer_h = max(64, int(round(roi_h * (infer_w / roi_w) / 32.0)) * 32)
    need_resize_infer = (not use_wide_scan) and (infer_w != roi_w or infer_h != roi_h)
    sx_infer = roi_w / infer_w
    sy_infer = roi_h / infer_h
    aux_w = min(roi_w, 320)
    aux_w = max(64, int(round(aux_w / 32.0)) * 32)
    aux_h = max(64, int(round(roi_h * (aux_w / roi_w) / 32.0)) * 32)
    need_resize_aux = (aux_w != roi_w or aux_h != roi_h)
    sx_aux = roi_w / aux_w
    sy_aux = roi_h / aux_h
    if aux_w < 460:
        ko_motor = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    use_half = (device == "0" and torch.cuda.get_device_capability(0)[0] >= 7)

    is_pillarboxed_cctv = (rx1 >= 40)

    def _extract_coco_raw(rc_res) -> Optional[np.ndarray]:
        if rc_res is None or rc_res.boxes is None or len(rc_res.boxes) == 0:
            return None
        xyxy = rc_res.boxes.xyxy.cpu().numpy()
        if need_resize_aux:
            xyxy[:, [0, 2]] *= sx_aux
            xyxy[:, [1, 3]] *= sy_aux
        confs = rc_res.boxes.conf.cpu().numpy()[:, None]
        clss = rc_res.boxes.cls.cpu().numpy()[:, None]
        return np.hstack([xyxy, confs, clss]).astype(np.float32)

    coco_names_map = {int(k): str(v).lower() for k, v in (coco_aux.names or {}).items()} if coco_aux is not None else {}

    def _merge_coco_arr(base_rows: np.ndarray, names_vis: dict, coco_raw: Optional[np.ndarray]) -> np.ndarray:
        if coco_raw is None or len(coco_raw) == 0:
            return base_rows
        c_boxes = []
        for x1, y1, x2, y2, sc, cl in coco_raw.tolist():
            nm = coco_names_map.get(int(cl), "")
            cxn = ((x1 + x2) * 0.5) / roi_w
            cyn = ((y1 + y2) * 0.5) / roi_h
            if not is_in_road_corridor(cxn, cyn, (y2 - y1) / roi_h, is_pillarboxed=is_pillarboxed_cctv):
                continue
            uid = 9 if nm in ("motorcycle", "bicycle") else (8 if nm == "bus" else (5 if nm == "truck" else 3))
            c_boxes.append((float(x1 + rx1), float(y1 + ry1), float(x2 + rx1), float(y2 + ry1), float(sc), uid, nm))
        if not c_boxes:
            return base_rows

        merged = base_rows.tolist() if len(base_rows) > 0 else []
        v_non_motor = [r for r in merged if str(names_vis.get(int(r[5]), "")).lower() not in VISDRONE_MOTOR_NAMES]
        v_motor = [r for r in merged if str(names_vis.get(int(r[5]), "")).lower() in VISDRONE_MOTOR_NAMES]
        # Override VisDrone van/truck labels on foreground MPVs/SUVs when YOLO11s confirms 'car' or 'bus'
        for r in merged:
            vnm = str(names_vis.get(int(r[5]), "")).lower()
            if vnm in VISDRONE_MOTOR_NAMES:
                continue
            for cx1, cy1, cx2, cy2, csc, cuid, cnm in c_boxes:
                if cuid == 9:
                    continue
                ix1, iy1 = max(r[0], cx1), max(r[1], cy1)
                ix2, iy2 = min(r[2], cx2), min(r[3], cy2)
                if ix2 > ix1 and iy2 > iy1:
                    inter = (ix2 - ix1) * (iy2 - iy1)
                    uni = (r[2] - r[0]) * (r[3] - r[1]) + (cx2 - cx1) * (cy2 - cy1) - inter
                    if inter / max(1.0, uni) > 0.38 and csc >= 0.22:
                        ry_mid = ((r[1] + r[3]) * 0.5 - ry1) / roi_h
                        persp_r = max(0.22, ry_mid + 0.05)
                        nw_r = ((r[2] - r[0]) / roi_w) / persp_r
                        nh_r = ((r[3] - r[1]) / roi_h) / persp_r
                        if cnm == "car" and vnm in ("van", "truck") and ((csc >= 0.74 and (nw_r * nh_r) < 0.056) or (nh_r < 0.31 and (nw_r * nh_r) < 0.050 and csc >= 0.36)):
                            r[5] = 3.0
                        elif cnm == "bus" and csc >= 0.32:
                            r[5] = 8.0
                        break

        # Add foreground/left-lane/stacked cars & buses cleanly without stamping duplicate or motor boxes over cars
        for cx1, cy1, cx2, cy2, csc, cuid, _cnm in c_boxes:
            ca = max(1.0, (cx2 - cx1) * (cy2 - cy1))
            if cuid == 9:
                dup_m = any(
                    _is_twin_vehicle_box(
                        (float(vr[0]), float(vr[1]), float(vr[2]), float(vr[3])),
                        (cx1, cy1, cx2, cy2),
                        float(vr[4]),
                        csc,
                        True,
                        roi_w,
                        roi_h,
                    )
                    for vr in v_motor
                ) or any(
                    (iv := max(0.0, min(cx2, vr[2]) - max(cx1, vr[0])) * max(0.0, min(cy2, vr[3]) - max(cy1, vr[1])))
                    / ca > 0.44
                    for vr in v_non_motor
                )
                if not dup_m:
                    merged.append([cx1, cy1, cx2, cy2, csc, 9.0])
                continue
            if cuid == 8 and csc < 0.25:
                continue
            cyn_a = ((cy1 + cy2) * 0.5 - ry1) / roi_h
            persp_a = max(0.22, cyn_a + 0.05)
            nw_a = ((cx2 - cx1) / roi_w) / persp_a
            asp_a = (cy2 - cy1) / max(1.0, cx2 - cx1)
            # Never turn a VisDrone-verified motorcycle into a COCO 'car' when YOLO11s fires low-conf 'car' on a scooter
            if cuid == 3 and csc < 0.50 and any(
                (iv := max(0.0, min(cx2, vr[2]) - max(cx1, vr[0])) * max(0.0, min(cy2, vr[3]) - max(cy1, vr[1])))
                / max(1.0, min(ca, (vr[2] - vr[0]) * (vr[3] - vr[1]))) > 0.45
                for vr in v_motor
            ):
                continue
            if cuid == 3 and csc < 0.38 and nw_a < 0.075 and asp_a >= 1.15:
                if not any(
                    (iv := max(0.0, min(cx2, vr[2]) - max(cx1, vr[0])) * max(0.0, min(cy2, vr[3]) - max(cy1, vr[1])))
                    / max(1.0, min(ca, (vr[2] - vr[0]) * (vr[3] - vr[1]))) > 0.45
                    for vr in v_motor
                ):
                    merged.append([cx1, cy1, cx2, cy2, csc, 9.0])
                continue
            if csc >= 0.25:
                # Replace weaker partial VisDrone roof/hood sub-boxes contained inside a cleaner YOLO11s car/bus
                merged = [
                    r for r in merged
                    if str(names_vis.get(int(r[5]), "")).lower() in VISDRONE_MOTOR_NAMES
                    or not (
                        ((va_r := max(1.0, (r[2] - r[0]) * (r[3] - r[1]))) < ca * (0.50 if cuid == 8 else 0.58))
                        and float(r[4]) < csc + 0.10
                        and (max(0.0, min(cx2, r[2]) - max(cx1, r[0])) * max(0.0, min(cy2, r[3]) - max(cy1, r[1])) / va_r) > 0.52
                    )
                ]
                v_non_motor = [r for r in merged if str(names_vis.get(int(r[5]), "")).lower() not in VISDRONE_MOTOR_NAMES]
            if not any(
                (iv := max(0.0, min(cx2, vr[2]) - max(cx1, vr[0])) * max(0.0, min(cy2, vr[3]) - max(cy1, vr[1])))
                / max(1.0, ca + (va := max(1.0, (vr[2] - vr[0]) * (vr[3] - vr[1]))) - iv) > 0.36
                or (iv / min(ca, va) > 0.50)
                for vr in v_non_motor
            ):
                merged.append([cx1, cy1, cx2, cy2, csc, float(cuid)])
        return np.array(merged, dtype=np.float32) if merged else base_rows

    def _run_yolo_batch(pre_imgs: List[np.ndarray], aux_imgs: List[np.ndarray], dev: str, fp16: bool) -> List[Tuple[np.ndarray, Optional[np.ndarray], dict]]:
        yolo_conf = max(0.048, cfg.conf - 0.042) if is_visdrone else cfg.conf
        fp16_kw: dict = {}
        if fp16:
            try:
                from ultralytics.cfg import DEFAULT_CFG
                fp16_kw = {"quantize": "fp16"} if hasattr(DEFAULT_CFG, "quantize") else {"half": True}
            except Exception:
                fp16_kw = {"half": True}
        coco_preds: Optional[List[Optional[object]]] = None
        if coco_aux is not None and aux_imgs:
            coco_preds = coco_aux.predict(
                aux_imgs,
                imgsz=(aux_h, aux_w),
                conf=max(0.08, cfg.conf - 0.01),
                iou=0.74,
                max_det=220,
                classes=coco_aux_filter,
                device=dev,
                verbose=False,
                **fp16_kw,
            )

        if use_wide_scan:
            cx1, cx2 = int(roi_w * 0.12), int(roi_w * 0.82)
            cy1_z, cy2_z = int(roi_h * 0.14), int(roi_h * 0.88)
            imgs_in = []
            for road_fr in pre_imgs:
                c0 = apply_clahe_bgr(road_fr) if cfg.use_clahe else road_fr
                c1_raw = road_fr[cy1_z:cy2_z, cx1:cx2]
                c1 = apply_clahe_bgr(c1_raw) if cfg.use_clahe else c1_raw
                imgs_in.extend([c0, c1])
            rs = model.predict(
                imgs_in,
                imgsz=cfg.imgsz,
                conf=yolo_conf,
                iou=0.60,
                max_det=300,
                agnostic_nms=(not is_visdrone),
                classes=filter_classes,
                device=dev,
                verbose=False,
                **fp16_kw,
            )
            out_batch: List[Tuple[np.ndarray, Optional[np.ndarray], dict]] = []
            for fi in range(len(pre_imgs)):
                r_full, r_zoom = rs[2 * fi], rs[2 * fi + 1]
                names_map = r_full.names
                b_list, s_list, c_list = [], [], []
                for r, ox, oy in ((r_full, 0, 0), (r_zoom, cx1, cy1_z)):
                    if r.boxes is not None and len(r.boxes) > 0:
                        for (bx1, by1, bx2, by2), bsc, bcl in zip(r.boxes.xyxy.cpu(), r.boxes.conf.cpu(), r.boxes.cls.cpu()):
                            b_list.append([float(bx1 + ox + rx1), float(by1 + oy + ry1), float(bx2 + ox + rx1), float(by2 + oy + ry1)])
                            s_list.append(float(bsc))
                            c_list.append(float(bcl))
                if not b_list:
                    det_arr = np.empty((0, 6), dtype=np.float32)
                else:
                    keep = _nms_xyxy(b_list, s_list, 0.65)
                    det_arr = np.array([[*b_list[i], s_list[i], c_list[i]] for i in keep], dtype=np.float32)
                coco_raw = _extract_coco_raw(coco_preds[fi]) if coco_preds is not None else None
                out_batch.append((det_arr, coco_raw, names_map))
            return out_batch

        rs = model.predict(
            pre_imgs,
            imgsz=(infer_h, infer_w),
            conf=yolo_conf,
            iou=0.75,
            max_det=300,
            agnostic_nms=(not is_visdrone),
            classes=filter_classes,
            device=dev,
            verbose=False,
            **fp16_kw,
        )
        out_batch = []
        for fi, r0 in enumerate(rs):
            if r0.boxes is None or len(r0.boxes) == 0:
                det_arr = np.empty((0, 6), dtype=np.float32)
            else:
                xyxy = r0.boxes.xyxy.cpu().numpy()
                if need_resize_infer:
                    xyxy[:, [0, 2]] *= sx_infer
                    xyxy[:, [1, 3]] *= sy_infer
                xyxy[:, [0, 2]] += rx1
                xyxy[:, [1, 3]] += ry1
                confs = r0.boxes.conf.cpu().numpy()[:, None]
                clss = r0.boxes.cls.cpu().numpy()[:, None]
                det_arr = np.hstack([xyxy, confs, clss]).astype(np.float32)
            coco_raw = _extract_coco_raw(coco_preds[fi]) if coco_preds is not None else None
            out_batch.append((det_arr, coco_raw, r0.names))
        return out_batch

    job_ts = int(time.time())
    out_video_path = os.path.join(cfg.output_dir, f"output_{job_ts}.mp4")
    out_excel_path = os.path.join(cfg.output_dir, f"laporan_kendaraan_{job_ts}.xlsx")
    writer = BrowserVideoWriter(out_video_path, width, height, eff_fps)

    trails: Dict[object, deque] = defaultdict(lambda: deque(maxlen=28))
    track_meta: Dict[object, dict] = {}
    recent_crossed_tids: deque = deque(maxlen=40)
    crossing_events: List[dict] = []
    species_crossed: Dict[str, int] = defaultdict(int)
    per_minute_species: Dict[int, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    total_frame_detections = 0
    fg_pct_sum = 0.0
    bin_pct_sum = 0.0
    contour_sum = 0
    total_steps = max(1, (end_frame - start_frame) // stride + 1)

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    t0 = time.time()
    last_prog_emit = 0.0
    processed_steps = 0
    last_preview_jpg: Optional[bytes] = None

    def _box_red_ratio(road_fr: np.ndarray, x1: float, y1: float, x2: float, y2: float) -> float:
        rh_f, rw_f = road_fr.shape[:2]
        cx1 = max(0, int(x1 - rx1))
        cy1 = max(0, int(y1 - ry1))
        cx2 = min(rw_f, int(x2 - rx1))
        cy2 = min(rh_f, int(y2 - ry1))
        if cx2 <= cx1 + 2 or cy2 <= cy1 + 2:
            return 0.0
        sub = road_fr[cy1:cy2:2, cx1:cx2:2]
        if sub.size == 0:
            return 0.0
        b = sub[:, :, 0].astype(np.int16)
        g = sub[:, :, 1].astype(np.int16)
        r = sub[:, :, 2].astype(np.int16)
        return float(((r > 110) & ((r - g) > 35) & ((r - b) > 35)).mean())

    def _emit_frame_output(frame: np.ndarray, video_sec: float, hud_extra: str, is_final_step: bool) -> None:
        nonlocal processed_steps, last_prog_emit, last_preview_jpg
        if stage == "tahap8":
            hud_prefix = f"TAHAP8 (T8) Yolo/Bytrack/KNN | Melintas: {len(crossing_events)}"
        elif stage == "tahap1":
            hud_prefix = "TAHAP1 (T1) | Video Asli"
        elif stage == "tahap2":
            hud_prefix = f"TAHAP2 (T2) | Hapus Background {cfg.motion_method.upper()}"
        elif stage == "tahap3":
            hud_prefix = "TAHAP3 (T3) | Grayscale"
        elif stage == "tahap4":
            hud_prefix = "TAHAP4 (T4) | Canny"
        elif stage == "tahap5":
            hud_prefix = "TAHAP5 (T5) | Moving Object"
        elif stage == "tahap6":
            hud_prefix = "TAHAP6 (T6) | Bounding Box"
        else:
            hud_prefix = "TAHAP7 (T7) | Centeroid"
        hud_txt = f"{hud_prefix} | {_fmt_time(video_sec)}{hud_extra}"
        cv2.rectangle(frame, (12, 12), (590, 44), (15, 23, 42), -1)
        cv2.putText(frame, hud_txt, (20, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (248, 250, 252), 2)

        writer.write(frame)
        processed_steps += 1

        now = time.time()
        if processed_steps == 1 or (now - last_prog_emit) >= 0.18 or is_final_step:
            last_prog_emit = now
            elapsed = max(1e-3, now - t0)
            proc_fps = processed_steps / elapsed
            pct = min(100.0, (processed_steps / total_steps) * 100.0)
            ok_jpg, buf = cv2.imencode(".jpg", cv2.resize(frame, (640, 360)), [cv2.IMWRITE_JPEG_QUALITY, 72])
            if ok_jpg:
                last_preview_jpg = buf.tobytes()
            on_progress({
                "processed_steps": processed_steps,
                "total_steps": total_steps,
                "progress_pct": round(pct, 1),
                "proc_fps": round(proc_fps, 1),
                "video_sec": round(video_sec, 1),
                "total_crossings": len(crossing_events),
                "species_counts": dict(species_crossed),
                "preview_jpg": last_preview_jpg,
                "device": device_label,
            })

    def _dedup_resolved_obs(obs_list: list, track_dup_drops: bool = False) -> list:
        """Suppress same-vehicle twin boxes and car-interior motor fragments using finalized classes."""
        if len(obs_list) <= 1:
            return obs_list
        ranked_obs = sorted(
            enumerate(obs_list),
            key=lambda item: (
                1 if (track_meta[item[1][0]]["species"] if item[1][0] in track_meta else item[1][1]) == "motor" else 0,
                1 if (len(item[1]) > 8 and item[1][8]) else 0,
                -(track_meta[item[1][0]]["hits"] if item[1][0] in track_meta else 0),
                -item[1][2],
                item[1][0],
            ),
        )
        kept_idx = []
        kept_meta = []
        for idx_o, o in ranked_obs:
            otid, olbl, oconf, ox1, oy1, ox2, oy2 = o[:7]
            osp = track_meta[otid]["species"] if otid in track_meta else olbl
            oa = max(1.0, (ox2 - ox1) * (oy2 - oy1))
            drop_o = False
            for ksp, kconf, khits, kx1, ky1, kx2, ky2, _ka in kept_meta:
                if (osp == "motor") == (ksp == "motor"):
                    if _is_twin_vehicle_box((kx1, ky1, kx2, ky2), (ox1, oy1, ox2, oy2), kconf, oconf, osp == "motor", roi_w, roi_h):
                        drop_o = True
                        break
                elif osp == "motor" and ksp != "motor" and (khits >= 3 or kconf >= 0.14):
                    iv = max(0.0, min(ox2, kx2) - max(ox1, kx1)) * max(0.0, min(oy2, ky2) - max(oy1, ky1))
                    if iv <= 0.0:
                        continue
                    cont_o = iv / oa
                    omx, omy = (ox1 + ox2) * 0.5, (oy1 + oy2) * 0.5
                    in_upper_car = cont_o > 0.32 and (kx1 - 2.0 <= omx <= kx2 + 2.0) and (ky1 - 4.0 <= omy <= ky1 + 0.75 * (ky2 - ky1)) and (oy2 <= ky2 + 6.0)
                    if cont_o > 0.56 or (in_upper_car and oconf <= max(0.36, kconf + 0.14)) or (cont_o > 0.42 and oconf <= max(0.30, kconf + 0.12)):
                        drop_o = True
                        break
            if not drop_o:
                kept_idx.append(idx_o)
                ohits = track_meta[otid]["hits"] if otid in track_meta else 0
                kept_meta.append((osp, oconf, ohits, ox1, oy1, ox2, oy2, oa))
            elif track_dup_drops and otid in track_meta:
                track_meta[otid]["dup_drops"] += 1
        return [obs_list[i] for i in sorted(kept_idx)]

    def _record_and_draw(frame: np.ndarray, accepted_obs: list, cur_idx: int) -> None:
        nonlocal total_frame_detections
        video_sec = cur_idx / fps
        rel_sec = max(0.0, video_sec - start_sec)
        minute_bucket = int(rel_sec // 60) + 1
        # Final resolved-class dedup across active observations eliminates same-vehicle twin boxes and car-interior motor fragments
        if stage in {"tahap6", "tahap7", "tahap8"} and len(accepted_obs) > 1:
            accepted_obs = _dedup_resolved_obs(accepted_obs, track_dup_drops=True)
        for obs in accepted_obs:
            tid, label, conf_val, x1, y1, x2, y2, color = obs[:8]
            is_coasted = bool(obs[8]) if len(obs) > 8 else False
            if not is_coasted:
                total_frame_detections += 1
            cx = float((x1 + x2) * 0.5)
            cy = float((y1 + y2) * 0.5)

            tm = track_meta.get(tid)
            inst_speed = 0.0
            if tm is None:
                d_init, t_init = _signed_distance_and_t(cx, cy, ax, ay, bx, by)
                yn_i = (cy - ry1) / roi_h
                persp_i = max(0.22, yn_i + 0.05)
                nw_i = ((x2 - x1) / roi_w) / persp_i
                nh_i = ((y2 - y1) / roi_h) / persp_i
                asp_i = (y2 - y1) / max(1.0, x2 - x1)
                init_sp = "mobil" if (label == "minibus" and (conf_val < 0.28 or y2 >= ry2 - 22.0 or asp_i < 1.52 or nw_i < 0.160 or nh_i < 0.400 or (nw_i * nh_i) < 0.066)) else label
                scores = defaultdict(float)
                scores[init_sp] += conf_val
                track_meta[tid] = {
                    "species": init_sp,
                    "score_by_species": scores,
                    "confs": [conf_val] if stage in {"tahap6", "tahap7", "tahap8"} else [],
                    "max_conf": conf_val,
                    "first_sec": video_sec,
                    "last_sec": video_sec,
                    "last_det_sec": video_sec if not is_coasted else -999.0,
                    "first_cx": cx,
                    "first_cy": cy,
                    "first_box": (x1, y1, x2, y2),
                    "first_d": d_init,
                    "first_t": t_init,
                    "last_d": d_init,
                    "last_t": t_init,
                    "prev_cx": cx,
                    "prev_cy": cy,
                    "prev_sec": video_sec,
                    "pts_hist": deque([(video_sec, cx, cy, x1, y1, x2, y2, conf_val)], maxlen=45),
                    "max_cy": cy,
                    "min_d": d_init,
                    "max_d": d_init,
                    "dist_px": 0.0,
                    "hits": 1,
                    "fg_up": defaultdict(int),
                    "crossed": False,
                    "cross_sec": -999.0,
                    "dup_suppressed": False,
                    "dup_drops": 0,
                    "shown": False,
                    "last_cross_dir": None,
                }
            else:
                dt = max(1e-3, video_sec - tm["prev_sec"])
                step_d = math.hypot(cx - tm["prev_cx"], cy - tm["prev_cy"])
                inst_speed = step_d / dt
                tm["dist_px"] += step_d
                tm["prev_cx"], tm["prev_cy"], tm["prev_sec"] = cx, cy, video_sec
                tm["pts_hist"].append((video_sec, cx, cy, x1, y1, x2, y2, conf_val))
                tm["max_cy"] = max(tm["max_cy"], cy)
                d_cur, t_cur = _signed_distance_and_t(cx, cy, ax, ay, bx, by)
                tm["last_d"] = d_cur
                tm["last_t"] = t_cur
                tm["min_d"] = min(tm["min_d"], d_cur)
                tm["max_d"] = max(tm["max_d"], d_cur)
                tm["last_sec"] = video_sec
                if not is_coasted:
                    tm["last_det_sec"] = video_sec
                    tm["hits"] += 1
                    tm["max_conf"] = max(tm["max_conf"], conf_val)
                    if stage in {"tahap6", "tahap7", "tahap8"} and conf_val > 0:
                        tm["confs"].append(conf_val)
                        is_clipped_edge = (
                            y2 >= ry2 - 22.0 or y1 <= ry1 + 14.0 or x1 <= rx1 + 10.0 or x2 >= rx2 - 10.0
                        )
                        if tm["hits"] < 4 or not is_clipped_edge or (label == "motor" and conf_val >= 0.28):
                            yn_v = (cy - ry1) / roi_h
                            persp_v = max(0.22, yn_v + 0.05)
                            nw_v = ((x2 - x1) / roi_w) / persp_v
                            nh_v = ((y2 - y1) / roi_h) / persp_v
                            area_v = nw_v * nh_v
                            asp_v = (y2 - y1) / max(1.0, x2 - x1)
                            is_real_minibus_box = (not is_clipped_edge) and asp_v >= 1.52 and nw_v >= 0.160 and nh_v >= 0.400 and area_v >= 0.066
                            eff_label = "mobil" if (label == "minibus" and (conf_val < 0.28 or not is_real_minibus_box)) else label
                            w_vote = max(0.05, conf_val) * (2.2 if (0.26 <= yn_v <= 0.85 and conf_val >= 0.25) else 1.0)
                            if y1 <= ry1 + 26.0 and eff_label == "motor":
                                w_vote *= 0.20
                            for k_sp in list(tm["score_by_species"]):
                                tm["score_by_species"][k_sp] *= 0.996
                            tm["score_by_species"][eff_label] += w_vote
                            best_sp, best_sc = max(tm["score_by_species"].items(), key=lambda kv: kv[1])
                            cur_sp = tm["species"]
                            cur_sc = tm["score_by_species"].get(cur_sp, 0.0)
                            fg_need = 4 if eff_label == "minibus" else 5
                            if 0.34 <= yn_v <= 0.82 and conf_val >= (0.26 if eff_label == "minibus" else 0.42) and (eff_label == "bus" or (eff_label == "minibus" and is_real_minibus_box)) and cur_sp == "mobil":
                                tm["fg_up"][eff_label] += 1
                                if tm["fg_up"][eff_label] >= fg_need:
                                    tm["species"] = eff_label
                                    tm["score_by_species"][eff_label] = max(tm["score_by_species"][eff_label], cur_sc * 1.25)
                                    cur_sp = eff_label
                            if best_sp != cur_sp:
                                persp_cur = persp_v
                                nw_cur = nw_v
                                area_cur = area_v
                                if cur_sp == "bus" and tm["score_by_species"].get("bus", 0.0) >= 3.2 and best_sp in ("mobil", "minibus"):
                                    pass
                                elif cur_sp == "minibus" and tm["score_by_species"].get("minibus", 0.0) >= 1.80 and best_sp == "mobil":
                                    pass
                                elif cur_sp == "motor" and best_sp == "mobil" and nw_cur < 0.078 and area_cur < 0.0115 and tm["hits"] >= 6 and cur_sc >= 0.45:
                                    pass
                                elif cur_sp == "mobil" and best_sp == "motor" and (nw_cur >= 0.078 or cur_sc >= best_sc * 0.65) and not (is_clipped_edge and conf_val >= 0.30 and best_sc >= cur_sc * 1.4):
                                    pass
                                elif cur_sp == "mobil" and best_sp == "minibus" and (not is_real_minibus_box or tm["fg_up"].get("minibus", 0) < 4):
                                    pass
                                elif tm["hits"] <= 4 or best_sc > cur_sc * 1.95 or (cur_sp == "mobil" and best_sp == "motor" and best_sc >= cur_sc * 1.4 and (nw_cur < 0.072 or is_clipped_edge)) or (cur_sp == "motor" and best_sp == "mobil" and nw_cur >= 0.088 and area_cur >= 0.012):
                                    tm["species"] = best_sp
                            elif cur_sp == "motor" and eff_label != "motor":
                                persp_cur = persp_v
                                nw_cur = nw_v
                                area_cur = area_v
                                if nw_cur >= 0.110 and area_cur >= 0.018 and conf_val >= 0.25:
                                    tm["species"] = eff_label

            sp_voted = track_meta[tid]["species"]
            trails[tid].append((int(cx), int(cy)))

            # Vehicle Counting across the virtual line is scoped strictly to T8 (Yolo/Bytrack/KNN)
            if stage == "tahap8":
                tm_c = track_meta[tid]
                if not tm_c["dup_suppressed"]:
                    allow_commit_state = (not is_coasted) or (tm_c["hits"] >= 8 and tm_c["max_conf"] >= 0.22 and conf_val >= 0.12)
                    has_enough_hits = (tm_c["hits"] >= 3 or (tm_c["hits"] >= 2 and conf_val >= 0.35))
                    has_min_quality = (
                        (tm_c["max_conf"] >= 0.17 or (tm_c["hits"] >= 14 and tm_c["max_conf"] >= 0.14))
                        and (sp_voted != "mobil" or tm_c["hits"] >= 9 or (x2 - x1) >= 48.0)
                    )
                    can_commit_cross = allow_commit_state and has_enough_hits and has_min_quality
                    if can_commit_cross and is_coasted:
                        # Do not commit a dying coasted box while a live replacement track already sits on it
                        ca_cur = max(1.0, (x2 - x1) * (y2 - y1))
                        for ot_id, ot in track_meta.items():
                            if ot_id == tid or abs(ot.get("last_det_sec", -999.0) - video_sec) > 0.01:
                                continue
                            if (sp_voted == "motor") != (ot["species"] == "motor") or not ot["pts_hist"]:
                                continue
                            lp = ot["pts_hist"][-1]
                            ox1, oy1, ox2, oy2 = lp[3:7]
                            iv_l = max(0.0, min(x2, ox2) - max(x1, ox1)) * max(0.0, min(y2, oy2) - max(y1, oy1))
                            oa_l = max(1.0, (ox2 - ox1) * (oy2 - oy1))
                            if (iv_l / max(1.0, ca_cur + oa_l - iv_l)) >= 0.22 or (iv_l / min(ca_cur, oa_l)) >= 0.42:
                                can_commit_cross = False
                                break
                    if can_commit_cross and (tm_c["hits"] <= 12 or tm_c["first_d"] >= -45.0):
                        # Prevent a short/newborn fragment from stealing the crossing ahead of a mature active parent track
                        ca_cur = max(1.0, (x2 - x1) * (y2 - y1))
                        for ot_id, ot in track_meta.items():
                            if ot_id == tid or ot["crossed"] or ot["dup_suppressed"]:
                                continue
                            if (video_sec - ot["last_sec"]) > 0.14 or ot["hits"] < max(10, tm_c["hits"] * 2 + 4):
                                continue
                            if not ot["pts_hist"]:
                                continue
                            lp = min(ot["pts_hist"], key=lambda pt: abs(pt[0] - video_sec))
                            if abs(lp[0] - video_sec) > 0.08:
                                continue
                            ox1, oy1, ox2, oy2 = lp[3:7]
                            iv_p = max(0.0, min(x2, ox2) - max(x1, ox1)) * max(0.0, min(y2, oy2) - max(y1, oy1))
                            oa_p = max(1.0, (ox2 - ox1) * (oy2 - oy1))
                            if (iv_p / min(ca_cur, oa_p)) >= 0.45 or (iv_p / max(1.0, ca_cur + oa_p - iv_p)) >= 0.28:
                                can_commit_cross = False
                                break
                    cross_dir = counter.update(tid, cx, cy, video_sec, can_commit=can_commit_cross)
                    net_dy = cy - tm_c["first_cy"]
                    valid_dir = (tm_c["last_cross_dir"] != cross_dir)
                    if cross_dir == "Bawah -> Atas" and net_dy > -12.0:
                        valid_dir = False
                    elif cross_dir == "Atas -> Bawah" and net_dy < -15.0:
                        valid_dir = False
                    if cross_dir is not None and not valid_dir:
                        # Jitter rejected by net_dy must not arm the cooldown lock against the true crossing 0.1s later
                        counter.last_cross_time.pop(tid, None)
                    elif cross_dir is None and can_commit_cross and not tm_c["crossed"] and not is_coasted and tm_c["hits"] >= 3:
                        # Rescue platoon/cable-occluded vehicles jumping or emerging right under the line (max +22px below)
                        d_now = tm_c["last_d"]
                        crossed_jumper = (tm_c["first_d"] <= -10.0 and d_now >= 0.0 and (d_now - tm_c["first_d"]) >= 22.0)
                        emerged_clean = (
                            -2.0 <= tm_c["first_d"] <= 22.0
                            and tm_c["hits"] >= 4
                            and tm_c["max_conf"] >= 0.16
                            and (d_now - tm_c["first_d"]) >= 20.0
                            and net_dy >= 16.0
                        )
                        if (crossed_jumper or emerged_clean) and -0.08 <= tm_c["first_t"] <= 1.32 and net_dy >= 16.0:
                            cross_dir = _direction_label(ax, ay, bx, by, -1, 1)
                            valid_dir = True
                    if cross_dir is not None and valid_dir:
                        # Unified geometric twin & handoff dedup across counter.update, jumper, and emerged commits
                        is_dup_cross = False
                        fsec, fcx, fcy = tm_c["first_sec"], tm_c["first_cx"], tm_c["first_cy"]
                        fbx1, fby1, fbx2, fby2 = tm_c["first_box"]
                        fa_b = max(1.0, (fbx2 - fbx1) * (fby2 - fby1))
                        ca_c = max(1.0, (x2 - x1) * (y2 - y1))
                        for ot_id in reversed(recent_crossed_tids):
                            if ot_id == tid:
                                continue
                            ot = track_meta.get(ot_id)
                            if ot is None or (video_sec - ot["cross_sec"]) > 2.2:
                                continue
                            same_m = (sp_voted == "motor") == (ot["species"] == "motor")
                            pts_o = ot["pts_hist"]
                            dt_since_ot = video_sec - ot["cross_sec"]
                            established_trail = (dt_since_ot > 0.55 and fsec < ot["cross_sec"] - 0.45)
                            # 1) Simultaneous overlap at current frame
                            pt_now = min(pts_o, key=lambda pt: abs(pt[0] - video_sec)) if pts_o else None
                            if pt_now is not None and abs(pt_now[0] - video_sec) <= 0.14:
                                ox1, oy1, ox2, oy2 = pt_now[3:7]
                                oa_n = max(1.0, (ox2 - ox1) * (oy2 - oy1))
                                iv_n = max(0.0, min(x2, ox2) - max(x1, ox1)) * max(0.0, min(y2, oy2) - max(y1, oy1))
                                iou_n = iv_n / max(1.0, ca_c + oa_n - iv_n)
                                cont_n = iv_n / min(ca_c, oa_n)
                                d_n = math.hypot(pt_now[1] - cx, pt_now[2] - cy)
                                if same_m:
                                    if established_trail:
                                        if iou_n >= 0.52 or (cont_n >= 0.90 and d_n <= 16.0):
                                            is_dup_cross = True
                                            break
                                    elif sp_voted == "motor":
                                        # Do not use tandem-stacking heuristic at crossing so platoon scooters behind one another stay distinct
                                        ox_n = max(0.0, min(x2, ox2) - max(x1, ox1)) / max(1.0, min(x2 - x1, ox2 - ox1))
                                        y_ov_n = min(y2, oy2) - max(y1, oy1)
                                        same_moment_split = (
                                            dt_since_ot <= 0.18
                                            and abs(pt_now[0] - video_sec) <= 0.10
                                            and ox_n >= 0.72
                                            and abs(pt_now[1] - cx) <= 10.0
                                            and y_ov_n >= -4.0
                                            and (y_ov_n >= 0.0 or min(y2 - y1, oy2 - oy1) <= 28.0)
                                            and (max(y2, oy2) - min(y1, oy1)) <= 72.0
                                        )
                                        near_line_split = (
                                            dt_since_ot <= 0.35
                                            and (tm_c["hits"] <= 5 or tm_c["first_d"] >= -25.0)
                                            and cont_n >= 0.38
                                            and d_n <= 30.0
                                        )
                                        if (
                                            iou_n >= 0.34
                                            or same_moment_split
                                            or near_line_split
                                            or (cont_n >= 0.50 and d_n <= 36.0)
                                            or (cont_n >= 0.84 and d_n <= 45.0)
                                            or (d_n <= 20.0 and cont_n >= 0.42)
                                        ):
                                            is_dup_cross = True
                                            break
                                    elif (
                                        _is_twin_vehicle_box((ox1, oy1, ox2, oy2), (x1, y1, x2, y2), pt_now[7], conf_val, False, roi_w, roi_h)
                                        or iou_n >= 0.34
                                        or (cont_n >= 0.84 and d_n <= 65.0)
                                        or (d_n <= 20.0 and cont_n >= 0.42)
                                    ):
                                        is_dup_cross = True
                                        break
                                elif sp_voted == "motor" and ot["species"] != "motor" and cont_n >= 0.65 and (
                                    (tm_c["max_conf"] < 0.28 and tm_c["hits"] < 14)
                                    or (cont_n >= 0.88 and (tm_c["hits"] < 20 or tm_c["max_conf"] < 0.42))
                                ):
                                    is_dup_cross = True
                                    break
                            # 1b) Post-crossover re-ID / dead-coasted-parent split inside the box ot just vacated (<= 0.48s ago)
                            if same_m and 0.0 <= dt_since_ot <= 0.48 and pts_o:
                                pt_oc = min(pts_o, key=lambda pt: abs(pt[0] - ot["cross_sec"]))
                                if abs(pt_oc[0] - ot["cross_sec"]) <= 0.08:
                                    ocx1, ocy1, ocx2, ocy2 = pt_oc[3:7]
                                    oa_oc = max(1.0, (ocx2 - ocx1) * (ocy2 - ocy1))
                                    iv_oc = max(0.0, min(x2, ocx2) - max(x1, ocx1)) * max(0.0, min(y2, ocy2) - max(y1, ocy1))
                                    cont_oc = iv_oc / min(ca_c, oa_oc)
                                    d_oc = math.hypot(pt_oc[1] - cx, pt_oc[2] - cy)
                                    if sp_voted != "motor":
                                        if d_oc <= 54.0 and cont_oc >= 0.58:
                                            is_dup_cross = True
                                            break
                                    elif dt_since_ot <= 0.35 and (tm_c["hits"] <= 6 or tm_c["first_d"] >= -35.0) and d_oc <= 28.0 and cont_oc >= 0.38:
                                        is_dup_cross = True
                                        break
                            # 2) Near-line birth handoff (born simultaneously/adjacent right on top of ot, still close by crossing time)
                            if same_m and tm_c["first_d"] >= -45.0 and dt_since_ot <= 0.65:
                                pt_b = min(pts_o, key=lambda pt: abs(pt[0] - fsec)) if pts_o else None
                                if pt_b is not None and abs(fsec - pt_b[0]) <= 0.14:
                                    bx1_o, by1_o, bx2_o, by2_o = pt_b[3:7]
                                    oa_b = max(1.0, (bx2_o - bx1_o) * (by2_o - by1_o))
                                    iv_b = max(0.0, min(fbx2, bx2_o) - max(fbx1, bx1_o)) * max(0.0, min(fby2, by2_o) - max(fby1, by1_o))
                                    iou_b = iv_b / max(1.0, fa_b + oa_b - iv_b)
                                    cont_b = iv_b / min(fa_b, oa_b)
                                    d_b = math.hypot(pt_b[1] - fcx, pt_b[2] - fcy)
                                    # Check whether they remained near each other rather than separating into distinct lanes (#274 vs #271)
                                    pt_end_o = pts_o[-1]
                                    d_now_sep = math.hypot(pt_end_o[1] - cx, pt_end_o[2] - cy) if abs(pt_end_o[0] - video_sec) <= 0.25 else 0.0
                                    if d_now_sep <= 36.0 and (d_b <= 22.0 or iou_b >= 0.32 or (cont_b >= 0.62 and d_b <= 38.0)):
                                        is_dup_cross = True
                                        break
                        if is_dup_cross:
                            tm_c["dup_suppressed"] = True
                            valid_dir = False
                    if cross_dir is not None and valid_dir:
                        tm_c["crossed"] = True
                        tm_c["cross_sec"] = video_sec
                        tm_c["last_cross_dir"] = cross_dir
                        recent_crossed_tids.append(tid)
                        if vehicle_tracker is not None and isinstance(tid, int):
                            vehicle_tracker.mark_crossed(tid)
                        species_crossed[sp_voted] += 1
                        per_minute_species[minute_bucket][sp_voted] += 1
                        motion_lbl = classify_motion(inst_speed, width)
                        crossing_events.append({
                            "Waktu Video": _fmt_time(video_sec),
                            "Menit Ke": minute_bucket,
                            "Track ID": tid,
                            "Jenis Kendaraan": sp_voted,
                            "Confidence": round(conf_val, 3) if conf_val > 0 else 0.0,
                            "Arah Lintasan": cross_dir,
                            "Kecepatan (px/s)": round(inst_speed, 1),
                            "Status Gerak": motion_lbl,
                        })

            cyn_d = (cy - ry1) / roi_h
            is_draw_clipped = (y2 >= ry2 - 12.0 or y1 <= ry1 + 12.0 or (y1 <= ry1 + 34.0 and cyn_d < 0.34))
            hide_new_top = (conf_val < 0.24 and cyn_d < 0.30 and track_meta[tid]["hits"] < 6)
            net_disp_cur = math.hypot(cx - track_meta[tid]["first_cx"], cy - track_meta[tid]["first_cy"])
            hide_weak_unmoved = (
                (track_meta[tid]["max_conf"] <= 0.13 and (track_meta[tid]["hits"] < 7 or net_disp_cur < 36.0 or y2 >= ry2 - 10.0 or (x2 - x1) > (y2 - y1) * 1.35))
                or (track_meta[tid]["max_conf"] < 0.165 and net_disp_cur < 22.0)
                or (track_meta[tid]["max_conf"] < 0.25 and conf_val < 0.18 and (y2 >= ry2 - 14.0 or x2 >= rx2 - 14.0 or x1 <= rx1 + 14.0))
            )
            cxn_d = (cx - rx1) / roi_w
            hide_static_mid = (
                not track_meta[tid]["crossed"]
                and (
                    (cyn_d > 0.44 and track_meta[tid]["hits"] >= 8 and net_disp_cur < 14.0 and track_meta[tid]["max_conf"] < 0.32)
                    or (cxn_d > 0.46 and cyn_d > 0.35 and track_meta[tid]["hits"] >= 5 and net_disp_cur < 20.0)
                    or (sp_voted == "mobil" and conf_val <= 0.13 and cyn_d > 0.45 and (track_meta[tid]["hits"] < 12 or (x2 - x1) < 52.0))
                )
            )
            if stage in {"tahap6", "tahap7", "tahap8"} and (
                (is_coasted and conf_val < 0.28)
                or hide_weak_unmoved
                or hide_new_top
                or hide_static_mid
                or (track_meta[tid]["hits"] < (5 if is_draw_clipped else 4) and (conf_val < 0.55 or is_draw_clipped))
            ):
                continue
            track_meta[tid]["shown"] = True

            draw_color = VEHICLE_COLORS_BGR.get(sp_voted, color)
            ix1, iy1, ix2, iy2 = int(x1), int(y1), int(x2), int(y2)
            icx, icy = int(cx), int(cy)
            box_thick = 1 if stage == "tahap7" else 2
            cv2.rectangle(frame, (ix1, iy1), (ix2, iy2), draw_color, box_thick)

            if stage == "tahap7":
                tag = f"#{tid} {sp_voted} ({icx},{icy})"
            elif conf_val > 0:
                tag = f"#{tid} {sp_voted} {conf_val:.2f}"
            else:
                tag = f"#{tid} {sp_voted}"
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 1)
            cv2.rectangle(frame, (ix1, max(0, iy1 - th - 8)), (ix1 + tw + 8, iy1), draw_color, -1)
            cv2.putText(frame, tag, (ix1 + 4, max(12, iy1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 2)

            if stage == "tahap7":
                if len(trails[tid]) > 1:
                    pts = np.array(trails[tid], dtype=np.int32).reshape((-1, 1, 2))
                    cv2.polylines(frame, [pts], False, draw_color, 2)
                cv2.circle(frame, (icx, icy), 6, draw_color, -1)
                cv2.circle(frame, (icx, icy), 8, (255, 255, 255), 2)
            elif stage == "tahap8" and cfg.draw_trails and len(trails[tid]) > 1:
                pts = np.array(trails[tid], dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(frame, [pts], False, draw_color, 2)

        if stage == "tahap8":
            cv2.line(frame, (int(ax), int(ay)), (int(bx), int(by)), (34, 197, 94), 3)
            cv2.circle(frame, (int(ax), int(ay)), 6, (34, 197, 94), -1)
            cv2.circle(frame, (int(bx), int(by)), 6, (34, 197, 94), -1)

    def _postprocess_stage5(
        cur_idx: int, frame: np.ndarray, road_fr: np.ndarray, aux_fr: np.ndarray, det_np: np.ndarray, coco_raw: Optional[np.ndarray], names: dict
    ) -> None:
        nonlocal total_frame_detections, fg_pct_sum, contour_sum
        m_info = None
        fg_hud = ""
        if motion_analyzer is not None:
            m_info = motion_analyzer.step(frame, compute_layers=False)
            fg_pct_sum += m_info["fg_percent"]
            contour_sum += m_info["contour_count"]
            fg_hud = f" | FG {m_info['fg_percent']:.1f}%"
        if coco_raw is not None:
            det_np = _merge_coco_arr(det_np, names, coco_raw)
        accepted_obs = []
        if len(det_np) > 0:
            # Exclude static Pos Polisi booth, sidewalk trees above right curb, and GAJAHMADA watermark letters
            clean_rows = []
            non_motor_boxes = []
            motor_cands = []
            for rx, ry, rx2_, ry2_, rsc, rcl in det_np.tolist():
                rnm = str(names.get(int(rcl), "")).lower()
                cxn = ((rx + rx2_) * 0.5 - rx1) / roi_w
                cyn = ((ry + ry2_) * 0.5 - ry1) / roi_h
                bhn = (ry2_ - ry) / roi_h
                if not is_in_road_corridor(cxn, cyn, bhn, is_pillarboxed=is_pillarboxed_cctv):
                    continue
                # Drop corner artifacts hugging left Pos Polisi/promo-board edge and GAJAHMADA bottom-right watermark
                if is_pillarboxed_cctv and ((rx <= rx1 + 26.0 and cyn > 0.45) or (cxn > 0.64 and cyn > 0.89 and bhn < 0.125)):
                    continue
                persp_f = max(0.22, cyn + 0.05)
                nw_f = ((rx2_ - rx) / roi_w) / persp_f
                area_f = nw_f * (bhn / persp_f)
                if is_visdrone and rnm in VISDRONE_MOTOR_NAMES:
                    if rnm in ("pedestrian", "people") and is_pillarboxed_cctv and ((cxn > 0.64 and cyn > 0.84) or (cxn > 0.78 and cyn < 0.70)):
                        continue
                    is_ped = rnm in ("pedestrian", "people")
                    # Keep real riders & scooters while hiding weak noise in _record_and_draw until motion-proven
                    if is_ped and float(rsc) < 0.065:
                        continue
                    if float(rsc) < 0.050:
                        continue
                    if float(rsc) < 0.14 and (ry2_ - ry) < (rx2_ - rx) * 0.78:
                        continue
                    if nw_f > 0.135 or area_f > 0.032:
                        if rnm in ("tricycle", "awning-tricycle") and area_f > 0.040 and float(rsc) >= 0.35:
                            row = [float(rx), float(ry), float(rx2_), float(ry2_), float(rsc), 3.0]
                            clean_rows.append(row)
                            non_motor_boxes.append(row)
                        continue
                    prio = float(rsc) + (0.25 if rnm in ("motor", "bicycle", "tricycle") else 0.0)
                    motor_cands.append(([float(rx), float(ry), float(rx2_), float(ry2_)], prio, float(rsc), is_ped))
                else:
                    # Drop <0.105 non-motor asphalt/shadow noise and parked right-shoulder scooter clumps
                    if float(rsc) < 0.105:
                        continue
                    if is_pillarboxed_cctv and cxn > 0.86 and cyn > 0.62:
                        continue
                    if is_visdrone and rnm in ("bus", "truck") and float(rsc) < 0.16:
                        continue
                    row = [float(rx), float(ry), float(rx2_), float(ry2_), float(rsc), float(rcl)]
                    clean_rows.append(row)
                    non_motor_boxes.append(row)

            if non_motor_boxes:
                # Merge duplicate/inner cabin boxes without merging bumper-to-bumper queue cars
                keep_nm = _dedup_boxes_with_containment(
                    [r[:4] for r in non_motor_boxes],
                    [r[4] for r in non_motor_boxes],
                    0.36,
                    0.50,
                    same_motor=False,
                    roi_w=roi_w,
                    roi_h=roi_h,
                )
                dedup_nm = [non_motor_boxes[ki] for ki in keep_nm]
                # Drop low-confidence wide multi-car merge artifacts wrapping >= 2 higher-conf inner vehicle centers
                final_nm = []
                for idx_a, ba in enumerate(dedup_nm):
                    bw_a = ba[2] - ba[0]
                    if ba[4] < 0.25 and bw_a > 0.16 * roi_w:
                        inner = sum(
                            1 for idx_b, bb in enumerate(dedup_nm)
                            if idx_b != idx_a and bb[4] > ba[4] + 0.05
                            and ba[0] <= (bb[0] + bb[2]) * 0.5 <= ba[2]
                            and ba[1] <= (bb[1] + bb[3]) * 0.5 <= ba[3]
                        )
                        if inner >= 2:
                            continue
                    final_nm.append(ba)
                non_motor_boxes = final_nm
                clean_rows = list(non_motor_boxes)

            if is_visdrone and motor_cands:
                # Strict dedup + vertical-stack suppression eliminates VisDrone rider/wheel 2-3 box stacking on 1 bike
                keep_m = _dedup_boxes_with_containment(
                    [x[0] for x in motor_cands],
                    [x[1] for x in motor_cands],
                    0.30,
                    0.38,
                    same_motor=True,
                    roi_w=roi_w,
                    roi_h=roi_h,
                )
                kept_motors = [motor_cands[ki] for ki in keep_m if not motor_cands[ki][3]]
                for mbx, _, sc_m, is_ped in (motor_cands[ki] for ki in keep_m):
                    ma = max(1.0, (mbx[2] - mbx[0]) * (mbx[3] - mbx[1]))
                    mbx_cx, mbx_cy = (mbx[0] + mbx[2]) * 0.5, (mbx[1] + mbx[3]) * 0.5
                    # Reject VisDrone motor/rider fragments inside car/bus windshields or roofs without deleting leading platoon scooters
                    in_car = False
                    for cb in non_motor_boxes:
                        if cb[4] < 0.14:
                            continue
                        inter_mc = max(0.0, min(mbx[2], cb[2]) - max(mbx[0], cb[0])) * max(0.0, min(mbx[3], cb[3]) - max(mbx[1], cb[1]))
                        cont_mc = inter_mc / ma
                        in_cb_top = cont_mc > 0.32 and (cb[0] - 2.0 <= mbx_cx <= cb[2] + 2.0) and (cb[1] - 4.0 <= mbx_cy <= cb[1] + 0.75 * (cb[3] - cb[1])) and (mbx[3] <= cb[3] + 6.0)
                        if cont_mc > 0.55 or (in_cb_top and sc_m <= max(0.36, cb[4] + 0.14)) or (cont_mc > 0.44 and (mbx[3] <= cb[3] + 8.0 or sc_m <= cb[4] + 0.14)):
                            in_car = True
                            break
                    if in_car:
                        continue
                    if is_ped:
                        dup_rider = any(
                            (
                                abs(mbx_cx - (km[0][0] + km[0][2]) * 0.5) < max(16.0, (km[0][2] - km[0][0]) * 0.72)
                                and -(km[0][3] - km[0][1]) * 0.95 <= (mbx_cy - (km[0][1] + km[0][3]) * 0.5) <= (km[0][3] - km[0][1]) * 0.40
                            )
                            or (max(0.0, min(mbx[2], km[0][2]) - max(mbx[0], km[0][0])) * max(0.0, min(mbx[3], km[0][3]) - max(mbx[1], km[0][1])) / ma > 0.32)
                            for km in kept_motors
                        )
                        if dup_rider:
                            continue
                    clean_rows.append([mbx[0], mbx[1], mbx[2], mbx[3], sc_m, float(motor_cls_id)])
            det_np = np.array(clean_rows, dtype=np.float32) if clean_rows else np.empty((0, 6), dtype=np.float32)

        def _crop_road(bx1: float, by1: float, bx2: float, by2: float) -> np.ndarray:
            rh_f, rw_f = road_fr.shape[:2]
            cx1_c = max(0, min(rw_f - 1, int(bx1 - rx1)))
            cy1_c = max(0, min(rh_f - 1, int(by1 - ry1)))
            cx2_c = max(cx1_c + 1, min(rw_f, int(bx2 - rx1)))
            cy2_c = max(cy1_c + 1, min(rh_f, int(by2 - ry1)))
            return road_fr[cy1_c:cy2_c, cx1_c:cx2_c]

        def _map_vehicle_label(bx1: float, by1: float, bx2: float, by2: float, raw_nm: str) -> str:
            rl = raw_nm.lower()
            cyn_b = ((by1 + by2) * 0.5 - ry1) / roi_h
            persp_b = max(0.22, cyn_b + 0.05)
            nw_b = ((bx2 - bx1) / roi_w) / persp_b
            nh_b = ((by2 - by1) / roi_h) / persp_b
            area_b = nw_b * nh_b
            asp_b = (by2 - by1) / max(1.0, bx2 - bx1)
            if is_visdrone and rl in VISDRONE_MOTOR_NAMES:
                if rl in ("motor", "motorcycle", "bicycle") and cyn_b > 0.72 and nw_b < 0.125 and area_b < 0.0185:
                    return "motor"
                m_nw_cap = 0.078 if (rl in ("pedestrian", "people", "tricycle", "awning-tricycle") or (0.22 <= cyn_b <= 0.72 and asp_b < 1.02)) else 0.088
                m_ar_cap = 0.0115 if (rl in ("pedestrian", "people", "tricycle", "awning-tricycle") or (0.22 <= cyn_b <= 0.72 and asp_b < 1.02)) else 0.0135
                if nw_b < m_nw_cap and area_b < m_ar_cap and (asp_b >= 1.02 or cyn_b > 0.72):
                    return "motor"
                rl = "motor" if (nw_b < m_nw_cap and area_b < m_ar_cap and not (0.22 <= cyn_b <= 0.75 and asp_b < 0.98 and nw_b >= 0.082)) else "car"
            if use_traffic_knn:
                crop_b = _crop_road(bx1, by1, bx2, by2)
                red_r = _box_red_ratio(road_fr, bx1, by1, bx2, by2)
                lbl_k = TrafficKNNClassifier.classify(
                    bx1 - rx1, by1 - ry1, bx2 - rx1, by2 - ry1, roi_w, roi_h, rl, red_ratio=red_r, crop_bgr=crop_b
                )
                if lbl_k == "minibus" and (by2 >= ry2 - 22.0 or by1 <= ry1 + 14.0):
                    return "mobil"
                if is_visdrone and rl in ("car", "van", "truck", "bus") and lbl_k == "motor" and (cyn_b < 0.34 or nw_b >= 0.068 or area_b >= 0.0085):
                    return "mobil"
                return lbl_k
            if is_visdrone:
                if rl in ("van", "truck"):
                    return "minibus"
                if rl == "bus":
                    return "bus"
                return "mobil"
            return rl

        det_list: List[Tuple[float, float, float, float, float, int]] = [
            (float(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[4]), int(r[5]))
            for r in det_np.tolist()
        ] if len(det_np) > 0 else []

        if motor_bs is not None:
            mh, mw = aux_fr.shape[:2]
            aux_blur = cv2.GaussianBlur(cv2.cvtColor(aux_fr, cv2.COLOR_BGR2GRAY), (3, 3), 0)
            fg_raw = motor_bs.apply(aux_blur)
            gx_m = cv2.Sobel(aux_blur, cv2.CV_32F, 1, 0, ksize=3)
            gy_m = cv2.Sobel(aux_blur, cv2.CV_32F, 0, 1, ksize=3)
            grad_m = cv2.magnitude(gx_m, gy_m)
            # Recover dark-jacket motorcycles tagged shadow (127) via crisp internal edges while rejecting flat asphalt shadows
            fg = np.where((fg_raw >= 200) | ((fg_raw >= 100) & (grad_m >= 48.0)), 255, 0).astype(np.uint8)
            mmask = cv2.morphologyEx(cv2.morphologyEx(fg, cv2.MORPH_OPEN, ko_motor), cv2.MORPH_CLOSE, kc_motor)
            cnts, _ = cv2.findContours(mmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            msx, msy = roi_w / mw, roi_h / mh
            m_scale = (mw / 520.0) ** 2
            m_area_lo = max(14.0, 26.0 * m_scale)
            m_area_hi = max(800.0, 2600.0 * m_scale)
            yolo_motor_boxes = [(r[0], r[1], r[2], r[3]) for r in det_list if r[5] in motor_cls_ids_active]
            yolo_car_boxes = [(r[0], r[1], r[2], r[3]) for r in det_list if r[5] not in motor_cls_ids_active]
            for c in cnts:
                area = cv2.contourArea(c)
                if not (m_area_lo <= area <= m_area_hi):
                    continue
                cx0, cy0, cw0, ch0 = cv2.boundingRect(c)
                fx1 = rx1 + cx0 * msx
                fy1 = ry1 + cy0 * msy
                fx2 = fx1 + cw0 * msx
                fy2 = fy1 + ch0 * msy
                bw_m, bh_m = fx2 - fx1, fy2 - fy1
                if bh_m < bw_m * 0.75:
                    continue
                cxn = ((fx1 + fx2) * 0.5 - rx1) / roi_w
                cyn = ((fy1 + fy2) * 0.5 - ry1) / roi_h
                if cyn < 0.32 or fy2 >= ry2 - 8.0 or fy1 <= ry1 + 10.0 or (is_pillarboxed_cctv and cxn > 0.72 and cyn > 0.86) or not is_in_road_corridor(cxn, cyn, bh_m / roi_h, is_pillarboxed=is_pillarboxed_cctv):
                    continue
                m_area = max(1.0, bw_m * bh_m)
                dup = any(
                    _is_twin_vehicle_box((yx1, yy1, yx2, yy2), (fx1, fy1, fx2, fy2), 0.5, 0.11, True, roi_w, roi_h)
                    or math.hypot((fx1 + fx2) * 0.5 - (yx1 + yx2) * 0.5, (fy1 + fy2) * 0.5 - (yy1 + yy2) * 0.5) < 18.0
                    for yx1, yy1, yx2, yy2 in yolo_motor_boxes
                ) or any(
                    max(0.0, min(fx2, cx2 + 16.0) - max(fx1, cx1 - 16.0)) * max(0.0, min(fy2, cy2 + 18.0) - max(fy1, cy1 - 10.0)) / m_area > (0.14 if (cx2 - cx1) > 0.14 * roi_w else 0.28)
                    or (
                        (fy1 <= cy1 + 26.0 or fy2 <= cy2 + 14.0)
                        and max(0.0, min(fx2, cx2 + 8.0) - max(fx1, cx1 - 8.0)) * max(0.0, min(fy2, cy2 + 8.0) - max(fy1, cy1 - 6.0)) / m_area > 0.12
                    )
                    for cx1, cy1, cx2, cy2 in yolo_car_boxes
                )
                if dup:
                    continue
                persp = max(0.22, cyn + 0.05)
                nw = (bw_m / roi_w) / persp
                nh = (bh_m / roi_h) / persp
                if 0.016 <= nw <= 0.095 and 0.035 <= nh <= 0.22 and (nw * nh) <= 0.018:
                    crop_m = _crop_road(fx1, fy1, fx2, fy2)
                    vf_m = extract_crop_visual_features(crop_m)
                    if vf_m[5] < 0.12 or vf_m[6] < 0.14 or (is_pillarboxed_cctv and cxn > 0.78 and cyn < 0.74 and vf_m[6] < 0.35):
                        continue
                    if TrafficKNNClassifier.classify(fx1 - rx1, fy1 - ry1, fx2 - rx1, fy2 - ry1, roi_w, roi_h, "motion", crop_bgr=crop_m) == "motor":
                        det_list.append((float(fx1), float(fy1), float(fx2), float(fy2), 0.11, motor_cls_id))
                        yolo_motor_boxes.append((float(fx1), float(fy1), float(fx2), float(fy2)))

        if stage == "tahap5":
            t5_cands = []
            for idx_d, (bx1, by1, bx2, by2, sc, cls_i) in enumerate(det_list):
                raw_lbl = str(names.get(cls_i, "motor")) if isinstance(names, dict) else "motor"
                lbl_t5 = _map_vehicle_label(bx1, by1, bx2, by2, raw_lbl)
                col_t5 = VEHICLE_COLORS_BGR.get(lbl_t5, (34, 197, 94))
                t5_cands.append((idx_d + 1, lbl_t5, float(sc), bx1, by1, bx2, by2, col_t5, False))
            kept_t5 = _dedup_resolved_obs(t5_cands, track_dup_drops=False)
            fg_mask_t5 = m_info["mask"] if m_info is not None else None
            mw_t5 = motion_analyzer.proc_w if motion_analyzer is not None else roi_w
            mh_t5 = motion_analyzer.proc_h if motion_analyzer is not None else roi_h
            drawn_t5 = 0
            for _tid_t5, sp_t5, sc_t5, bx1, by1, bx2, by2, _col_t5, _c in kept_t5:
                near_border = (bx1 <= rx1 + 14.0 or bx2 >= rx2 - 14.0 or by2 >= ry2 - 14.0 or by1 <= ry1 + 22.0)
                need_fg_check = (sc_t5 < 0.14) or (near_border and sc_t5 < 0.24)
                if fg_mask_t5 is not None and need_fg_check:
                    mx1 = max(0, min(mw_t5 - 1, int((bx1 - rx1) * mw_t5 / roi_w)))
                    my1 = max(0, min(mh_t5 - 1, int((by1 - ry1) * mh_t5 / roi_h)))
                    mx2 = max(mx1 + 1, min(mw_t5, int((bx2 - rx1) * mw_t5 / roi_w)))
                    my2 = max(my1 + 1, min(mh_t5, int((by2 - ry1) * mh_t5 / roi_h)))
                    fg_ov = float(cv2.countNonZero(fg_mask_t5[my1:my2, mx1:mx2])) / max(1, (mx2 - mx1) * (my2 - my1))
                    if fg_ov < (0.03 if sp_t5 == "motor" else 0.05) and sc_t5 < (0.16 if near_border else 0.12):
                        continue
                cv2.rectangle(frame, (int(bx1), int(by1)), (int(bx2), int(by2)), (34, 197, 94), 2)
                drawn_t5 += 1
            total_frame_detections += drawn_t5
            _emit_frame_output(frame, cur_idx / fps, f" | Objek: {drawn_t5}{fg_hud}", cur_idx + stride > end_frame)
            return

        if stage == "tahap7" and motion_tracker is not None:
            c_rects = [(int(d[0]), int(d[1]), max(1, int(d[2] - d[0])), max(1, int(d[3] - d[1]))) for d in det_list]
            c_scores = [float(d[4]) for d in det_list]
            c_clss = [int(d[5]) for d in det_list]
            if c_rects or motion_tracker.objects:
                m_objs = motion_tracker.update(c_rects, scores=c_scores, cls_ids=c_clss)
                for oid, (_cx, _cy, rx, ry, rw, rh) in m_objs.items():
                    dis = motion_tracker.disappeared.get(oid, 0)
                    if dis > 1:
                        continue
                    sc_c = float(motion_tracker.scores.get(oid, 0.5))
                    cls_i = motion_tracker.cls_ids.get(oid)
                    raw_lbl = str(names.get(cls_i, "motor")) if (isinstance(names, dict) and cls_i is not None) else "motor"
                    label = _map_vehicle_label(float(rx), float(ry), float(rx + rw), float(ry + rh), raw_lbl)
                    color = VEHICLE_COLORS_BGR.get(label, PALETTE_BGR[int(oid) % len(PALETTE_BGR)])
                    accepted_obs.append((int(oid), label, sc_c, float(rx), float(ry), float(rx + rw), float(ry + rh), color, dis > 0))
            _record_and_draw(frame, accepted_obs, cur_idx)
            _emit_frame_output(frame, cur_idx / fps, f" | Centroid: {len(accepted_obs)}{fg_hud}", cur_idx + stride > end_frame)
            return

        if (det_list or (vehicle_tracker is not None and vehicle_tracker.tracks)) and vehicle_tracker is not None:
            tracks = vehicle_tracker.update(det_list)
            for tid, x1, y1, x2, y2, score, cls_i, is_coasted in tracks:
                raw_lbl = str(names.get(cls_i, "motor")) if isinstance(names, dict) else "motor"
                label = _map_vehicle_label(x1, y1, x2, y2, raw_lbl)
                color = VEHICLE_COLORS_BGR.get(label, PALETTE_BGR[cls_i % len(PALETTE_BGR)])
                accepted_obs.append((int(tid), label, float(score), x1, y1, x2, y2, color, is_coasted))

        _record_and_draw(frame, accepted_obs, cur_idx)
        hud_extra_t = f" | Aktif: {len(accepted_obs)}{fg_hud}" if stage == "tahap6" else ""
        _emit_frame_output(frame, cur_idx / fps, hud_extra_t, cur_idx + stride > end_frame)

    def _extract_motion_dets(m_info: dict) -> List[Tuple[float, float, float, float, float, int]]:
        dets_out: List[Tuple[float, float, float, float, float, int]] = []
        for (rx, ry, rw, rh), sc_m in zip(m_info["rects"], m_info.get("scores", [0.65] * len(m_info["rects"]))):
            cxn = (rx + rw * 0.5 - rx1) / roi_w
            cyn = (ry + rh * 0.5 - ry1) / roi_h
            if not is_in_road_corridor(cxn, cyn, rh / roi_h, is_pillarboxed=is_pillarboxed_cctv):
                continue
            persp = max(0.22, cyn + 0.05)
            nw_m = (rw / roi_w) / persp
            asp_m = rh / max(1.0, rw)
            area_m = nw_m * ((rh / roi_h) / persp)
            if is_pillarboxed_cctv and cxn > 0.84 and cyn > 0.68 and area_m < 0.015:
                continue
            cls_hint = 1 if (area_m < 0.022 and (nw_m < 0.088 or asp_m >= 1.15)) else 0
            dets_out.append((float(rx), float(ry), float(rx + rw), float(ry + rh), float(sc_m), cls_hint))
        return dets_out

    def _classify_motion_knn(
        road_fr: np.ndarray, bx1: float, by1: float, bx2: float, by2: float, sc: float
    ) -> Tuple[str, Tuple[int, int, int]]:
        if not use_traffic_knn:
            return "kendaraan_gerak", (212, 182, 6)
        rh_f, rw_f = road_fr.shape[:2]
        cx1_c = max(0, min(rw_f - 1, int(bx1 - rx1)))
        cy1_c = max(0, min(rh_f - 1, int(by1 - ry1)))
        cx2_c = max(cx1_c + 1, min(rw_f, int(bx2 - rx1)))
        cy2_c = max(cy1_c + 1, min(rh_f, int(by2 - ry1)))
        crop_b = road_fr[cy1_c:cy2_c, cx1_c:cx2_c]
        red_r = _box_red_ratio(road_fr, bx1, by1, bx2, by2)
        cyn_t = ((by1 + by2) * 0.5 - ry1) / roi_h
        persp_t = max(0.22, cyn_t + 0.05)
        nw_t = ((bx2 - bx1) / roi_w) / persp_t
        nh_t = ((by2 - by1) / roi_h) / persp_t
        area_t = nw_t * nh_t
        asp_t = (by2 - by1) / max(1.0, bx2 - bx1)
        if (red_r >= 0.12 and area_t >= 0.045 and sc >= 0.50) or (area_t >= 0.095 and nw_t >= 0.205 and nh_t >= 0.37 and sc >= 0.58):
            hint_lbl = "bus"
        elif area_t >= 0.046 and nh_t >= 0.310 and asp_t >= 1.42 and nw_t < 0.195 and sc >= 0.54:
            hint_lbl = "van"
        elif (area_t < 0.013 and nw_t < 0.086 and asp_t >= 0.85) or (area_t < 0.018 and nw_t < 0.078 and asp_t >= 1.15):
            hint_lbl = "motorcycle"
        elif area_t < 0.016 and nw_t < 0.090:
            hint_lbl = "motion"
        else:
            hint_lbl = "car"
        if hint_lbl == "motorcycle" and area_t < 0.018 and nw_t < 0.076 and asp_t >= 1.15:
            lbl_m = "motor"
        else:
            lbl_m = TrafficKNNClassifier.classify(
                bx1 - rx1, by1 - ry1, bx2 - rx1, by2 - ry1, roi_w, roi_h, hint_lbl, red_ratio=red_r, crop_bgr=crop_b
            )
        return lbl_m, VEHICLE_COLORS_BGR.get(lbl_m, (212, 182, 6))

    try:
        if needs_yolo:
            # 3-stage concurrent CPU decode -> GPU batch -> CPU postprocess/track/FFmpeg pipeline
            gpu_vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)) if device == "0" else 0.0
            batch_size = (8 if use_wide_scan else 24) if gpu_vram_gb >= 7.0 else (4 if use_wide_scan else 12)
            batch_q: "queue.Queue[Optional[list]]" = queue.Queue(maxsize=2)
            post_q: "queue.Queue[Optional[tuple]]" = queue.Queue(maxsize=36 if gpu_vram_gb >= 7.0 else 24)
            abort_ev = threading.Event()
            worker_errs: List[BaseException] = []

            def _reader_worker() -> None:
                try:
                    batch: list = []
                    fidx = start_frame
                    while fidx <= end_frame and not stop_event.is_set() and not abort_ev.is_set():
                        cur_idx = fidx
                        fidx += 1
                        if not cap.grab():
                            break
                        if (cur_idx - start_frame) % stride != 0:
                            continue
                        ok_r, fr = cap.retrieve() if hasattr(cap, "retrieve") else cap.read()
                        if not ok_r or fr is None:
                            break
                        road_fr = fr[ry1:ry2, rx1:rx2]
                        if not use_wide_scan:
                            pre_fr = cv2.resize(road_fr, (infer_w, infer_h), interpolation=cv2.INTER_LINEAR) if need_resize_infer else road_fr
                            if cfg.use_clahe:
                                pre_fr = apply_clahe_bgr(pre_fr)
                        else:
                            pre_fr = road_fr
                        if coco_aux is not None or motor_bs is not None:
                            aux_fr = cv2.resize(road_fr, (aux_w, aux_h), interpolation=cv2.INTER_LINEAR) if need_resize_aux else road_fr
                            if cfg.use_clahe and coco_aux is not None:
                                aux_fr = apply_clahe_bgr(aux_fr)
                        else:
                            aux_fr = road_fr
                        batch.append((cur_idx, fr, road_fr, pre_fr, aux_fr))
                        if len(batch) >= batch_size:
                            batch_q.put(batch)
                            batch = []
                    if batch and not stop_event.is_set() and not abort_ev.is_set():
                        batch_q.put(batch)
                except BaseException as exc:
                    worker_errs.append(exc)
                    abort_ev.set()
                finally:
                    batch_q.put(None)

            def _post_worker() -> None:
                try:
                    while True:
                        item = post_q.get()
                        if item is None:
                            break
                        if stop_event.is_set() or abort_ev.is_set():
                            continue
                        _postprocess_stage5(*item)
                except BaseException as exc:
                    worker_errs.append(exc)
                    abort_ev.set()

            t_reader = threading.Thread(target=_reader_worker, daemon=True)
            t_post = threading.Thread(target=_post_worker, daemon=True)
            t_reader.start()
            t_post.start()
            try:
                while True:
                    batch = batch_q.get()
                    if batch is None:
                        break
                    if stop_event.is_set() or abort_ev.is_set():
                        continue
                    p_list = [x[3] for x in batch]
                    a_list = [x[4] for x in batch]
                    try:
                        preds = _run_yolo_batch(p_list, a_list, device, use_half)
                    except RuntimeError:
                        if device != "cpu":
                            device = "cpu"
                            use_half = False
                            device_label = "CPU"
                            torch.set_num_threads(min(8, os.cpu_count() or 4))
                            preds = _run_yolo_batch(p_list, a_list, "cpu", False)
                        else:
                            raise
                    for (cur_idx, fr, road_fr, _pre, aux_fr), (det_np, coco_raw, names) in zip(batch, preds):
                        post_q.put((cur_idx, fr, road_fr, aux_fr, det_np, coco_raw, names))
            finally:
                if abort_ev.is_set():
                    while not post_q.empty():
                        try:
                            post_q.get_nowait()
                        except queue.Empty:
                            break
                post_q.put(None)
                t_reader.join()
                t_post.join()
            if worker_errs:
                raise worker_errs[0]
        else:
            frame_idx = start_frame
            while frame_idx <= end_frame:
                if stop_event.is_set():
                    break
                cur_idx = frame_idx
                frame_idx += 1
                if not cap.grab():
                    break
                if (cur_idx - start_frame) % stride != 0:
                    continue
                ok, frame = cap.retrieve() if hasattr(cap, "retrieve") else cap.read()
                if not ok or frame is None:
                    break

                video_sec = cur_idx / fps
                hud_extra = ""
                if stage == "tahap1":
                    # T1: display raw original video stream untouched
                    pass
                elif stage == "tahap2":
                    # T2: Hapus Background foreground mask on active road ROI
                    m_info = motion_analyzer.step(frame, compute_layers=False)
                    fg_pct_sum += m_info["fg_percent"]
                    contour_sum += m_info["contour_count"]
                    canvas = (frame * 0.18).astype(np.uint8)
                    layer_bgr = cv2.cvtColor(m_info["mask"], cv2.COLOR_GRAY2BGR)
                    canvas[ry1:ry2, rx1:rx2] = cv2.resize(layer_bgr, (roi_w, roi_h), interpolation=cv2.INTER_NEAREST)
                    cv2.rectangle(canvas, (rx1, ry1), (rx2 - 1, ry2 - 1), (71, 85, 105), 1)
                    hud_extra = f" | FG: {m_info['fg_percent']:.1f}%"
                    frame = canvas
                elif stage == "tahap3":
                    # T3: Pure Grayscale conversion on active road ROI
                    m_info = motion_analyzer.step(frame, compute_layers=False)
                    gray_bgr = cv2.cvtColor(cv2.resize(m_info["gray"], (roi_w, roi_h), interpolation=cv2.INTER_LINEAR), cv2.COLOR_GRAY2BGR)
                    canvas = (cv2.cvtColor(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR) * 0.22).astype(np.uint8)
                    canvas[ry1:ry2, rx1:rx2] = gray_bgr
                    cv2.rectangle(canvas, (rx1, ry1), (rx2 - 1, ry2 - 1), (71, 85, 105), 1)
                    hud_extra = " | CLAHE Grayscale" if cfg.use_clahe else " | Monokrom"
                    frame = canvas
                elif stage == "tahap4":
                    # T4: Dedicated Canny edge detection on active road ROI
                    m_info = motion_analyzer.step(frame, compute_layers=True)
                    fg_pct_sum += m_info["fg_percent"]
                    contour_sum += m_info["contour_count"]
                    edge_pct = float(cv2.countNonZero(m_info["edges"])) * 100.0 / max(1, motion_analyzer._road_pixels)
                    bin_pct_sum += edge_pct
                    canvas = (frame * 0.14).astype(np.uint8)
                    edge_bgr = cv2.cvtColor(cv2.resize(m_info["edges"], (roi_w, roi_h), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
                    canvas[ry1:ry2, rx1:rx2] = edge_bgr
                    cv2.rectangle(canvas, (rx1, ry1), (rx2 - 1, ry2 - 1), (71, 85, 105), 1)
                    hud_extra = f" | Canny: {edge_pct:.1f}%"
                    frame = canvas
                else:
                    # Fallback for standalone pre-YOLO motion visualization is handled inside _emit_frame_output above (T1-T4)
                    pass
                _emit_frame_output(frame, video_sec, hud_extra, frame_idx > end_frame)
    finally:
        cap.release()
        writer.close()

    # Commit line crossings strictly live inside _record_and_draw so video HUD and final KPI always match 1:1.

    # Keep each crossing event synchronized with its track's finalized full-trajectory class vote (T8)
    if stage == "tahap8" and crossing_events:
        species_crossed.clear()
        per_minute_species.clear()
        for ev in crossing_events:
            tm_ev = track_meta.get(ev["Track ID"])
            if tm_ev is not None and tm_ev["hits"] >= 5:
                ev["Jenis Kendaraan"] = tm_ev["species"]
            sp_ev = ev["Jenis Kendaraan"]
            species_crossed[sp_ev] += 1
            per_minute_species[int(ev["Menit Ke"])][sp_ev] += 1

    elapsed_total = max(1e-3, time.time() - t0)
    track_summaries = []
    avg_confs = []
    clip_end_sec = max((tm["last_sec"] for tm in track_meta.values()), default=end_sec)
    for tid, tm in sorted(track_meta.items(), key=lambda kv: (isinstance(kv[0], str), str(kv[0]) if isinstance(kv[0], str) else f"{kv[0]:09d}")):
        dur_seen = max(0.1, tm["last_sec"] - tm["first_sec"])
        net_disp = math.hypot(tm["prev_cx"] - tm["first_cx"], tm["prev_cy"] - tm["first_cy"])
        avg_c = (sum(tm["confs"]) / len(tm["confs"])) if tm["confs"] else 0.0
        if stage == "tahap8":
            if tm["dup_suppressed"]:
                continue
            # Retain active vehicles stopped/queued upstream when the clip ends instead of discarding uncrossed tracks
            in_end_queue = (
                tm["last_sec"] >= max(start_sec, clip_end_sec - 2.6)
                and tm["max_d"] < 0.0
                and tm["hits"] >= 10
                and tm["max_conf"] >= 0.30
                and (avg_c >= 0.14 or tm["hits"] >= 20)
            )
            if not tm["crossed"] and not in_end_queue and (tm["hits"] < 10 or tm["max_d"] < -20.0 or tm["min_d"] > 60.0 or net_disp < 65.0):
                continue
        elif stage in {"tahap6", "tahap7"}:
            if not tm["shown"] or tm["hits"] < 9 or net_disp < 58.0 or tm["max_conf"] < 0.17 or (tm["hits"] < 14 and avg_c < 0.14) or tm["dup_drops"] > tm["hits"] * 0.4:
                continue
        avg_spd = tm["dist_px"] / dur_seen
        eff_spd = min(avg_spd, net_disp / dur_seen) if (not tm["crossed"] and dur_seen >= 1.0) else avg_spd
        if tm["confs"]:
            avg_confs.append(avg_c)
        track_summaries.append({
            "Track ID": tid,
            "Jenis Kendaraan": tm["species"],
            "Avg Confidence": round(avg_c, 3),
            "Durasi Terlihat (s)": round(dur_seen, 1),
            "Jarak Tempuh (px)": round(tm["dist_px"], 1),
            "Kecepatan Rata-rata (px/s)": round(eff_spd, 1),
            "Status Gerak": classify_motion(eff_spd, width),
            "Melintas Garis": "Ya" if tm["crossed"] else "Tidak",
        })

    overall_conf = round(sum(avg_confs) / len(avg_confs), 3) if avg_confs else 0.0
    proc_fps_final = round(processed_steps / elapsed_total, 1)
    avg_fg_pct = round(fg_pct_sum / max(1, processed_steps), 2)
    avg_bin_pct = round(bin_pct_sum / max(1, processed_steps), 2)
    avg_contours = round(contour_sum / max(1, processed_steps), 1)

    model_tag = (
        "Original (T1)" if stage == "tahap1"
        else (os.path.basename(cfg.model_path) if stage == "tahap8"
        else (f"{cfg.motion_method.upper()}+{os.path.basename(cfg.model_path)}" if needs_yolo else cfg.motion_method.upper()))
    )
    mode_tag = "raw" if stage == "tahap1" else (
        ("knn+yolo" if use_traffic_knn else cfg.model_mode) if stage == "tahap8"
        else (f"{stage}+knn" if (needs_yolo and use_traffic_knn) else stage)
    )
    current_comp = {
        "Model": model_tag,
        "Mode": mode_tag,
        "Tahap": stage,
        "Rentang (s)": f"{start_sec:.0f}-{end_sec:.0f}",
        "Total Melintas": len(crossing_events),
        "ID Unik": len(track_summaries),
        "Avg Confidence": overall_conf,
        "FPS Proses": proc_fps_final,
        "Jenis Terdeteksi": ", ".join(sorted({t["Jenis Kendaraan"] for t in track_summaries})) or "-",
    }
    comp_rows = list(previous_runs or []) + [current_comp]

    meta = {
        "video_name": os.path.basename(cfg.video_path),
        "width": width,
        "height": height,
        "fps": fps,
        "start_sec": start_sec,
        "end_sec": end_sec,
        "analyzed_dur": end_sec - start_sec,
        "analysis_stage": stage,
        "model_name": model_tag,
        "model_mode": cfg.model_mode if needs_yolo else stage,
        "use_knn": use_traffic_knn,
        "conf": cfg.conf,
        "frame_stride": stride,
        "motion_method": cfg.motion_method,
        "avg_fg_percent": avg_fg_pct,
        "avg_bin_percent": avg_bin_pct,
        "avg_confidence": overall_conf,
        "proc_fps": proc_fps_final,
        "elapsed_sec": round(elapsed_total, 1),
        "device": device_label,
        "codec": writer.codec_used,
    }
    insights = _build_traffic_insights(meta, crossing_events, track_summaries)
    export_excel_report(out_excel_path, meta, crossing_events, track_summaries, comp_rows, insights=insights)

    return {
        "meta": meta,
        "kpis": {
            "total_crossings": len(crossing_events),
            "unique_tracks": len(track_summaries),
            "total_frame_detections": total_frame_detections,
            "avg_fg_percent": avg_fg_pct,
            "avg_bin_percent": avg_bin_pct,
            "avg_contours": avg_contours,
            "avg_confidence": overall_conf,
            "proc_fps": proc_fps_final,
            "elapsed_sec": round(elapsed_total, 1),
            "species_counts": dict(species_crossed),
            "all_tracked_species": {
                sp: sum(1 for t in track_summaries if t["Jenis Kendaraan"] == sp)
                for sp in sorted({t["Jenis Kendaraan"] for t in track_summaries})
            },
        },
        "analysis_summary": {
            "conclusions": [{"title": t, "text": b} for t, b in insights["conclusions"]],
            "motion_counts": insights["motion_counts"],
            "avg_speed": insights["avg_speed"],
            "avg_dur": insights["avg_dur"],
        },
        "per_minute": {str(m): dict(d) for m, d in sorted(per_minute_species.items())},
        "crossing_events": crossing_events,
        "track_summaries": track_summaries,
        "comparison_rows": comp_rows,
        "output_video_path": out_video_path,
        "output_excel_path": out_excel_path,
    }
