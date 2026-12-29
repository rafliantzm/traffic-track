"""FastAPI web server for TrafficTrack — Land Transport Detection & KNN Classification."""
from __future__ import annotations

from contextlib import asynccontextmanager
import os
import threading
import uuid
from typing import Dict, List, Optional

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from engine import JobConfig, LineConfig, TrafficKNNClassifier, _get_yolo_model, inspect_tugas2_frame, run_detection_job

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
MODELS_DIR = os.path.join(BASE_DIR, "models")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
STATIC_DIR = os.path.join(BASE_DIR, "static")

for d in (UPLOAD_DIR, MODELS_DIR, OUTPUT_DIR, STATIC_DIR):
    os.makedirs(d, exist_ok=True)

VIDEO_EXTS = (".mp4", ".webm", ".avi", ".mov", ".mkv")
PRESET_MODELS = ["yolov8s-visdrone.pt", "yolov8s.pt", "yolo11s.pt", "yolov8n.pt"]

@asynccontextmanager
async def _lifespan(_app: FastAPI):
    if os.environ.get("TRAFFICTRACK_PRELOAD", "0") == "1":
        try:
            from ultralytics import YOLO
            TrafficKNNClassifier._ensure_loaded()
            dev = "0" if torch.cuda.is_available() else "cpu"
            dummy = np.zeros((320, 320, 3), dtype=np.uint8)
            for name in ("yolov8s-visdrone.pt", "yolo11s.pt"):
                path = os.path.join(BASE_DIR, name)
                if os.path.isfile(path):
                    m = _get_yolo_model(path, YOLO)
                    m.predict([dummy], imgsz=320, device=dev, verbose=False)
        except Exception as exc:
            print(f"[preload warning] {exc}")
    yield


app = FastAPI(title="TrafficTrack — Land Transport Detection & KNN Classification", lifespan=_lifespan)

_lock = threading.Lock()
_jobs: Dict[str, dict] = {}
_stop_events: Dict[str, threading.Event] = {}
_comparison_history: List[dict] = []


class LinePayload(BaseModel):
    x1: float = Field(0.18, ge=0.0, le=1.0)
    y1: float = Field(0.79, ge=0.0, le=1.0)
    x2: float = Field(0.72, ge=0.0, le=1.0)
    y2: float = Field(0.64, ge=0.0, le=1.0)


class StartJobPayload(BaseModel):
    video_id: str
    model_path: str = "yolov8s-visdrone.pt"
    model_mode: str = "pretrained"  # "pretrained" | "custom"
    conf: float = Field(0.09, ge=0.05, le=0.95)
    imgsz: int = Field(704, ge=320, le=1280)
    start_sec: float = Field(0.0, ge=0.0)
    end_sec: float = Field(65.0, ge=0.0)
    frame_stride: int = Field(2, ge=1, le=10)
    draw_trails: bool = True
    line: LinePayload = Field(default_factory=LinePayload)
    analysis_stage: str = "tahap8"
    wide_scan: bool = False
    use_knn: bool = True
    motion_method: str = "mog2"
    min_motion_area: int = Field(500, ge=100, le=20000)
    bin_thresh: int = Field(127, ge=0, le=255)
    edge_method: str = "sobel"
    edge_thresh: int = Field(50, ge=0, le=255)
    use_clahe: bool = False
    track_unclassified_motion: bool = False


def _resolve_video(video_id: str) -> str:
    """Resolve a video identifier safely inside BASE_DIR or UPLOAD_DIR."""
    clean = os.path.basename(video_id)
    for folder in (BASE_DIR, UPLOAD_DIR):
        candidate = os.path.abspath(os.path.join(folder, clean))
        if candidate.startswith(os.path.abspath(folder)) and os.path.isfile(candidate):
            return candidate
    raise HTTPException(status_code=404, detail=f"Video tidak ditemukan: {clean}")


def _resolve_model(model_name: str) -> str:
    """Resolve a preset YOLO weight name or an uploaded/local .pt file safely."""
    if model_name in PRESET_MODELS:
        return model_name
    clean = os.path.basename(model_name)
    for folder in (MODELS_DIR, BASE_DIR):
        candidate = os.path.abspath(os.path.join(folder, clean))
        if candidate.startswith(os.path.abspath(folder)) and os.path.isfile(candidate) and clean.lower().endswith(".pt"):
            return candidate
    raise HTTPException(status_code=404, detail=f"Model .pt tidak ditemukan: {clean}")


def _video_metadata(path: str, source_tag: str) -> dict:
    cap = cv2.VideoCapture(path)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    cap.release()
    dur = round(frames / fps, 2) if fps > 0 else 0.0
    return {
        "id": os.path.basename(path),
        "name": os.path.basename(path),
        "source": source_tag,
        "size_mb": round(os.path.getsize(path) / (1024 * 1024), 2),
        "width": w,
        "height": h,
        "fps": round(fps, 2),
        "duration_sec": dur,
    }


@app.get("/api/system")
def get_system_info():
    has_cuda = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if has_cuda else None
    return {
        "device": "CUDA" if has_cuda else "CPU",
        "gpu_name": gpu_name,
        "cpu_cores": os.cpu_count(),
    }


@app.get("/api/videos")
def list_videos():
    items = []
    seen = set()
    for folder, tag in ((BASE_DIR, "workspace"), (UPLOAD_DIR, "upload")):
        for fname in sorted(os.listdir(folder)):
            if fname.lower().endswith(VIDEO_EXTS) and fname not in seen:
                fpath = os.path.join(folder, fname)
                if os.path.isfile(fpath):
                    seen.add(fname)
                    items.append(_video_metadata(fpath, tag))
    return {"videos": items}


@app.get("/api/models")
def list_models():
    custom = []
    for folder in (MODELS_DIR, BASE_DIR):
        for fname in sorted(os.listdir(folder)):
            if fname.lower().endswith(".pt") and fname not in PRESET_MODELS and fname not in custom:
                custom.append(fname)
    return {"presets": PRESET_MODELS, "custom": custom}


@app.post("/api/upload-video")
async def upload_video(file: UploadFile = File(...)):
    fname = os.path.basename(file.filename or "video.mp4")
    if not fname.lower().endswith(VIDEO_EXTS):
        raise HTTPException(status_code=400, detail="Format harus berupa video (.mp4/.webm/.mov/.avi).")
    dest = os.path.join(UPLOAD_DIR, fname)
    with open(dest, "wb") as out:
        while chunk := await file.read(1024 * 1024):
            out.write(chunk)
    return _video_metadata(dest, "upload")


@app.post("/api/upload-model")
async def upload_model(file: UploadFile = File(...)):
    fname = os.path.basename(file.filename or "best.pt")
    if not fname.lower().endswith(".pt"):
        raise HTTPException(status_code=400, detail="File model harus berformat .pt (PyTorch YOLO weights).")
    dest = os.path.join(MODELS_DIR, fname)
    with open(dest, "wb") as out:
        while chunk := await file.read(1024 * 1024):
            out.write(chunk)
    return {"name": fname, "size_mb": round(os.path.getsize(dest) / (1024 * 1024), 2)}


@app.get("/api/frame-preview")
def get_frame_preview(video_id: str = Query(...), sec: float = Query(45.0, ge=0.0)):
    path = _resolve_video(video_id)
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise HTTPException(status_code=500, detail="Gagal membaca video.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fidx = min(max(0, int(sec * fps)), max(0, total - 1))
    cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise HTTPException(status_code=500, detail="Gagal mengambil frame pada waktu tersebut.")
    ok_jpg, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok_jpg:
        raise HTTPException(status_code=500, detail="Gagal encode JPEG.")
    return Response(content=buf.tobytes(), media_type="image/jpeg")


@app.get("/api/tugas2-inspect")
def get_tugas2_inspect(
    video_id: str = Query(...),
    sec: float = Query(45.0, ge=0.0),
    method: str = Query("mog2"),
    bin_thresh: int = Query(127, ge=0, le=255),
    edge_method: str = Query("sobel"),
    edge_thresh: int = Query(50, ge=0, le=255),
    min_area: int = Query(700, ge=100, le=20000),
    use_clahe: bool = Query(True),
):
    path = _resolve_video(video_id)
    try:
        return inspect_tugas2_frame(
            video_path=path,
            sec=sec,
            method=method,
            bin_thresh=bin_thresh,
            edge_method=edge_method,
            edge_thresh=edge_thresh,
            min_area=min_area,
            use_clahe=use_clahe,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/jobs/start")
def start_job(payload: StartJobPayload):
    video_path = _resolve_video(payload.video_id)
    model_path = _resolve_model(payload.model_path)

    job_id = uuid.uuid4().hex[:10]
    stop_ev = threading.Event()

    cfg = JobConfig(
        video_path=video_path,
        model_path=model_path,
        model_mode=payload.model_mode,
        conf=payload.conf,
        imgsz=payload.imgsz,
        start_sec=payload.start_sec,
        end_sec=payload.end_sec,
        frame_stride=payload.frame_stride,
        line=LineConfig(x1=payload.line.x1, y1=payload.line.y1, x2=payload.line.x2, y2=payload.line.y2),
        draw_trails=payload.draw_trails,
        output_dir=OUTPUT_DIR,
        analysis_stage=payload.analysis_stage,
        wide_scan=payload.wide_scan,
        use_knn=payload.use_knn,
        motion_method=payload.motion_method,
        min_motion_area=payload.min_motion_area,
        bin_thresh=payload.bin_thresh,
        edge_method=payload.edge_method,
        edge_thresh=payload.edge_thresh,
        use_clahe=payload.use_clahe,
        track_unclassified_motion=payload.track_unclassified_motion,
    )

    with _lock:
        _stop_events[job_id] = stop_ev
        _jobs[job_id] = {
            "job_id": job_id,
            "status": "running",
            "progress_pct": 0.0,
            "processed_steps": 0,
            "total_steps": 1,
            "proc_fps": 0.0,
            "video_sec": payload.start_sec,
            "total_crossings": 0,
            "species_counts": {},
            "preview_jpg": None,
            "result": None,
            "error": None,
        }
        prev_runs = list(_comparison_history)

    def _on_progress(prog: dict):
        with _lock:
            j = _jobs.get(job_id)
            if j is not None:
                j.update({k: v for k, v in prog.items() if v is not None})

    def _worker():
        try:
            res = run_detection_job(cfg, stop_ev, _on_progress, previous_runs=prev_runs)
            with _lock:
                _comparison_history.clear()
                _comparison_history.extend(res["comparison_rows"])
                j = _jobs[job_id]
                j["status"] = "stopped" if stop_ev.is_set() else "done"
                j["progress_pct"] = 100.0 if not stop_ev.is_set() else j["progress_pct"]
                j["result"] = res
        except Exception as exc:
            with _lock:
                _jobs[job_id]["status"] = "error"
                _jobs[job_id]["error"] = str(exc)

    threading.Thread(target=_worker, daemon=True).start()
    return {"job_id": job_id, "status": "running"}


@app.post("/api/jobs/{job_id}/stop")
def stop_job(job_id: str):
    ev = _stop_events.get(job_id)
    if ev is None:
        raise HTTPException(status_code=404, detail="Job tidak ditemukan.")
    ev.set()
    return {"job_id": job_id, "stopping": True}


@app.post("/api/comparison/reset")
def reset_comparison():
    with _lock:
        _comparison_history.clear()
    return {"cleared": True}


@app.get("/api/jobs/{job_id}")
def get_job_status(job_id: str):
    with _lock:
        j = _jobs.get(job_id)
        if j is None:
            raise HTTPException(status_code=404, detail="Job tidak ditemukan.")
        payload = {k: v for k, v in j.items() if k != "preview_jpg"}
        payload["has_preview"] = j.get("preview_jpg") is not None
        return payload


@app.get("/api/jobs/{job_id}/preview.jpg")
def get_job_preview(job_id: str):
    with _lock:
        j = _jobs.get(job_id)
        jpg: Optional[bytes] = j.get("preview_jpg") if j else None
    if not jpg:
        raise HTTPException(status_code=404, detail="Preview belum tersedia.")
    return Response(content=jpg, media_type="image/jpeg")


@app.get("/api/jobs/{job_id}/video")
def get_job_video(job_id: str, download: int = Query(0)):
    with _lock:
        j = _jobs.get(job_id)
        res = j.get("result") if j else None
    if not res or not os.path.isfile(res["output_video_path"]):
        raise HTTPException(status_code=404, detail="Video output belum tersedia.")
    fpath = res["output_video_path"]
    headers = {"Cache-Control": "private, max-age=3600"}
    if download:
        return FileResponse(fpath, media_type="video/mp4", filename=os.path.basename(fpath), headers=headers)
    return FileResponse(fpath, media_type="video/mp4", headers=headers)


@app.get("/api/jobs/{job_id}/excel")
def get_job_excel(job_id: str):
    with _lock:
        j = _jobs.get(job_id)
        res = j.get("result") if j else None
    if not res or not os.path.isfile(res["output_excel_path"]):
        raise HTTPException(status_code=404, detail="Laporan Excel belum tersedia.")
    return FileResponse(
        res["output_excel_path"],
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        filename=os.path.basename(res["output_excel_path"]),
    )


@app.get("/")
def serve_index():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
