import os
import sys
import threading
import tempfile
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from engine import (
    CentroidTracker,
    JobConfig,
    LineConfig,
    LineCounter,
    MotionAnalyzer,
    TrafficKNNClassifier,
    UnifiedVehicleTracker,
    _is_twin_vehicle_box,
    apply_clahe_bgr,
    classify_motion,
    detect_content_roi,
    export_excel_report,
    is_in_road_corridor,
    merge_rects,
    run_detection_job,
)


def test_line_counter_and_hysteresis():
    # Vertical line at x=500 from y=50 to y=650
    lc = LineCounter(500, 50, 500, 650, deadzone_px=8.0, cooldown_sec=3.0)
    assert lc.update(1, 450, 300, 1.0) is None
    assert lc.update(1, 498, 300, 1.2) is None  # inside deadzone
    assert lc.update(1, 530, 300, 1.5) == "Kiri -> Kanan"
    # Immediate jitter inside deadzone or same side within cooldown should not double count
    assert lc.update(1, 495, 300, 2.0) is None
    assert lc.update(1, 520, 300, 2.5) is None
    # Crossing back after cooldown triggers opposite direction
    assert lc.update(1, 530, 300, 6.0) is None
    assert lc.update(1, 470, 300, 6.5) == "Kanan -> Kiri"
    # Uncommitted hits==1 pre-line anchor must preserve prev_side for the next frame
    lc2 = LineCounter(100, 360, 1100, 360, deadzone_px=0.5, cooldown_sec=3.0)
    assert lc2.update(7, 500, 340, 1.0, can_commit=False) is None
    assert lc2.update(7, 500, 380, 1.1, can_commit=True) == "Atas -> Bawah"

    # Horizontal line at y=360
    lh = LineCounter(100, 360, 1100, 360, deadzone_px=8.0, cooldown_sec=3.0)
    assert lh.update(2, 500, 320, 1.0) is None
    assert lh.update(2, 500, 400, 1.5) == "Atas -> Bawah"


def test_motion_classification():
    assert classify_motion(5.0, 1280) == "Berhenti / Macet"
    assert classify_motion(30.0, 1280) == "Melaju Normal"
    assert classify_motion(90.0, 1280) == "Melaju Cepat"


def test_traffic_knn_and_roi():
    import numpy as np

    roi_w, roi_h = 880, 620
    # Perspective-calibrated 6D Semarang CCTV boxes at yn=0.55 (persp=0.60)
    assert TrafficKNNClassifier.classify(428, 317, 452, 365, roi_w, roi_h, "motorcycle") == "motor"
    assert TrafficKNNClassifier.classify(409, 312, 471, 370, roi_w, roi_h, "car") == "mobil"
    assert TrafficKNNClassifier.classify(399, 286, 481, 396, roi_w, roi_h, "van") == "minibus"
    assert TrafficKNNClassifier.classify(377, 258, 502, 423, roi_w, roi_h, "bus", red_ratio=0.28) == "bus"
    # Misclassified truck on red Trans Semarang bus recovers to bus via 6D color+geometry
    assert TrafficKNNClassifier.classify(377, 258, 502, 423, roi_w, roi_h, "truck", red_ratio=0.30) == "bus"
    # Wide hatchback mislabeled tricycle/motor must not become motor; tiny far box must not become bus
    assert TrafficKNNClassifier.classify(360, 310, 445, 390, roi_w, roi_h, "tricycle") == "mobil"
    assert TrafficKNNClassifier.classify(200, 120, 245, 195, roi_w, roi_h, "truck", red_ratio=0.05) != "bus"
    # 12D visual crop checks: dark SUV labeled 'van' must stay mobil; tall white non-red van is minibus; low-asp scooter stays motor
    dark_suv_crop = np.full((64, 64, 3), 45, dtype=np.uint8)
    dark_suv_crop[38:, 8:56] = 150
    assert TrafficKNNClassifier.classify(401, 303, 479, 379, roi_w, roi_h, "van", crop_bgr=dark_suv_crop) == "mobil"
    hiace_crop = np.full((96, 64, 3), 215, dtype=np.uint8)
    assert TrafficKNNClassifier.classify(394, 260, 486, 424, roi_w, roi_h, "van", crop_bgr=hiace_crop) == "minibus"
    low_asp_motor = np.full((32, 36, 3), 90, dtype=np.uint8)
    assert TrafficKNNClassifier.classify(423, 326, 457, 356, roi_w, roi_h, "motor", crop_bgr=low_asp_motor) == "motor"

    # Velocity-coasted tracker keeps confirmed track alive through short cable occlusion & retires exits
    ut = UnifiedVehicleTracker(max_disappeared=10, max_distance=60.0, bounds=(0.0, 0.0, 880.0, 620.0), coast_frames=3)
    ut.update([(100.0, 100.0, 140.0, 150.0, 0.5, 3)])
    ut.update([(102.0, 115.0, 142.0, 165.0, 0.5, 3)])
    coasted = ut.update([])
    assert len(coasted) == 1 and coasted[0][0] == 1 and coasted[0][7] is True and coasted[0][2] > 115.0
    # Exiting near bottom retires immediately on dis >= 2
    ut2 = UnifiedVehicleTracker(max_disappeared=10, max_distance=60.0, bounds=(0.0, 0.0, 880.0, 620.0), coast_frames=3)
    ut2.update([(100.0, 580.0, 140.0, 619.0, 0.5, 3)])
    ut2.update([(100.0, 600.0, 140.0, 620.0, 0.5, 3)])
    ut2.update([])
    assert ut2.update([]) == [] and len(ut2.tracks) == 0
    # Already-crossed track must not snap backward onto a trailing platoon vehicle when stopped
    ut3 = UnifiedVehicleTracker(max_disappeared=10, max_distance=80.0, bounds=(0.0, 0.0, 880.0, 620.0), coast_frames=3)
    ut3.update([(400.0, 460.0, 480.0, 540.0, 0.6, 3)])
    ut3.update([(400.0, 460.0, 480.0, 540.0, 0.6, 3)])
    ut3.mark_crossed(1)
    obs3 = ut3.update([(400.0, 390.0, 480.0, 460.0, 0.6, 3)])
    assert len(obs3) == 2 and obs3[-1][0] == 2

    # Synthetic pillarbox + header bar frame
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    frame[105:720, 200:1080] = 128
    rx1, ry1, rx2, ry2 = detect_content_roi(frame)
    assert rx1 >= 180 and rx2 <= 1100 and ry1 >= 90 and ry2 == 720
    # Trotoar/building/curb/palm foliage coordinates must be excluded while real road edge lanes stay active
    for cxn_bad, cyn_bad in ((0.535, 0.408), (0.016, 0.236), (0.713, 0.585), (0.900, 0.663), (0.581, 0.449), (0.394, 0.252)):
        assert not is_in_road_corridor(cxn_bad, cyn_bad, 0.04, is_pillarboxed=True), (cxn_bad, cyn_bad)
    for cxn_ok, cyn_ok in ((0.540, 0.474), (0.678, 0.596), (0.191, 0.312), (0.330, 0.187), (0.370, 0.266)):
        assert is_in_road_corridor(cxn_ok, cyn_ok, 0.05, is_pillarboxed=True), (cxn_ok, cyn_ok)


def test_tugas2_motion_primitives():
    import numpy as np
    assert merge_rects([(10, 10, 20, 20), (28, 12, 20, 20)], pad_x=10, pad_y=10) == [(10, 10, 38, 22)]
    tr = CentroidTracker(max_disappeared=3, max_distance=50.0)
    tr.update([(100, 100, 30, 30)])
    tr.update([(112, 102, 30, 30)])
    assert tr.hits[1] == 2

    img1 = np.zeros((360, 640, 3), dtype=np.uint8)
    img2 = img1.copy()
    img2[120:200, 200:290] = 220
    clahe_img = apply_clahe_bgr(img2)
    assert clahe_img.shape == img2.shape

    for m in ("mog2", "knn", "diff"):
        ma = MotionAnalyzer(method=m, width=640, min_area=300)
        ma.step(img1)
        out = ma.step(img2, compute_layers=True)
        assert "mask" in out and "binary" in out and "edges" in out
        assert len(out["rects"]) >= 1 and len(out["scores"]) == len(out["rects"])
        assert out["fg_percent"] > 0.0 and out["bin_percent"] > 0.0

    # Verify same-column vertical merge does not glue horizontally adjacent lanes
    merged_v = MotionAnalyzer._merge_vertical_parts([(10, 10, 20, 20), (11, 32, 20, 20), (60, 12, 20, 20)])
    assert len(merged_v) == 2 and (60, 12, 20, 20) in merged_v

    # Excel reporting must use 'Detail kendaraan' and include zero-filled 4-class columns in 'per_menit'
    with tempfile.TemporaryDirectory() as tmp:
        xlsx_p = os.path.join(tmp, "check_report.xlsx")
        export_excel_report(
            xlsx_p,
            {"video_name": "test.mp4", "width": 1280, "height": 720, "fps": 30.0},
            [{"Waktu Video": "00:05", "Menit Ke": 1, "Track ID": 1, "Jenis Kendaraan": "motor", "Confidence": 0.8, "Arah Lintasan": "Atas -> Bawah", "Kecepatan (px/s)": 50.0, "Status Gerak": "Melaju Normal"}],
            [],
            [],
        )
        with pd.ExcelFile(xlsx_p) as xl:
            assert xl.sheet_names == ["ringkasan", "per_menit", "Detail kendaraan", "Analisis_Pergerakan", "Perbandingan_Model"], xl.sheet_names
            pm = pd.read_excel(xl, sheet_name="per_menit")
            assert list(pm.columns) == ["Menit Ke", "motor", "mobil", "minibus", "bus", "Total Per Menit"], list(pm.columns)
            assert int(pm.loc[0, "bus"]) == 0 and int(pm.loc[0, "Total Per Menit"]) == 1
            ring = pd.read_excel(xl, sheet_name="ringkasan", header=None)
            ring_txt = " ".join(ring.astype(object).fillna("").astype(str).values.ravel().tolist()).lower()
            assert "proporsi jenis kendaraan" in ring_txt and "hasil analisis dan kesimpulan" in ring_txt

    # Twin/stack suppression must collapse rider+bike splits and roof fragments without merging adjacent vehicles
    assert _is_twin_vehicle_box((801, 455, 845, 493), (812, 415, 826, 458), 0.65, 0.38, True, 880.0, 627.0)
    assert not _is_twin_vehicle_box((324, 462, 348, 518), (310, 432, 332, 457), 0.35, 0.30, True, 880.0, 627.0)
    assert _is_twin_vehicle_box((386, 247, 413, 270), (387, 236, 413, 257), 0.63, 0.13, False, 880.0, 627.0)
    assert not _is_twin_vehicle_box((392, 253, 424, 289), (402, 273, 436, 302), 0.55, 0.39, False, 880.0, 627.0)


def test_real_traffic_video_slice():
    vpath = r"d:\WEB\UAS Animal Detection\WhatsApp Video 2026-12-15 at 13.29.21.mp4"
    assert os.path.isfile(vpath), "Traffic video missing"
    with tempfile.TemporaryDirectory() as tmp:
        # T8: Yolo/Bytrack/KNN Vehicle Counting (Dual-Model Fusion VisDrone 704 + YOLO11n + MOG2 + 6D KNN)
        cfg = JobConfig(
            video_path=vpath,
            model_path="yolov8s-visdrone.pt",
            model_mode="pretrained",
            conf=0.09,
            imgsz=704,
            start_sec=0.0,
            end_sec=65.0,
            frame_stride=2,
            analysis_stage="tahap8",
            wide_scan=False,
            use_knn=True,
            line=LineConfig(0.18, 0.79, 0.72, 0.64),
            output_dir=tmp,
        )
        progs = []
        res = run_detection_job(cfg, threading.Event(), lambda p: progs.append(p))
        assert os.path.isfile(res["output_video_path"]) and os.path.getsize(res["output_video_path"]) > 10000
        assert os.path.isfile(res["output_excel_path"])
        with pd.ExcelFile(res["output_excel_path"]) as xl:
            assert set(["ringkasan", "per_menit", "Detail kendaraan", "Analisis_Pergerakan", "Perbandingan_Model"]).issubset(xl.sheet_names)
        detected_types = set(t["Jenis Kendaraan"] for t in res["track_summaries"])
        assert {"motor", "mobil", "minibus", "bus"}.issubset(detected_types), f"Missing target classes: {detected_types}"
        assert res["kpis"]["species_counts"].get("bus", 0) == 1, res["kpis"]
        assert res["kpis"]["species_counts"].get("minibus", 0) == 1, res["kpis"]
        assert res["kpis"]["all_tracked_species"].get("minibus", 0) == 1, res["kpis"]
        assert 110 <= res["kpis"]["total_crossings"] <= res["kpis"]["unique_tracks"], f"Unexpected crossings: {res['kpis']}"
        assert res["kpis"]["unique_tracks"] >= res["kpis"]["total_crossings"] + 20, f"End-of-clip queue not retained: {res['kpis']}"
        assert res["analysis_summary"]["motion_counts"].get("Berhenti / Macet", 0) >= 5, res["analysis_summary"]
        gap_ratio = (res["kpis"]["unique_tracks"] - res["kpis"]["total_crossings"]) / max(1, res["kpis"]["unique_tracks"])
        assert gap_ratio <= 0.30, f"Gap ratio too large ({gap_ratio:.2%}): {res['kpis']}"
        assert res["kpis"]["species_counts"].get("motor", 0) > res["kpis"]["species_counts"].get("mobil", 0), res["kpis"]
        late_crossings = [e for e in res["crossing_events"] if str(e["Waktu Video"]).startswith("01:")]
        assert len(late_crossings) <= 2, f"Duplicate crossings in 01:00+ detected: {late_crossings}"
        assert len(res.get("analysis_summary", {}).get("conclusions", [])) >= 4
        print("T8 Yolo/Bytrack/KNN KPIs:", res["kpis"])
        print("Detected classes:", detected_types)
        print("Codec used:", res["meta"]["codec"], "| Device:", res["meta"]["device"])

        # T1 (Video Asli), T2 (Hapus Background), T3 (Grayscale), T4 (Canny), T5 (Moving Object) checks (15-17s)
        for st in ("tahap1", "tahap2", "tahap3", "tahap4", "tahap5"):
            cfg_s = JobConfig(
                video_path=vpath,
                start_sec=15.0,
                end_sec=17.0,
                frame_stride=2,
                analysis_stage=st,
                output_dir=tmp,
            )
            res_s = run_detection_job(cfg_s, threading.Event(), lambda p: None)
            sk = res_s["kpis"]
            assert res_s["meta"]["analysis_stage"] == st and os.path.isfile(res_s["output_video_path"])
            if st == "tahap1":
                assert sk["total_crossings"] == 0 and sk["unique_tracks"] == 0 and sk["total_frame_detections"] == 0, sk
            elif st == "tahap2":
                assert sk["avg_fg_percent"] >= 5.0 and sk["total_crossings"] == 0 and sk["total_frame_detections"] == 0, sk
            elif st == "tahap3":
                assert sk["total_crossings"] == 0 and sk["total_frame_detections"] == 0 and sk["avg_bin_percent"] == 0.0, sk
            elif st == "tahap4":
                assert sk["avg_bin_percent"] > 0.0 and sk["total_crossings"] == 0 and sk["total_frame_detections"] == 0, sk
            elif st == "tahap5":
                assert sk["total_frame_detections"] > 0 and sk["unique_tracks"] == 0 and sk["total_crossings"] == 0 and sk["avg_fg_percent"] > 0.0, sk

        # T6 (Bounding Box) & T7 (Centeroid) checks (0-20s) aligned with T8 YOLO+KNN quality
        for st in ("tahap6", "tahap7"):
            cfg_t = JobConfig(
                video_path=vpath,
                start_sec=0.0,
                end_sec=20.0,
                frame_stride=2,
                analysis_stage=st,
                line=LineConfig(0.18, 0.79, 0.72, 0.64),
                output_dir=tmp,
            )
            res_t = run_detection_job(cfg_t, threading.Event(), lambda p: None)
            tk = res_t["kpis"]
            assert res_t["meta"]["analysis_stage"] == st and os.path.isfile(res_t["output_video_path"])
            assert 45 <= tk["unique_tracks"] <= 130 and tk["total_crossings"] == 0 and tk["avg_confidence"] >= 0.22 and tk["avg_fg_percent"] > 0.0, tk
            assert tk["all_tracked_species"].get("motor", 0) > tk["all_tracked_species"].get("mobil", 0), tk
            assert tk["all_tracked_species"].get("minibus", 0) == 0, tk
            print(f"{st.upper()} (0-20s) KPIs:", tk)


def test_fastapi_routes():
    from fastapi.testclient import TestClient
    from app import app
    client = TestClient(app)
    assert client.get("/").status_code == 200
    r_sys = client.get("/api/system")
    assert r_sys.status_code == 200 and "device" in r_sys.json()
    r_vid = client.get("/api/videos")
    assert r_vid.status_code == 200
    vids = r_vid.json()["videos"]
    vname = "WhatsApp Video 2026-12-15 at 13.29.21.mp4"
    assert any(v["id"] == vname for v in vids)
    r_prev = client.get("/api/frame-preview", params={"video_id": vname, "sec": 15})
    assert r_prev.status_code == 200 and r_prev.headers["content-type"] == "image/jpeg"
    r_t2 = client.get("/api/tugas2-inspect", params={"video_id": vname, "sec": 15, "method": "mog2"})
    assert r_t2.status_code == 200
    t2 = r_t2.json()
    assert set(["orig", "gray", "binary", "edges", "mask", "motion"]).issubset(t2["layers"].keys())


if __name__ == "__main__":
    test_line_counter_and_hysteresis()
    test_motion_classification()
    test_traffic_knn_and_roi()
    test_tugas2_motion_primitives()
    test_real_traffic_video_slice()
    test_fastapi_routes()
    print("ALL TESTS PASSED")
