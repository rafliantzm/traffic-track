(() => {
  const els = {
    deviceLabel: document.getElementById("deviceLabel"),
    statusDot: document.getElementById("statusDot"),
    statusText: document.getElementById("statusText"),
    btnDownloadVideo: document.getElementById("btnDownloadVideo"),
    btnDownloadExcel: document.getElementById("btnDownloadExcel"),
    videoSelect: document.getElementById("videoSelect"),
    videoMetaInfo: document.getElementById("videoMetaInfo"),
    videoUploadInput: document.getElementById("videoUploadInput"),
    startSec: document.getElementById("startSec"),
    endSec: document.getElementById("endSec"),
    frameStride: document.getElementById("frameStride"),
    imgszSelect: document.getElementById("imgszSelect"),
    btnRefreshFrame: document.getElementById("btnRefreshFrame"),
    modeRecommended: document.getElementById("modeRecommended"),
    modeLearning: document.getElementById("modeLearning"),
    advancedDrawer: document.getElementById("advancedDrawer"),
    modelMode: document.getElementById("modelMode"),
    modelSelect: document.getElementById("modelSelect"),
    modelUploadInput: document.getElementById("modelUploadInput"),
    confSlider: document.getElementById("confSlider"),
    confVal: document.getElementById("confVal"),
    useKnn: document.getElementById("useKnn"),
    wideScan: document.getElementById("wideScan"),
    drawTrails: document.getElementById("drawTrails"),
    analysisStage: document.getElementById("analysisStage"),
    stageExplainer: document.getElementById("stageExplainer"),
    motionMethod: document.getElementById("motionMethod"),
    useClahe: document.getElementById("useClahe"),
    edgeMethod: document.getElementById("edgeMethod"),
    edgeThresh: document.getElementById("edgeThresh"),
    binThresh: document.getElementById("binThresh"),
    minMotionArea: document.getElementById("minMotionArea"),
    btnLineVertical: document.getElementById("btnLineVertical"),
    btnLineHorizontal: document.getElementById("btnLineHorizontal"),
    lineCoordsLabel: document.getElementById("lineCoordsLabel"),
    btnStart: document.getElementById("btnStart"),
    btnStop: document.getElementById("btnStop"),
    viewportTitle: document.getElementById("viewportTitle"),
    viewportMeta: document.getElementById("viewportMeta"),
    lineCanvas: document.getElementById("lineCanvas"),
    livePreviewImg: document.getElementById("livePreviewImg"),
    outputVideo: document.getElementById("outputVideo"),
    progressBox: document.getElementById("progressBox"),
    progressDetail: document.getElementById("progressDetail"),
    progressPerf: document.getElementById("progressPerf"),
    progressFill: document.getElementById("progressFill"),
    kpiTotal: document.getElementById("kpiTotal"),
    kpiDirections: document.getElementById("kpiDirections"),
    kpiSpeciesCount: document.getElementById("kpiSpeciesCount"),
    kpiTopSpecies: document.getElementById("kpiTopSpecies"),
    kpiTracks: document.getElementById("kpiTracks"),
    kpiAvgConf: document.getElementById("kpiAvgConf"),
    kpiFps: document.getElementById("kpiFps"),
    kpiElapsed: document.getElementById("kpiElapsed"),
    minuteLegend: document.getElementById("minuteLegend"),
    minuteChartTitle: document.getElementById("minuteChartTitle"),
    minuteReadout: document.getElementById("minuteReadout"),
    minuteChartSvg: document.getElementById("minuteChartSvg"),
    compositionBar: document.getElementById("compositionBar"),
    speciesRankList: document.getElementById("speciesRankList"),
    speciesSummaryHint: document.getElementById("speciesSummaryHint"),
    conclusionList: document.getElementById("conclusionList"),
    searchInput: document.getElementById("searchInput"),
    speciesFilter: document.getElementById("speciesFilter"),
    btnResetFilters: document.getElementById("btnResetFilters"),
    btnResetCompare: document.getElementById("btnResetCompare"),
    tableSeekHint: document.getElementById("tableSeekHint"),
    crossingsBody: document.getElementById("crossingsBody"),
    tracksBody: document.getElementById("tracksBody"),
    compareBody: document.getElementById("compareBody"),
    tabCountCrossings: document.getElementById("tabCountCrossings"),
    tabCountTracks: document.getElementById("tabCountTracks"),
    tabCountCompare: document.getElementById("tabCountCompare"),
    tablePaginationNote: document.getElementById("tablePaginationNote"),
    btnToggleAllRows: document.getElementById("btnToggleAllRows"),
  };

  const VEHICLE_META = {
    motor: { label: "Motor", cssVar: "--color-vehicle-motor", swatchClass: "swatch-motor", barClass: "comp-seg--motor" },
    mobil: { label: "Mobil", cssVar: "--color-vehicle-mobil", swatchClass: "swatch-mobil", barClass: "comp-seg--mobil" },
    minibus: { label: "Minibus", cssVar: "--color-vehicle-minibus", swatchClass: "swatch-minibus", barClass: "comp-seg--minibus" },
    bus: { label: "Bus", cssVar: "--color-vehicle-bus", swatchClass: "swatch-bus", barClass: "comp-seg--bus" },
  };

  const STAGE_EXPLAINERS = {
    tahap1: "Tahap 1 (Video Asli) menampilkan rekaman video asli apa adanya untuk mengecek kualitas gambar dan sudut kamera.",
    tahap2: "Tahap 2 (Hapus Background) memisahkan kendaraan bergerak dari aspal jalan sebagai siluet hitam dan putih.",
    tahap3: "Tahap 3 (Grayscale) mengonversi jalan ke skala keabuan (monokrom) sebelum deteksi tepi.",
    tahap4: "Tahap 4 (Canny) mengekstrak peta tepi biner khusus memakai algoritma deteksi tepi Canny.",
    tahap5: "Tahap 5 (Moving Object) memberi kotak hijau pada setiap gumpalan objek bergerak tanpa pelacakan nomor ID.",
    tahap6: "Tahap 6 (Bounding Box) memberi nomor ID pada tiap kotak gerak dan mengenali jenisnya dengan KNN.",
    tahap7: "Tahap 7 (Centeroid) melacak perpindahan titik pusat tiap kendaraan untuk memantau arah geraknya.",
    tahap8: "Tahap 8 (Yolo/Bytrack/KNN) menjalankan pengenalan penuh untuk motor, mobil, minibus, dan bus serta menghitung jumlah yang melintasi garis.",
  };

  const state = {
    videos: [],
    models: { presets: [], custom: [] },
    line: { x1: 0.18, y1: 0.79, x2: 0.72, y2: 0.64 },
    draggingEndpoint: null,
    previewImg: null,
    currentJobId: null,
    pollTimer: null,
    lastResult: null,
    previewBusy: false,
    activeTab: "crossings",
    sortField: "time",
    sortDir: "asc",
    selectedRowTrackId: null,
    showAllRows: false,
    hiddenSeries: new Set(),
    chartBuckets: [],
    chartSeriesOrder: [],
    chartActiveIdx: null,
  };

  function cssToken(name, fallback) {
    const val = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
    return val || fallback;
  }

  function escHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function vehicleDisplay(raw) {
    const key = String(raw || "").toLowerCase();
    return VEHICLE_META[key]?.label || String(raw || "-");
  }

  function vehicleColor(raw) {
    const key = String(raw || "").toLowerCase();
    const meta = VEHICLE_META[key];
    return meta ? cssToken(meta.cssVar, "currentColor") : cssToken("--color-muted", "currentColor");
  }

  function vehicleSwatchClass(raw) {
    const key = String(raw || "").toLowerCase();
    return VEHICLE_META[key]?.swatchClass || "swatch-mobil";
  }

  function parseVideoSec(tsStr) {
    const parts = String(tsStr || "0:00").split(":").map(Number);
    if (parts.length === 2 && Number.isFinite(parts[0]) && Number.isFinite(parts[1])) {
      return parts[0] * 60 + parts[1];
    }
    return 0;
  }

  function fmtMmSs(secFloat) {
    const s = Math.max(0, Math.round(secFloat));
    const m = Math.floor(s / 60);
    const rem = s % 60;
    return `${String(m).padStart(2, "0")}:${String(rem).padStart(2, "0")}`;
  }

  function setStatus(kind, text) {
    els.statusDot.className = "status-dot " + (kind === "running" ? "running" : kind === "done" ? "active" : kind === "error" ? "error" : "");
    els.statusText.textContent = text;
  }

  function setDownloads(jobId) {
    if (!jobId) {
      for (const a of [els.btnDownloadVideo, els.btnDownloadExcel]) {
        a.href = "#";
        a.setAttribute("aria-disabled", "true");
      }
      return;
    }
    els.btnDownloadVideo.href = `/api/jobs/${jobId}/video?download=1`;
    els.btnDownloadExcel.href = `/api/jobs/${jobId}/excel`;
    for (const a of [els.btnDownloadVideo, els.btnDownloadExcel]) {
      a.removeAttribute("aria-disabled");
    }
  }

  async function initSystem() {
    try {
      const res = await fetch("/api/system");
      const data = await res.json();
      els.deviceLabel.textContent = data.gpu_name ? `${data.device}: ${data.gpu_name}` : `${data.device} (${data.cpu_cores} core)`;
      if (data.device === "CPU") {
        els.imgszSelect.value = "480";
        els.frameStride.value = "3";
      }
    } catch {
      els.deviceLabel.textContent = "Perangkat tidak terbaca";
    }
  }

  async function loadVideos(selectId) {
    const res = await fetch("/api/videos");
    const data = await res.json();
    state.videos = data.videos || [];
    els.videoSelect.innerHTML = "";
    for (const v of state.videos) {
      const opt = document.createElement("option");
      opt.value = v.id;
      opt.textContent = `${v.name} (${v.duration_sec}s, ${v.width}x${v.height})`;
      els.videoSelect.appendChild(opt);
    }
    const preferred = selectId || (state.videos.find(v => v.id.toLowerCase().includes("whatsapp")) || state.videos[0])?.id;
    if (preferred) {
      els.videoSelect.value = preferred;
      onVideoChanged();
    }
  }

  async function loadModels(selectName) {
    const res = await fetch("/api/models");
    state.models = await res.json();
    syncModelOptions(selectName);
  }

  function syncModelOptions(selectName) {
    const mode = els.modelMode.value;
    const list = mode === "custom" ? state.models.custom : state.models.presets;
    els.modelSelect.innerHTML = "";
    if (!list.length) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = "Belum ada model .pt sendiri, unggah di bawah";
      els.modelSelect.appendChild(opt);
    } else {
      for (const m of list) {
        const opt = document.createElement("option");
        opt.value = m;
        opt.textContent = m === "yolov8s-visdrone.pt"
          ? "yolov8s-visdrone.pt (Rekomendasi CCTV + KNN 4-Kelas)"
          : m === "yolov8s.pt"
          ? "yolov8s.pt (COCO + KNN 4-Kelas)"
          : m === "yolo11s.pt"
          ? "yolo11s.pt (COCO Detail Tinggi)"
          : m;
        els.modelSelect.appendChild(opt);
      }
      if (selectName && list.includes(selectName)) els.modelSelect.value = selectName;
    }
  }

  function syncDurationPresetButtons() {
    const v = state.videos.find(x => x.id === els.videoSelect.value);
    const s = Number(els.startSec.value) || 0;
    const e = Number(els.endSec.value) || 0;
    const dur = Math.round(e - s);
    document.querySelectorAll("[data-duration]").forEach((btn) => {
      const k = btn.dataset.duration;
      const isMatch = (k === "20" && dur === 20)
        || (k === "65" && (dur === 65 || (v && Math.ceil(v.duration_sec) === 65 && dur === 65)))
        || (k === "full" && v && s === 0 && e >= Math.floor(v.duration_sec));
      btn.classList.toggle("active", Boolean(isMatch));
    });
  }

  function applyDurationPreset(kind) {
    const v = state.videos.find(x => x.id === els.videoSelect.value);
    const maxSec = v ? Math.max(1, Math.ceil(v.duration_sec)) : 65;
    els.startSec.value = "0";
    if (kind === "20") {
      els.endSec.value = String(Math.min(20, maxSec));
    } else if (kind === "65") {
      els.endSec.value = String(Math.min(65, maxSec));
    } else {
      els.endSec.value = String(Math.min(180, maxSec));
    }
    syncDurationPresetButtons();
    loadPreviewFrame();
  }

  function onVideoChanged() {
    const v = state.videos.find(x => x.id === els.videoSelect.value);
    if (!v) return;
    els.videoMetaInfo.textContent = `${v.width}x${v.height}, ${v.fps} FPS, durasi ${v.duration_sec} detik (${v.size_mb} MB)`;
    if (v.duration_sec > 180) {
      els.startSec.value = Math.min(45, Math.floor(v.duration_sec * 0.1));
      els.endSec.value = Math.min(Math.ceil(v.duration_sec), Number(els.startSec.value) + 180);
    } else {
      els.startSec.value = 0;
      els.endSec.value = Math.ceil(v.duration_sec);
    }
    syncDurationPresetButtons();
    loadPreviewFrame();
  }

  function showMode(mode) {
    els.lineCanvas.classList.toggle("hidden", mode !== "setup");
    els.livePreviewImg.classList.toggle("hidden", mode !== "running");
    els.outputVideo.classList.toggle("hidden", mode !== "result");
  }

  async function loadPreviewFrame() {
    if (state.pollTimer) return;
    const vid = els.videoSelect.value;
    if (!vid) return;
    const sec = Number(els.startSec.value) || 0;
    const prevUrl = `/api/frame-preview?video_id=${encodeURIComponent(vid)}&sec=${sec}&_t=${Date.now()}`;
    els.outputVideo.poster = `/api/frame-preview?video_id=${encodeURIComponent(vid)}&sec=${sec}`;
    showMode("setup");
    els.viewportTitle.textContent = "Kalibrasi garis penghitung kendaraan";
    els.viewportMeta.textContent = "Seret titik hijau P1 dan P2 pada jalan, lalu klik Mulai analisis.";
    const img = new Image();
    img.onload = () => {
      state.previewImg = img;
      drawCanvas();
    };
    img.src = prevUrl;
  }

  function drawCanvas() {
    const canvas = els.lineCanvas;
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    if (state.previewImg) {
      ctx.drawImage(state.previewImg, 0, 0, w, h);
    } else {
      ctx.fillStyle = cssToken("--color-shade", "#14161e");
      ctx.fillRect(0, 0, w, h);
    }

    const p1x = state.line.x1 * w;
    const p1y = state.line.y1 * h;
    const p2x = state.line.x2 * w;
    const p2y = state.line.y2 * h;
    const lineCol = cssToken("--color-success", "#52d18c");
    const inkCol = cssToken("--color-light", "#ffffff");
    const badgeBg = cssToken("--color-shade", "#14161e");

    ctx.save();
    ctx.strokeStyle = badgeBg;
    ctx.lineWidth = 7;
    ctx.lineCap = "round";
    ctx.beginPath();
    ctx.moveTo(p1x, p1y);
    ctx.lineTo(p2x, p2y);
    ctx.stroke();

    ctx.strokeStyle = lineCol;
    ctx.lineWidth = 3.5;
    ctx.beginPath();
    ctx.moveTo(p1x, p1y);
    ctx.lineTo(p2x, p2y);
    ctx.stroke();

    for (const [px, py, lbl] of [[p1x, p1y, "P1"], [p2x, p2y, "P2"]]) {
      ctx.fillStyle = lineCol;
      ctx.beginPath();
      ctx.arc(px, py, 11, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = inkCol;
      ctx.lineWidth = 2.5;
      ctx.stroke();

      ctx.fillStyle = badgeBg;
      ctx.fillRect(px + 13, py - 11, 28, 20);
      ctx.fillStyle = inkCol;
      ctx.font = "600 13px 'Wix Madefor Text', sans-serif";
      ctx.fillText(lbl, px + 18, py + 4);
    }
    ctx.restore();

    els.lineCoordsLabel.textContent = `P1(${state.line.x1.toFixed(2)}, ${state.line.y1.toFixed(2)}) ke P2(${state.line.x2.toFixed(2)}, ${state.line.y2.toFixed(2)})`;
  }

  function canvasNormPos(evt) {
    const rect = els.lineCanvas.getBoundingClientRect();
    return {
      x: Math.max(0, Math.min(1, (evt.clientX - rect.left) / rect.width)),
      y: Math.max(0, Math.min(1, (evt.clientY - rect.top) / rect.height)),
    };
  }

  els.lineCanvas.addEventListener("pointerdown", (e) => {
    const pos = canvasNormPos(e);
    const d1 = Math.hypot(pos.x - state.line.x1, pos.y - state.line.y1);
    const d2 = Math.hypot(pos.x - state.line.x2, pos.y - state.line.y2);
    state.draggingEndpoint = d1 <= d2 ? "p1" : "p2";
    els.lineCanvas.setPointerCapture(e.pointerId);
    updateDraggedPoint(pos);
  });

  els.outputVideo.addEventListener("waiting", () => {
    if (state.lastResult && !els.outputVideo.classList.contains("hidden")) {
      const m = state.lastResult.meta;
      els.viewportMeta.textContent = `Memuat stream video (${m.video_name})... Jika tunnel lambat, klik Unduh video.`;
    }
  });

  els.outputVideo.addEventListener("canplay", () => {
    if (state.lastResult && !els.outputVideo.classList.contains("hidden")) {
      const m = state.lastResult.meta;
      els.viewportMeta.textContent = `${m.video_name} pada detik ${m.start_sec.toFixed(0)} sampai ${m.end_sec.toFixed(0)}`;
    }
  });

  els.lineCanvas.addEventListener("pointermove", (e) => {
    if (!state.draggingEndpoint) return;
    updateDraggedPoint(canvasNormPos(e));
  });

  els.lineCanvas.addEventListener("pointerup", () => {
    state.draggingEndpoint = null;
  });

  function updateDraggedPoint(pos) {
    if (state.draggingEndpoint === "p1") {
      state.line.x1 = pos.x;
      state.line.y1 = pos.y;
    } else {
      state.line.x2 = pos.x;
      state.line.y2 = pos.y;
    }
    drawCanvas();
  }

  function renderLoadingTableSkeletons() {
    const rows = Array.from({ length: 4 }, () => `
      <tr>
        <td><div class="skel-bar" style="width:52px"></div></td>
        <td><div class="skel-bar" style="width:60px"></div></td>
        <td><div class="skel-bar" style="width:38px"></div></td>
        <td><div class="skel-bar" style="width:68px"></div></td>
        <td><div class="skel-bar" style="width:74px"></div></td>
        <td><div class="skel-bar" style="width:96px"></div></td>
        <td><div class="skel-bar" style="width:64px"></div></td>
        <td><div class="skel-bar" style="width:84px"></div></td>
      </tr>`).join("");
    els.crossingsBody.innerHTML = rows;
    els.tracksBody.innerHTML = rows;
  }

  async function startJob() {
    const modelPath = els.modelSelect.value;
    if (!modelPath) {
      setStatus("error", "Pilih model dahulu");
      els.viewportMeta.textContent = "Pilih model bawaan atau unggah file .pt di bagian Pengaturan lanjutan.";
      els.advancedDrawer.open = true;
      return;
    }
    setDownloads(null);
    els.btnStart.disabled = true;
    els.btnStart.setAttribute("aria-busy", "true");
    els.btnStop.disabled = false;
    els.progressBox.classList.remove("hidden");
    els.progressFill.style.transform = "scaleX(0)";
    setStatus("running", "Sedang memproses");
    showMode("running");
    els.viewportTitle.textContent = "Deteksi dan pelacakan berjalan";
    els.viewportMeta.textContent = "Video pratinjau diperbarui otomatis selama proses berlangsung.";
    renderLoadingTableSkeletons();

    const payload = {
      video_id: els.videoSelect.value,
      model_path: modelPath,
      model_mode: els.modelMode.value,
      conf: Number(els.confSlider.value),
      imgsz: Number(els.imgszSelect.value),
      start_sec: Number(els.startSec.value),
      end_sec: Number(els.endSec.value),
      frame_stride: Number(els.frameStride.value),
      draw_trails: els.drawTrails.checked,
      analysis_stage: els.analysisStage.value,
      use_knn: els.useKnn.checked,
      wide_scan: els.wideScan.checked,
      motion_method: els.motionMethod.value,
      use_clahe: els.useClahe.checked,
      edge_method: els.edgeMethod.value,
      edge_thresh: Number(els.edgeThresh.value),
      bin_thresh: Number(els.binThresh.value),
      min_motion_area: Number(els.minMotionArea.value),
      line: state.line,
    };

    const res = await fetch("/api/jobs/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) {
      setStatus("error", "Gagal memulai");
      els.btnStart.disabled = false;
      els.btnStart.removeAttribute("aria-busy");
      els.btnStop.disabled = true;
      els.viewportMeta.textContent = data.detail || "Gagal memulai analisis.";
      showMode("setup");
      return;
    }
    state.currentJobId = data.job_id;
    state.previewBusy = false;
    state.pollTimer = setInterval(pollJob, 300);
  }

  async function pollJob() {
    if (!state.currentJobId) return;
    const res = await fetch(`/api/jobs/${state.currentJobId}`);
    const j = await res.json();

    const pct = Math.max(0, Math.min(100, Number(j.progress_pct || 0)));
    els.progressFill.style.transform = `scaleX(${(pct / 100).toFixed(4)})`;
    els.progressDetail.textContent = `Frame ${j.processed_steps} dari ${j.total_steps}, posisi ${j.video_sec}s, melintas ${j.total_crossings}`;
    els.progressPerf.textContent = `${pct.toFixed(1)}% (${j.proc_fps || 0} FPS)`;
    els.kpiTotal.textContent = String(j.total_crossings || 0);
    els.kpiFps.textContent = `${j.proc_fps || 0} FPS`;

    if (j.has_preview && j.status === "running" && !state.previewBusy) {
      state.previewBusy = true;
      els.livePreviewImg.onload = els.livePreviewImg.onerror = () => {
        state.previewBusy = false;
      };
      els.livePreviewImg.src = `/api/jobs/${state.currentJobId}/preview.jpg?_t=${Date.now()}`;
    }

    if (j.status === "done" || j.status === "stopped") {
      clearInterval(state.pollTimer);
      state.pollTimer = null;
      els.btnStart.disabled = false;
      els.btnStart.removeAttribute("aria-busy");
      els.btnStop.disabled = true;
      setStatus("done", j.status === "done" ? "Selesai" : "Dihentikan");
      if (j.result) {
        state.lastResult = j.result;
        renderResult(state.currentJobId, j.result);
      }
    } else if (j.status === "error") {
      clearInterval(state.pollTimer);
      state.pollTimer = null;
      els.btnStart.disabled = false;
      els.btnStart.removeAttribute("aria-busy");
      els.btnStop.disabled = true;
      setStatus("error", "Terjadi kesalahan");
      els.viewportMeta.textContent = "Analisis gagal: " + (j.error || "Kesalahan tidak diketahui");
      showMode("setup");
    }
  }

  function renderResult(jobId, res) {
    setDownloads(jobId);
    showMode("result");
    els.viewportTitle.textContent = `Video hasil deteksi (${res.meta.model_name}, ${res.meta.codec})`;
    els.viewportMeta.textContent = `${res.meta.video_name} pada detik ${res.meta.start_sec.toFixed(0)} sampai ${res.meta.end_sec.toFixed(0)}`;
    els.outputVideo.src = `/api/jobs/${jobId}/video?_t=${Date.now()}`;
    els.outputVideo.load();

    const k = res.kpis;
    els.progressFill.style.transform = "scaleX(1)";
    els.progressDetail.textContent = `Selesai: ${k.total_crossings} melintas garis dari ${k.unique_tracks} kendaraan terlacak`;
    els.progressPerf.textContent = `100.0% (${k.proc_fps} FPS)`;
    const st = res.meta.analysis_stage || "tahap8";
    const spDisplayMap = Object.keys(k.species_counts || {}).length ? k.species_counts : (k.all_tracked_species || {});
    els.kpiTotal.textContent = String(k.total_crossings);

    const dirCounts = {};
    for (const ev of res.crossing_events) {
      dirCounts[ev["Arah Lintasan"]] = (dirCounts[ev["Arah Lintasan"]] || 0) + 1;
    }
    const dirSummary = Object.entries(dirCounts).map(([d, c]) => `${d}: ${c}`).join(" | ");
    els.kpiDirections.textContent = dirSummary || (st === "tahap8" ? "Belum ada kendaraan melewati garis" : `Mode ${st.toUpperCase()} aktif (penghitungan di T8)`);

    const spEntries = Object.entries(spDisplayMap).sort((a, b) => b[1] - a[1]);
    els.kpiSpeciesCount.textContent = String(spEntries.length);
    const countModeLabel = Object.keys(k.species_counts || {}).length ? "Terbanyak" : "Terlacak terbanyak";
    els.kpiTopSpecies.textContent = spEntries.length
      ? `${countModeLabel}: ${vehicleDisplay(spEntries[0][0])} (${spEntries[0][1]})`
      : (st === "tahap5" ? `Deteksi frame: ${k.total_frame_detections}` : st === "tahap4" ? `Tepi Canny: ${k.avg_bin_percent}%` : st === "tahap3" ? "Mode Grayscale monokrom" : `Hapus Background: ${k.avg_fg_percent}%`);
    els.kpiTracks.textContent = String(k.unique_tracks);
    els.kpiAvgConf.textContent = `Rata-rata keyakinan ${k.avg_confidence} (${st.toUpperCase()})`;
    els.kpiFps.textContent = `${k.proc_fps} FPS`;
    els.kpiElapsed.textContent = `Selesai dalam ${k.elapsed_sec} dtk (${res.meta.device})`;

    state.selectedRowTrackId = null;
    state.hiddenSeries.clear();
    renderCompositionBreakdown(spDisplayMap);
    renderMinuteTrendSvg(res);
    renderConclusionSummary(res);
    populateSpeciesFilter(res);
    renderTables();
  }

  function renderConclusionSummary(res) {
    if (!els.conclusionList) return;
    const items = res.analysis_summary?.conclusions || [];
    if (!items.length) {
      els.conclusionList.innerHTML = `<li class="empty-state">Belum ada kesimpulan untuk ditampilkan.</li>`;
      return;
    }
    els.conclusionList.innerHTML = items.map(it => `
      <li class="conclusion-item">
        <span class="conclusion-title">${escHtml(it.title)}</span>
        <span class="conclusion-body">${escHtml(it.text)}</span>
      </li>`).join("");
  }

  function renderCompositionBreakdown(spMap) {
    const entries = Object.entries(spMap || {}).sort((a, b) => b[1] - a[1]);
    const total = entries.reduce((acc, [, v]) => acc + v, 0);

    if (!entries.length || total <= 0) {
      els.compositionBar.innerHTML = "";
      els.speciesRankList.innerHTML = `<li class="empty-state">Belum ada data komposisi jenis kendaraan.</li>`;
      return;
    }

    const activeFilter = els.speciesFilter.value;
    els.compositionBar.innerHTML = entries.map(([sp, count]) => {
      const pct = ((count / total) * 100).toFixed(2);
      const cls = VEHICLE_META[sp.toLowerCase()]?.barClass || "comp-seg--mobil";
      return `<div class="comp-seg ${cls}" style="width:${pct}%" title="${escHtml(vehicleDisplay(sp))}: ${count} (${pct}%)"></div>`;
    }).join("");

    const maxVal = Math.max(1, entries[0][1]);
    els.speciesRankList.innerHTML = entries.map(([sp, count]) => {
      const pctAll = ((count / total) * 100).toFixed(1);
      const barPct = Math.max(4, Math.round((count / maxVal) * 100));
      const isSelected = activeFilter === sp;
      const swatch = vehicleSwatchClass(sp);
      const colCss = VEHICLE_META[sp.toLowerCase()]?.barClass || "comp-seg--mobil";
      return `
        <li>
          <button type="button" class="species-rank-btn${isSelected ? " is-active" : ""}" data-filter-sp="${escHtml(sp)}" aria-pressed="${isSelected}">
            <span class="species-name-wrap">
              <span class="swatch-dot ${swatch}" aria-hidden="true"></span>
              <span>${escHtml(vehicleDisplay(sp))}</span>
            </span>
            <span class="species-fig">${count} <span class="species-share">(${pctAll}%)</span></span>
            <span class="rank-bar-track" aria-hidden="true">
              <span class="rank-bar-fill ${colCss}" style="display:block; width:${barPct}%"></span>
            </span>
          </button>
        </li>`;
    }).join("");

    els.speciesRankList.querySelectorAll("[data-filter-sp]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const sp = btn.dataset.filterSp;
        els.speciesFilter.value = els.speciesFilter.value === sp ? "" : sp;
        renderCompositionBreakdown(spMap);
        renderTables();
      });
    });
  }

  function buildTimeBuckets(res) {
    const startSec = Number(res.meta?.start_sec || 0);
    const endSec = Number(res.meta?.end_sec || 60);
    const dur = Math.max(1, endSec - startSec);
    const events = res.crossing_events || [];

    // Use 15s time windows for short clips so beginners see real traffic wave shapes cleanly
    const stepSec = dur <= 120 ? 15 : 60;
    const countBuckets = Math.max(2, Math.ceil(dur / stepSec));
    const buckets = [];
    for (let i = 0; i < countBuckets; i++) {
      const bStart = startSec + i * stepSec;
      const bEnd = Math.min(endSec, bStart + stepSec);
      const label = stepSec < 60 ? fmtMmSs(bStart) : `Menit ${i + 1}`;
      buckets.push({
        label,
        rangeText: `${fmtMmSs(bStart)} sampai ${fmtMmSs(bEnd)}`,
        start: bStart,
        end: bEnd,
        counts: {},
        total: 0,
      });
    }

    for (const ev of events) {
      const sec = parseVideoSec(ev["Waktu Video"]);
      const idx = Math.min(countBuckets - 1, Math.max(0, Math.floor((sec - startSec) / stepSec)));
      const sp = String(ev["Jenis Kendaraan"] || "mobil").toLowerCase();
      buckets[idx].counts[sp] = (buckets[idx].counts[sp] || 0) + 1;
      buckets[idx].total += 1;
    }
    return buckets;
  }

  function renderMinuteTrendSvg(res) {
    const svg = els.minuteChartSvg;
    const buckets = buildTimeBuckets(res);
    const dur = Math.max(1, Number(res.meta?.end_sec || 60) - Number(res.meta?.start_sec || 0));
    if (els.minuteChartTitle) {
      els.minuteChartTitle.textContent = dur <= 120 ? "Arus kendaraan per 15 detik" : "Arus kendaraan per menit";
    }
    const allSpecies = Object.keys(res.kpis?.species_counts || {}).length
      ? Object.keys(res.kpis.species_counts).sort((a, b) => (res.kpis.species_counts[b] || 0) - (res.kpis.species_counts[a] || 0))
      : ["motor", "mobil", "minibus", "bus"];

    state.chartBuckets = buckets;
    state.chartSeriesOrder = allSpecies;
    state.chartActiveIdx = null;

    els.minuteLegend.innerHTML = allSpecies.map((sp) => {
      const muted = state.hiddenSeries.has(sp);
      return `
        <button type="button" class="legend-toggle${muted ? " is-muted" : ""}" data-toggle-series="${escHtml(sp)}" aria-pressed="${!muted}">
          <span class="swatch-dot ${vehicleSwatchClass(sp)}" aria-hidden="true"></span>
          <span>${escHtml(vehicleDisplay(sp))}</span>
        </button>`;
    }).join("");

    els.minuteLegend.querySelectorAll("[data-toggle-series]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const sp = btn.dataset.toggleSeries;
        if (state.hiddenSeries.has(sp)) state.hiddenSeries.delete(sp);
        else if (state.hiddenSeries.size < allSpecies.length - 1) state.hiddenSeries.add(sp);
        renderMinuteTrendSvg(res);
      });
    });

    const visibleSeries = allSpecies.filter(sp => !state.hiddenSeries.has(sp));
    const W = 680;
    const H = 260;
    const padL = 40;
    const padR = 20;
    const padT = 18;
    const padB = 34;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;

    let maxVal = 1;
    for (const b of buckets) {
      for (const sp of visibleSeries) {
        maxVal = Math.max(maxVal, b.counts[sp] || 0);
      }
    }
    const yMax = Math.max(4, Math.ceil(maxVal * 1.15));
    const ticks = 4;
    const ruleCol = cssToken("--color-rule", "#3d4254");
    const mutedCol = cssToken("--color-muted", "#9da3b6");
    const inkCol = cssToken("--color-ink", "#f4f3ef");

    let gridSvg = "";
    for (let i = 0; i <= ticks; i++) {
      const frac = i / ticks;
      const y = (padT + plotH * (1 - frac)).toFixed(1);
      const val = Math.round(yMax * frac);
      gridSvg += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="${ruleCol}" stroke-width="1" />`;
      gridSvg += `<text x="${padL - 8}" y="${Number(y) + 4}" text-anchor="end" fill="${mutedCol}" font-size="11">${val}</text>`;
    }

    const n = buckets.length;
    const xPos = (i) => (n <= 1 ? padL + plotW * 0.5 : padL + (i / (n - 1)) * plotW);
    const yPos = (val) => padT + plotH * (1 - Math.min(1, val / yMax));

    let xLabelsSvg = "";
    for (let i = 0; i < n; i++) {
      const x = xPos(i).toFixed(1);
      xLabelsSvg += `<text x="${x}" y="${H - 10}" text-anchor="middle" fill="${mutedCol}" font-size="11">${escHtml(buckets[i].label)}</text>`;
    }

    let defsSvg = "<defs>";
    let linesSvg = "";
    visibleSeries.forEach((sp, sIdx) => {
      const col = vehicleColor(sp);
      const gradId = `area_${sp}_${sIdx}`;
      if (sIdx === 0) {
        defsSvg += `<linearGradient id="${gradId}" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="${col}" stop-opacity="0.22"/><stop offset="100%" stop-color="${col}" stop-opacity="0"/></linearGradient>`;
      }
      const pts = buckets.map((b, i) => [xPos(i), yPos(b.counts[sp] || 0)]);
      const linePath = pts.map((p, i) => `${i === 0 ? "M" : "L"}${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(" ");
      if (sIdx === 0 && pts.length > 1) {
        const areaPath = `${linePath} L${pts[pts.length - 1][0].toFixed(1)},${(padT + plotH).toFixed(1)} L${pts[0][0].toFixed(1)},${(padT + plotH).toFixed(1)} Z`;
        linesSvg += `<path d="${areaPath}" fill="url(#${gradId})" />`;
      }
      linesSvg += `<path d="${linePath}" fill="none" stroke="${col}" stroke-width="${sIdx === 0 ? 2.5 : 2}" stroke-linejoin="round" stroke-linecap="round" />`;
      for (let i = 0; i < pts.length; i++) {
        linesSvg += `<circle class="svg-pt" data-bi="${i}" cx="${pts[i][0].toFixed(1)}" cy="${pts[i][1].toFixed(1)}" r="${sIdx === 0 ? 4 : 3}" fill="${col}" />`;
      }
    });
    defsSvg += "</defs>";

    let crosshairSvg = `<line id="svgCrosshair" x1="0" y1="${padT}" x2="0" y2="${padT + plotH}" stroke="${inkCol}" stroke-width="1" opacity="0" />`;
    let hitZonesSvg = "";
    const zoneW = n > 1 ? plotW / (n - 1) : plotW;
    for (let i = 0; i < n; i++) {
      const cx = xPos(i);
      const zx = Math.max(padL, cx - zoneW * 0.5).toFixed(1);
      const zw = Math.min(W - padR - Number(zx), zoneW).toFixed(1);
      hitZonesSvg += `<rect data-zone="${i}" x="${zx}" y="${padT}" width="${zw}" height="${plotH}" fill="transparent" style="cursor:pointer" />`;
    }

    svg.innerHTML = defsSvg + gridSvg + xLabelsSvg + crosshairSvg + linesSvg + hitZonesSvg;

    const crosshair = svg.querySelector("#svgCrosshair");
    const updateReadout = (idx) => {
      if (idx == null || !buckets[idx]) {
        if (crosshair) crosshair.setAttribute("opacity", "0");
        const peak = buckets.reduce((best, b) => (b.total > best.total ? b : best), buckets[0] || { rangeText: "-", total: 0 });
        els.minuteReadout.textContent = peak.total > 0
          ? `Puncak arus di ${peak.rangeText} (${peak.total} kendaraan melintas)`
          : "Belum ada kendaraan melewati garis pada rentang waktu ini.";
        return;
      }
      const b = buckets[idx];
      if (crosshair) {
        const cx = xPos(idx).toFixed(1);
        crosshair.setAttribute("x1", cx);
        crosshair.setAttribute("x2", cx);
        crosshair.setAttribute("opacity", "0.45");
      }
      const parts = visibleSeries.map(sp => `${vehicleDisplay(sp)} ${b.counts[sp] || 0}`).join(", ");
      els.minuteReadout.textContent = `${b.rangeText}: total ${b.total} (${parts})`;
    };

    updateReadout(null);
    svg.querySelectorAll("[data-zone]").forEach((zone) => {
      const idx = Number(zone.dataset.zone);
      zone.addEventListener("pointerenter", () => updateReadout(idx));
      zone.addEventListener("click", () => {
        if (els.outputVideo && !els.outputVideo.classList.contains("hidden")) {
          const offset = Math.max(0, buckets[idx].start - Number(res.meta?.start_sec || 0));
          els.outputVideo.currentTime = offset;
        }
        updateReadout(idx);
      });
    });
    svg.addEventListener("pointerleave", () => updateReadout(null));
  }

  function renderEmptyMinuteSvg() {
    const svg = els.minuteChartSvg;
    const ruleCol = cssToken("--color-rule", "#3d4254");
    const mutedCol = cssToken("--color-muted", "#9da3b6");
    let lines = "";
    for (let i = 0; i <= 4; i++) {
      const y = 18 + (208 * i) / 4;
      lines += `<line x1="40" y1="${y}" x2="660" y2="${y}" stroke="${ruleCol}" stroke-width="1" />`;
    }
    svg.innerHTML = lines + `<text x="350" y="128" text-anchor="middle" fill="${mutedCol}" font-size="13">Grafik arus kendaraan per menit tampil setelah proses selesai</text>`;
  }

  function populateSpeciesFilter(res) {
    const sps = Array.from(new Set([
      ...res.crossing_events.map(e => e["Jenis Kendaraan"]),
      ...res.track_summaries.map(t => t["Jenis Kendaraan"]),
    ])).sort();
    els.speciesFilter.innerHTML = `<option value="">Semua jenis</option>`;
    for (const sp of sps) {
      const opt = document.createElement("option");
      opt.value = sp;
      opt.textContent = vehicleDisplay(sp);
      els.speciesFilter.appendChild(opt);
    }
  }

  function motionBadge(status) {
    const s = String(status || "");
    const cls = (s.includes("Berhenti") || s.includes("Macet") || s.includes("Diam"))
      ? "badge-idle"
      : (s.includes("Cepat") || s.includes("Berlari"))
      ? "badge-fast"
      : "badge-walk";
    return `<span class="status-badge ${cls}">${escHtml(s)}</span>`;
  }

  function sortEvents(list) {
    const dir = state.sortDir === "desc" ? -1 : 1;
    return [...list].sort((a, b) => {
      if (state.sortField === "conf") return (Number(a["Confidence"]) - Number(b["Confidence"])) * dir;
      if (state.sortField === "speed") return (Number(a["Kecepatan (px/s)"]) - Number(b["Kecepatan (px/s)"])) * dir;
      return (parseVideoSec(a["Waktu Video"]) - parseVideoSec(b["Waktu Video"])) * dir;
    });
  }

  function renderTables() {
    if (!state.lastResult) return;
    const q = els.searchInput.value.trim().toLowerCase();
    const spF = els.speciesFilter.value;
    const hasFilter = Boolean(q || spF);
    els.btnResetFilters.classList.toggle("hidden", !hasFilter);

    const filteredCrossingsRaw = state.lastResult.crossing_events.filter(ev => {
      if (spF && ev["Jenis Kendaraan"] !== spF) return false;
      if (q && !`${ev["Track ID"]} ${ev["Jenis Kendaraan"]} ${vehicleDisplay(ev["Jenis Kendaraan"])} ${ev["Arah Lintasan"]}`.toLowerCase().includes(q)) return false;
      return true;
    });
    const filteredCrossings = sortEvents(filteredCrossingsRaw);

    const filteredTracks = state.lastResult.track_summaries.filter(t => {
      if (spF && t["Jenis Kendaraan"] !== spF) return false;
      if (q && !`${t["Track ID"]} ${t["Jenis Kendaraan"]} ${vehicleDisplay(t["Jenis Kendaraan"])}`.toLowerCase().includes(q)) return false;
      return true;
    });

    const compRows = state.lastResult.comparison_rows || [];

    els.tabCountCrossings.textContent = String(state.lastResult.crossing_events.length);
    els.tabCountTracks.textContent = String(state.lastResult.track_summaries.length);
    els.tabCountCompare.textContent = String(compRows.length);

    els.tableSeekHint.classList.toggle("hidden", !(state.activeTab === "crossings" && filteredCrossings.length > 0));

    const rowCap = state.showAllRows ? 99999 : 50;
    const visCrossings = filteredCrossings.slice(0, rowCap);
    const visTracks = filteredTracks.slice(0, rowCap);

    els.crossingsBody.innerHTML = visCrossings.length
      ? visCrossings.map(ev => {
        const confPct = Math.min(100, Math.round(Number(ev["Confidence"] || 0) * 100));
        const tid = ev["Track ID"];
        const selCls = state.selectedRowTrackId === tid ? " is-selected" : "";
        return `
        <tr class="is-seekable${selCls}" data-seek-sec="${parseVideoSec(ev["Waktu Video"])}" data-tid="${tid}" tabindex="0">
          <td class="cell-strong mono-num">${escHtml(ev["Waktu Video"])}</td>
          <td class="mono-num">Menit ${escHtml(ev["Menit Ke"])}</td>
          <td class="mono-num">#${escHtml(tid)}</td>
          <td>
            <span class="veh-pill">
              <span class="swatch-dot ${vehicleSwatchClass(ev["Jenis Kendaraan"])}" aria-hidden="true"></span>
              <span>${escHtml(vehicleDisplay(ev["Jenis Kendaraan"]))}</span>
            </span>
          </td>
          <td>
            <span class="conf-meter">
              <span class="conf-track" aria-hidden="true"><span class="conf-fill" style="display:block; width:${confPct}%"></span></span>
              <span class="mono-num">${confPct}%</span>
            </span>
          </td>
          <td>${escHtml(ev["Arah Lintasan"])}</td>
          <td class="mono-num">${escHtml(ev["Kecepatan (px/s)"])} px/s</td>
          <td>${motionBadge(ev["Status Gerak"])}</td>
        </tr>`;
      }).join("")
      : `<tr><td colspan="8" class="empty-state">Tidak ada riwayat kendaraan melintas yang cocok dengan filter ini.</td></tr>`;

    els.tracksBody.innerHTML = visTracks.length
      ? visTracks.map(t => {
        const confPct = Math.min(100, Math.round(Number(t["Avg Confidence"] || 0) * 100));
        return `
        <tr>
          <td class="cell-strong mono-num">#${escHtml(t["Track ID"])}</td>
          <td>
            <span class="veh-pill">
              <span class="swatch-dot ${vehicleSwatchClass(t["Jenis Kendaraan"])}" aria-hidden="true"></span>
              <span>${escHtml(vehicleDisplay(t["Jenis Kendaraan"]))}</span>
            </span>
          </td>
          <td>
            <span class="conf-meter">
              <span class="conf-track" aria-hidden="true"><span class="conf-fill" style="display:block; width:${confPct}%"></span></span>
              <span class="mono-num">${confPct}%</span>
            </span>
          </td>
          <td class="mono-num">${escHtml(t["Durasi Terlihat (s)"])} s</td>
          <td class="mono-num">${escHtml(t["Jarak Tempuh (px)"])} px</td>
          <td class="mono-num">${escHtml(t["Kecepatan Rata-rata (px/s)"])} px/s</td>
          <td>${motionBadge(t["Status Gerak"])}</td>
          <td>${escHtml(t["Melintas Garis"])}</td>
        </tr>`;
      }).join("")
      : `<tr><td colspan="8" class="empty-state">Tidak ada rekaman pelacakan individu yang cocok dengan filter ini.</td></tr>`;

    els.compareBody.innerHTML = compRows.length
      ? compRows.map(c => `
        <tr>
          <td class="cell-strong">${escHtml(c["Model"])}</td>
          <td><span class="status-badge badge-idle">${escHtml(c["Mode"])}</span></td>
          <td>${escHtml(c["Tahap"] || "-")}</td>
          <td class="mono-num">${escHtml(c["Rentang (s)"])} dtk</td>
          <td class="mono-num cell-strong">${escHtml(c["Total Melintas"])}</td>
          <td class="mono-num">${escHtml(c["ID Unik"])}</td>
          <td class="mono-num">${escHtml(c["Avg Confidence"])}</td>
          <td class="mono-num">${escHtml(c["FPS Proses"])} FPS</td>
          <td>${escHtml(c["Jenis Terdeteksi"])}</td>
        </tr>`).join("")
      : `<tr><td colspan="9" class="empty-state">Belum ada riwayat perbandingan antar model.</td></tr>`;

    const activeTotal = state.activeTab === "crossings"
      ? filteredCrossings.length
      : state.activeTab === "tracks"
      ? filteredTracks.length
      : compRows.length;
    const shown = state.activeTab === "compare" ? compRows.length : Math.min(rowCap, activeTotal);
    els.tablePaginationNote.textContent = activeTotal > 0
      ? `Menampilkan ${shown} dari ${activeTotal} baris`
      : "Belum ada data cocok";
    const needExpandBtn = state.activeTab !== "compare" && activeTotal > 50;
    els.btnToggleAllRows.classList.toggle("hidden", !needExpandBtn);
    if (needExpandBtn) {
      els.btnToggleAllRows.textContent = state.showAllRows ? "Ringkas jadi 50 baris" : `Tampilkan semua (${activeTotal})`;
    }

    els.crossingsBody.querySelectorAll("tr.is-seekable").forEach((tr) => {
      const seekHandler = () => {
        const sec = Number(tr.dataset.seekSec || 0);
        const start = Number(state.lastResult?.meta?.start_sec || 0);
        state.selectedRowTrackId = Number(tr.dataset.tid);
        els.crossingsBody.querySelectorAll("tr.is-selected").forEach(r => r.classList.remove("is-selected"));
        tr.classList.add("is-selected");
        if (els.outputVideo && !els.outputVideo.classList.contains("hidden")) {
          els.outputVideo.currentTime = Math.max(0, sec - start - 0.4);
          els.outputVideo.play().catch(() => {});
        }
      };
      tr.addEventListener("click", seekHandler);
      tr.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          seekHandler();
        }
      });
    });

    if (state.lastResult) {
      const k = state.lastResult.kpis;
      const spDisplayMap = Object.keys(k.species_counts || {}).length ? k.species_counts : (k.all_tracked_species || {});
      renderCompositionBreakdown(spDisplayMap);
    }
  }

  function syncStageSelection(stage) {
    els.analysisStage.value = stage;
    document.querySelectorAll(".stage-pill").forEach(b => b.classList.toggle("active", b.dataset.stage === stage));
    els.stageExplainer.textContent = STAGE_EXPLAINERS[stage] || STAGE_EXPLAINERS.tahap8;
    const isAuto = stage === "tahap8";
    els.modeRecommended.classList.toggle("active", isAuto);
    els.modeLearning.classList.toggle("active", !isAuto);
  }

  // Event bindings
  els.videoSelect.addEventListener("change", onVideoChanged);
  els.startSec.addEventListener("input", syncDurationPresetButtons);
  els.endSec.addEventListener("input", syncDurationPresetButtons);
  document.querySelectorAll("[data-duration]").forEach((btn) => {
    btn.addEventListener("click", () => applyDurationPreset(btn.dataset.duration));
  });

  els.modeRecommended.addEventListener("click", () => {
    els.useKnn.checked = true;
    syncStageSelection("tahap8");
  });
  els.modeLearning.addEventListener("click", () => {
    syncStageSelection(els.analysisStage.value === "tahap8" ? "tahap2" : els.analysisStage.value);
    document.getElementById("t2StagesPanel").scrollIntoView({ behavior: "smooth", block: "nearest" });
  });

  els.btnRefreshFrame.addEventListener("click", loadPreviewFrame);
  els.analysisStage.addEventListener("change", () => syncStageSelection(els.analysisStage.value));
  document.querySelectorAll(".stage-pill").forEach(el => {
    el.addEventListener("click", () => syncStageSelection(el.dataset.stage));
  });
  els.modelMode.addEventListener("change", () => syncModelOptions());
  els.confSlider.addEventListener("input", () => {
    els.confVal.textContent = Number(els.confSlider.value).toFixed(2);
  });
  els.btnLineVertical.addEventListener("click", () => {
    state.line = { x1: 0.50, y1: 0.08, x2: 0.50, y2: 0.92 };
    showMode("setup");
    drawCanvas();
  });
  els.btnLineHorizontal.addEventListener("click", () => {
    state.line = { x1: 0.18, y1: 0.79, x2: 0.72, y2: 0.64 };
    showMode("setup");
    drawCanvas();
  });

  els.videoUploadInput.addEventListener("change", async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setStatus("running", "Mengunggah video");
    const fd = new FormData();
    fd.append("file", file);
    const res = await fetch("/api/upload-video", { method: "POST", body: fd });
    const data = await res.json();
    setStatus("done", "Siap digunakan");
    if (!res.ok) {
      setStatus("error", "Unggah gagal");
      els.viewportMeta.textContent = data.detail || "Gagal mengunggah file video.";
      return;
    }
    await loadVideos(data.id);
  });

  els.modelUploadInput.addEventListener("change", async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setStatus("running", "Mengunggah model");
    const fd = new FormData();
    fd.append("file", file);
    const res = await fetch("/api/upload-model", { method: "POST", body: fd });
    const data = await res.json();
    setStatus("done", "Siap digunakan");
    if (!res.ok) {
      setStatus("error", "Unggah model gagal");
      els.viewportMeta.textContent = data.detail || "Gagal mengunggah file model .pt.";
      return;
    }
    els.modelMode.value = "custom";
    await loadModels(data.name);
  });

  els.btnStart.addEventListener("click", startJob);
  els.btnStop.addEventListener("click", async () => {
    if (!state.currentJobId) return;
    await fetch(`/api/jobs/${state.currentJobId}/stop`, { method: "POST" });
  });

  els.searchInput.addEventListener("input", () => {
    state.showAllRows = false;
    renderTables();
  });
  els.speciesFilter.addEventListener("change", () => {
    state.showAllRows = false;
    renderTables();
  });
  els.btnResetFilters.addEventListener("click", () => {
    els.searchInput.value = "";
    els.speciesFilter.value = "";
    state.showAllRows = false;
    renderTables();
  });
  els.btnResetCompare.addEventListener("click", async () => {
    await fetch("/api/comparison/reset", { method: "POST" });
    if (state.lastResult) {
      state.lastResult.comparison_rows = [];
      renderTables();
    }
  });
  els.btnToggleAllRows.addEventListener("click", () => {
    state.showAllRows = !state.showAllRows;
    renderTables();
  });

  document.querySelectorAll(".sort-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const f = btn.dataset.sort;
      if (state.sortField === f) {
        state.sortDir = state.sortDir === "asc" ? "desc" : "asc";
      } else {
        state.sortField = f;
        state.sortDir = f === "time" ? "asc" : "desc";
      }
      document.querySelectorAll(".sort-btn").forEach(b => b.classList.toggle("is-sorted", b.dataset.sort === state.sortField));
      renderTables();
    });
  });

  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach(b => {
        const isOn = b === btn;
        b.classList.toggle("active", isOn);
        b.setAttribute("aria-selected", String(isOn));
      });
      const tab = btn.dataset.tab;
      state.activeTab = tab;
      state.showAllRows = false;
      document.getElementById("tabCrossings").classList.toggle("hidden", tab !== "crossings");
      document.getElementById("tabTracks").classList.toggle("hidden", tab !== "tracks");
      document.getElementById("tabCompare").classList.toggle("hidden", tab !== "compare");
      els.btnResetCompare.classList.toggle("hidden", tab !== "compare");
      renderTables();
    });
  });

  els.confVal.textContent = Number(els.confSlider.value).toFixed(2);
  renderEmptyMinuteSvg();
  syncStageSelection("tahap8");
  initSystem();
  loadVideos();
  loadModels();
})();
