"use strict";

(() => {
  const get = name => document.querySelector(`#video-subs-${name}`);
  const base = "/api/video-subtitles";
  const storageKey = "giong-nha-video-subtitles-job";
  const path = get("path"), player = get("video"), image = get("image"), box = get("frame"), canvas = get("canvas");
  const selection = get("roi"), select = get("select"), time = get("time"), drop = get("drop");
  const preview = get("preview"), run = get("run"), pauseButton = get("pause"), resume = get("resume");
  const progress = get("progress");
  const outlined = get("outlined"), detailed = get("detailed");
  const follow = get("follow"), scanImage = get("scan-image");
  const integer = new Intl.NumberFormat("vi-VN");
  const decimal = new Intl.NumberFormat("vi-VN", {maximumFractionDigits: 2});
  const percent = new Intl.NumberFormat("vi-VN", {style: "percent", maximumFractionDigits: 1});
  const videoExtensions = /\.(?:mp4|m4v|mov|webm|mkv|avi|ts|mts|m2ts|mpg|mpeg|flv|wmv|3gp|ogv)$/i;
  const selectionHint = "Tua đến đoạn có chữ, rồi khoanh sát chiều cao dòng phụ đề.";
  let source = null, playerUrl = null, previewUrl = null, uploadRequest = null;
  let roi = null, origin = null, pointer = null, drawing = false, previewing = false, opening = false;
  let watchTimer, jobId = localStorage.getItem(storageKey), running = false, submitting = false;
  let currentJob = null, shownFrame = null, scanImageUrl = null, frameRequest = null;
  const followKey = "giong-nha-video-subtitles-follow";
  follow.checked = localStorage.getItem(followKey) !== "off";

  follow.addEventListener("change", () => {
    localStorage.setItem(followKey, follow.checked ? "on" : "off");
    if (follow.checked && currentJob) followScan(currentJob);
    else hideScanFrame();
  });

  function syncOcrOptions() {
    detailed.disabled = outlined.checked;
  }

  outlined.addEventListener("change", syncOcrOptions);
  syncOcrOptions();

  function syncRun() {
    const busy = submitting || previewing || opening;
    run.disabled = !source || !validRegion() || busy || running || drawing;
    get("pick").disabled = get("open").disabled = get("clear").disabled = busy;
    path.readOnly = busy;
    preview.disabled = busy;
    select.disabled = box.hidden || busy;
  }

  function validRegion() {
    return roi && roi[2] - roi[0] >= 0.025 && roi[3] - roi[1] >= 0.01;
  }

  function drawingMode(enabled) {
    drawing = enabled;
    if (enabled) player.pause();
    player.controls = !enabled;
    canvas.hidden = !enabled;
    select.setAttribute("aria-pressed", String(enabled));
    select.textContent = enabled ? "Quay lại xem video" : "Khoanh vùng phụ đề";
    syncRun();
  }

  function placeRegion(element, region) {
    element.hidden = !region;
    if (region) {
      const [x1, y1, x2, y2] = region;
      Object.assign(element.style, {
        left: `${x1 * 100}%`, top: `${y1 * 100}%`,
        width: `${(x2 - x1) * 100}%`, height: `${(y2 - y1) * 100}%`,
      });
    }
  }

  function draw() {
    placeRegion(selection, roi);
    get("reset").hidden = !roi;
    syncRun();
  }

  function point(event) {
    const rect = canvas.getBoundingClientRect();
    const clamp = value => Math.max(0, Math.min(1, value));
    return [clamp((event.clientX - rect.left) / rect.width), clamp((event.clientY - rect.top) / rect.height)];
  }

  function move(event) {
    if (event.pointerId !== pointer) return;
    const [x, y] = point(event);
    roi = [Math.min(x, origin[0]), Math.min(y, origin[1]), Math.max(x, origin[0]), Math.max(y, origin[1])];
    draw();
  }

  canvas.addEventListener("pointerdown", event => {
    if (pointer !== null || event.button !== 0) return;
    pointer = event.pointerId;
    origin = point(event);
    canvas.setPointerCapture(pointer);
    move(event);
  });
  canvas.addEventListener("pointermove", move);
  canvas.addEventListener("pointerup", event => {
    if (event.pointerId !== pointer) return;
    move(event);
    pointer = null;
    if (validRegion()) {
      get("selection").textContent = "Đã chọn vùng phụ đề. Bạn có thể tua tiếp để kiểm tra vùng.";
      drawingMode(false);
    } else {
      get("selection").textContent = "Vùng chọn quá nhỏ. Hãy kéo lại.";
    }
  });
  canvas.addEventListener("pointercancel", () => {
    pointer = null;
    roi = null;
    draw();
  });

  function resetRegion() {
    roi = null;
    get("selection").textContent = selectionHint;
    draw();
  }

  get("reset").addEventListener("click", resetRegion);
  select.addEventListener("click", () => {
    drawingMode(!drawing);
    if (drawing) get("selection").textContent = "Kéo khoanh đủ chiều ngang mà chữ có thể chiếm.";
  });

  function clock(ms) {
    const seconds = Math.max(0, Math.floor(ms / 1000));
    return [Math.floor(seconds / 3600), Math.floor(seconds / 60) % 60, seconds % 60]
      .map(value => String(value).padStart(2, "0")).join(":");
  }

  function controls(playable) {
    for (const name of ["back", "forward", "seek"]) get(name).hidden = !playable;
    preview.hidden = playable;
  }

  function playbackMessage(message = "") {
    const status = get("playback-status");
    status.textContent = message;
    status.hidden = !message;
  }

  function clearSource() {
    const staged = source?.uploadId;
    source = null;
    player.pause();
    player.removeAttribute("src");
    player.load();
    image.removeAttribute("src");
    if (playerUrl) URL.revokeObjectURL(playerUrl);
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    playerUrl = previewUrl = null;
    get("editor").hidden = player.hidden = image.hidden = box.hidden = true;
    get("file").value = "";
    time.value = clock(0);
    drawingMode(false);
    resetRegion();
    playbackMessage();
    if (staged) fetch(`${base}/uploads/${staged}`, {method: "DELETE"}).catch(() => {});
  }

  function showSource(next, label) {
    clearSource();
    source = next;
    get("name").textContent = label;
    get("source-note").hidden = !next.file;
    get("editor").hidden = false;
    controls(false);
    syncRun();
  }

  function loadFile(file) {
    if (!file || submitting || previewing || opening) return;
    if (!videoExtensions.test(file.name) || !file.size) {
      toast("Hãy chọn một file video có dữ liệu.", true);
      return;
    }
    showSource({file}, file.name);
    path.value = "";
    playerUrl = URL.createObjectURL(file);
    player.src = playerUrl;
    playbackMessage("Đang mở video…");
  }

  async function openPath() {
    const value = path.value.trim();
    if (!value || submitting || previewing || opening) return;
    const label = value.replace(/^"|"$/g, "").split(/[\\/]/).pop();
    showSource({path: value}, label);
    opening = true;
    syncRun();
    playbackMessage("Đang mở video…");
    try {
      const media = await post(`${base}/media`, {path: value});
      player.src = media.url;
    } catch (error) {
      playbackMessage(`${error.message} Bạn có thể xem ảnh tại một mốc thời gian.`);
    } finally {
      opening = false;
      syncRun();
    }
  }

  get("pick").addEventListener("click", () => get("file").click());
  get("file").addEventListener("change", event => loadFile(event.target.files[0]));
  get("clear").addEventListener("click", () => {
    clearSource();
    path.value = "";
  });
  get("open").addEventListener("click", openPath);
  path.addEventListener("keydown", event => {
    if (event.key === "Enter") {
      event.preventDefault();
      openPath();
    }
  });

  function isFileDrag(event) {
    return Array.from(event.dataTransfer?.types || []).includes("Files");
  }

  for (const name of ["dragenter", "dragover"]) {
    drop.addEventListener(name, event => {
      if (!isFileDrag(event)) return;
      event.preventDefault();
      drop.classList.add("drag-over");
      event.dataTransfer.dropEffect = "copy";
    });
  }
  drop.addEventListener("dragleave", event => {
    if (!event.relatedTarget || !drop.contains(event.relatedTarget)) drop.classList.remove("drag-over");
  });
  drop.addEventListener("drop", event => {
    event.preventDefault();
    drop.classList.remove("drag-over");
    const files = event.dataTransfer.files;
    if (files.length > 1) toast("Mỗi lượt chỉ chọn một video.", true);
    else loadFile(files[0]);
  });
  for (const name of ["dragover", "drop"]) {
    document.addEventListener(name, event => {
      if (location.hash === "#video-subs" && isFileDrag(event)) event.preventDefault();
    });
  }

  player.addEventListener("loadedmetadata", () => {
    if (!source) return;
    player.hidden = box.hidden = false;
    controls(true);
    playbackMessage();
    syncRun();
  });

  player.addEventListener("error", () => {
    if (!source || !player.hasAttribute("src")) return;
    player.hidden = true;
    box.hidden = image.hidden;
    controls(false);
    playbackMessage("Trình duyệt chưa phát được định dạng này. Nhập mốc rồi bấm Xem ảnh tại mốc để khoanh vùng.");
    syncRun();
  });

  window.addEventListener("hashchange", () => {
    if (location.hash !== "#video-subs") {
      player.pause();
      hideScanFrame();
    } else if (currentJob) {
      followScan(currentJob);
    }
  });

  player.addEventListener("timeupdate", () => {
    if (document.activeElement !== time) time.value = clock(player.currentTime * 1000);
  });

  function getTime() {
    const text = time.value.trim().replace(",", ".");
    if (/^(?:\d+:){0,2}\d+(?:\.\d+)?$/.test(text)) {
      const parts = text.split(":").map(Number);
      if (parts.slice(1).every(part => part < 60)) {
        const seconds = parts.reduce((total, part) => total * 60 + part, 0);
        if (seconds <= 1000000) return seconds;
      }
    }
    toast("Nhập số giây hoặc mốc giờ:phút:giây, ví dụ 01:23:45.", true);
    time.focus();
    return null;
  }

  function seekTo(seconds) {
    if (player.hidden || !Number.isFinite(player.duration) || seconds === null) return;
    player.currentTime = Math.max(0, Math.min(player.duration, seconds));
    time.value = clock(player.currentTime * 1000);
  }

  get("back").addEventListener("click", () => seekTo(player.currentTime - 5));
  get("forward").addEventListener("click", () => seekTo(player.currentTime + 5));
  get("seek").addEventListener("click", () => seekTo(getTime()));
  time.addEventListener("keydown", event => {
    if (event.key === "Enter") {
      event.preventDefault();
      if (player.hidden) preview.click();
      else seekTo(getTime());
    }
  });

  async function sourcePayload() {
    if (source.path) return {path: source.path};
    if (source.uploadId) return {upload_id: source.uploadId};
    const panel = get("upload"), meter = get("upload-progress"), status = get("upload-status");
    panel.hidden = false;
    meter.value = 0;
    status.textContent = "Đang chép video vào tool";
    try {
      source.uploadId = await new Promise((resolve, reject) => {
        const request = uploadRequest = new XMLHttpRequest();
        request.open("POST", `${base}/uploads`);
        request.setRequestHeader("X-Video-Name", encodeURIComponent(source.file.name));
        request.setRequestHeader("Content-Type", "application/octet-stream");
        request.upload.onprogress = event => {
          const fraction = Math.min(1, event.loaded / source.file.size);
          meter.value = fraction;
          status.textContent = fraction < 1
            ? `Đang chép video vào tool · ${Math.floor(fraction * 100)}%` : "Đang kiểm tra video…";
        };
        request.responseType = "json";
        request.onload = () => {
          if (request.status === 201 && request.response?.upload_id) resolve(request.response.upload_id);
          else reject(new Error(request.response?.detail || "Không chép được video."));
        };
        request.onerror = () => reject(new Error("Mất kết nối với tool khi đang chép video."));
        request.onabort = () => reject(new DOMException("Đã hủy chép video.", "AbortError"));
        request.send(source.file);
      });
      return {upload_id: source.uploadId};
    } finally {
      uploadRequest = null;
      panel.hidden = true;
    }
  }

  get("upload-cancel").addEventListener("click", () => uploadRequest?.abort());
  preview.addEventListener("click", async () => {
    const seconds = getTime();
    if (seconds === null || !source || preview.disabled) return;
    previewing = true;
    syncRun();
    try {
      const response = await fetch(`${base}/preview`, {
        method: "POST", headers: {"Content-Type": "application/json"},
        body: JSON.stringify({...await sourcePayload(), seconds}),
      });
      if (!response.ok) {
        const error = await response.json();
        throw new Error(typeof error.detail === "string" ? error.detail : "Đường dẫn hoặc thời điểm chưa hợp lệ.");
      }
      const nextUrl = URL.createObjectURL(await response.blob());
      if (previewUrl) URL.revokeObjectURL(previewUrl);
      image.src = previewUrl = nextUrl;
      await image.decode();
      image.hidden = box.hidden = false;
      get("selection").textContent = "Kéo trên ảnh để khoanh vùng phụ đề.";
      drawingMode(true);
    } catch (error) {
      if (error.name !== "AbortError") toast(error.message, true);
    } finally {
      previewing = false;
      syncRun();
    }
  });

  function hideScanFrame() {
    frameRequest?.abort();
    frameRequest = null;
    get("monitor").hidden = get("scan-picture").hidden = true;
    scanImage.removeAttribute("src");
    if (scanImageUrl) URL.revokeObjectURL(scanImageUrl);
    scanImageUrl = shownFrame = null;
  }

  function frameClock(ms) {
    return `${clock(ms)}.${String(Math.round(ms) % 1000).padStart(3, "0")}`;
  }

  async function followScan(job) {
    if (!follow.checked || location.hash !== "#video-subs") return;
    get("monitor").hidden = false;
    const caption = get("scan-time");
    if (job.frame_ms == null) {
      caption.textContent = job.status === "running" ? "Đang đợi khung hình…" : "Chưa có khung hình để hiển thị.";
      return;
    }
    if (frameRequest || (shownFrame !== null && job.frame_ms <= shownFrame)) return;
    const request = new AbortController();
    frameRequest = request;
    try {
      const response = await fetch(`${base}/jobs/${job.id}/frame`, {signal: request.signal});
      if (!response.ok) throw new Error("Chưa lấy được khung hình tại mốc quét.");
      const blob = await response.blob();
      if (request.signal.aborted || currentJob?.id !== job.id) return;
      const at = response.headers.get("X-Frame-Ms");
      shownFrame = at === null ? job.frame_ms : Number(at);
      const nextUrl = URL.createObjectURL(blob);
      scanImage.src = nextUrl;
      if (scanImageUrl) URL.revokeObjectURL(scanImageUrl);
      scanImageUrl = nextUrl;
      placeRegion(get("scan-roi"), job.preview_roi);
      get("scan-picture").hidden = false;
      caption.textContent = `Khung hình tại ${frameClock(shownFrame)}`;
    } catch (error) {
      if (error.name !== "AbortError") caption.textContent = error.message;
    } finally {
      if (frameRequest === request) frameRequest = null;
      if (currentJob?.id === job.id && currentJob.frame_ms > job.frame_ms && currentJob.frame_ms > shownFrame) {
        followScan(currentJob);
      }
    }
  }

  function show(job) {
    if (currentJob?.id !== job.id || (shownFrame !== null && job.frame_ms < shownFrame && job.status === "failed")) {
      hideScanFrame();
    }
    currentJob = job;
    running = job.status === "running";
    syncRun();
    get("job").hidden = false;
    const captions = {running: "Đang quét", paused: "Đã tạm dừng", failed: "Gặp lỗi", done: "Đã hoàn tất"};
    const phases = {opening: "Đang mở video và chuẩn bị OCR", pausing: "Đang tạm dừng"};
    const caption = phases[job.phase] || captions[job.status];
    const status = `${job.file} · ${caption}${job.error ? ` · ${job.error}` : ""}`;
    if (get("status").textContent !== status) get("status").textContent = status;
    const timeline = job.duration_ms ? ` / ${clock(job.duration_ms)}` : "";
    const end = job.status === "done" ? (job.duration_ms || job.cursor_ms) : job.cursor_ms;
    get("percent").textContent = job.status === "done" ? "100%" : job.duration_ms
      ? percent.format(Math.max(0, Math.min(1, end / job.duration_ms))) : "—";
    get("position").textContent = `${clock(end)}${timeline}`;
    get("elapsed").textContent = job.elapsed_ms == null ? "—" : clock(job.elapsed_ms);
    get("eta").textContent = job.eta_ms == null ? "—" : clock(job.eta_ms);
    get("speed").textContent = job.speed ? `${decimal.format(job.speed)}×` : "—";
    get("frames").textContent = job.frames_scanned == null ? "—" : integer.format(job.frames_scanned);
    get("frame-label").textContent = job.scan_from_ms ? "Khung hình từ mốc lưu" : "Khung hình đã quét";
    get("ocr-count").textContent = integer.format(job.ocr_calls);
    get("cue-count").textContent = integer.format(job.count);
    get("current-text").textContent = job.current_text || "";
    get("current-text").hidden = !job.current_text;
    progress.max = Math.max(1, job.duration_ms);
    if (job.status === "done") progress.value = progress.max;
    else if (job.duration_ms) progress.value = Math.max(0, job.cursor_ms);
    else progress.removeAttribute("value");
    pauseButton.hidden = !running;
    if (!running) pauseButton.disabled = false;
    resume.hidden = !["paused", "failed"].includes(job.status);
    const download = get("download"), review = get("review");
    download.hidden = job.status !== "done";
    review.hidden = download.hidden || !job.review_count;
    download.href = `${base}/jobs/${job.id}/srt`;
    review.href = `${download.href}?review=true`;
    review.textContent = `Tải ${job.review_count} câu cần kiểm tra`;
    followScan(job);
  }

  async function watch(id) {
    try {
      const job = await api(`${base}/jobs/${id}`);
      if (id !== jobId) return;
      show(job);
      if (running) watchTimer = setTimeout(() => watch(id), location.hash === "#video-subs" ? 1000 : 2500);
    } catch (error) {
      if (id !== jobId) return;
      get("job").hidden = false;
      get("status").textContent = error.message;
      watchTimer = setTimeout(() => watch(id), 4000);
    }
  }

  function observe(job) {
    clearTimeout(watchTimer);
    jobId = job.id;
    localStorage.setItem(storageKey, jobId);
    show(job);
    if (running) watchTimer = setTimeout(() => watch(jobId), 1000);
  }

  get("form").addEventListener("submit", async event => {
    event.preventDefault();
    if (run.disabled) return;
    submitting = true;
    syncRun();
    try {
      const result = await post(`${base}/jobs`, {
        ...await sourcePayload(), roi, displayed_roi: true, bright_text: get("bright").checked,
        detailed_ocr: !outlined.checked && detailed.checked,
        outlined_ocr: outlined.checked,
        ignore: get("ignore").value.split(/\r?\n/).map(line => line.trim()).filter(Boolean),
      });
      source.uploadId = null;
      observe(result);
      get("job").scrollIntoView({block: "start"});
    } catch (error) {
      if (error.name !== "AbortError") toast(error.message, true);
    } finally {
      submitting = false;
      syncRun();
    }
  });

  resume.addEventListener("click", async () => {
    resume.disabled = true;
    try {
      observe(await post(`${base}/jobs/${jobId}/resume`, {}));
    } catch (error) {
      toast(error.message, true);
    } finally {
      resume.disabled = false;
    }
  });

  pauseButton.addEventListener("click", async () => {
    pauseButton.disabled = true;
    try {
      await post(`${base}/jobs/${jobId}/pause`, {});
    } catch (error) {
      pauseButton.disabled = false;
      toast(error.message, true);
    }
  });

  if (jobId) watch(jobId);
})();
