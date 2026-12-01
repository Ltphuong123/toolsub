"use strict";

(() => {
  const find = (selector) => document.querySelector(selector);
  if (!find("#page-srt")) return;

  const storageKey = "giong-nha-srt-settings", runKey = "giong-nha-srt-run";
  const editableSettings = ["voice_id", "speed", "nano_concurrency", "audio_format", "output_directory"];
  const names = {pending: "Đang chờ", waiting: "Đang chờ", queued: "Đang chờ", running: "Đang xử lý", completed: "Hoàn tất", failed: "Lỗi", cancelled: "Đã hủy", cancelling: "Đang dừng"};
  const modeNames = {fast: "Nhanh", balanced: "Cân bằng", faithful: "Ưu tiên giống mẫu"};
  const nanoConcurrency = (value) => [2, 3, 4].includes(Number(value)) ? Number(value) : 2;
  function backendLabel(backend, concurrency) {
    if (backend === "nano") return `Nano-vLLM · ${nanoConcurrency(concurrency)} câu song song`;
    return backend === "pytorch" ? "PyTorch + CUDA Graph" : backend;
  }
  let files = [], voiceRows = [], config = null, run = null;
  let loaded = false, loading = false, uploading = false, starting = false, cancelling = false;
  let pollTimer = null, pollInFlight = false, historySignature = "", voiceLoadVersion = 0;
  let preparationTimer = null, prepareTimer = null, preparationInFlight = false, prepareVersion = 0;

  function readSaved(key, fallback = null) {
    try { return JSON.parse(localStorage.getItem(key)) ?? fallback; } catch { return fallback; }
  }
  function remember(key, value) {
    try { value === null ? localStorage.removeItem(key) : localStorage.setItem(key, JSON.stringify(value)); } catch { /* A browser may block persistent storage. */ }
  }
  const fixed = (value, digits = 2) => Number.isFinite(Number(value)) ? Number(value).toFixed(digits) : "0.00";
  const seconds = (value) => `${fixed(value)} giây`;
  const searchable = value => String(value || "").toLocaleLowerCase("vi").normalize("NFD").replace(/[\u0300-\u036f]/g, "").replace(/đ/g, "d");
  function clock(value) {
    const total = Math.max(0, Math.floor(Number(value) || 0));
    return total >= 3600 ? `${Math.floor(total / 3600)}:${String(Math.floor(total / 60) % 60).padStart(2, "0")}:${String(total % 60).padStart(2, "0")}` : `${Math.floor(total / 60)}:${String(total % 60).padStart(2, "0")}`;
  }
  function node(tag, className, text) {
    const element = document.createElement(tag);
    if (className) element.className = className;
    if (text !== undefined && text !== null) element.textContent = String(text);
    return element;
  }
  function icon(name) {
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    const use = document.createElementNS(svg.namespaceURI, "use");
    use.setAttribute("href", `#icon-${name}`);
    svg.setAttribute("aria-hidden", "true"); svg.append(use);
    return svg;
  }
  function localUrl(value) {
    try {
      const url = new URL(value, location.href);
      return value && url.origin === location.origin && ["http:", "https:"].includes(url.protocol) ? url.href : "";
    } catch { return ""; }
  }
  async function request(path, options = {}) {
    let response;
    try { response = await fetch(path, options); }
    catch { throw new Error("Mất kết nối với tool. Hãy kiểm tra ứng dụng đang chạy rồi thử lại."); }
    const result = await response.json().catch(() => ({}));
    if (!response.ok) {
      let detail = result.detail || result.message;
      if (Array.isArray(detail)) detail = detail.map(item => item.msg || item.message || "Thông tin chưa hợp lệ").join("; ");
      const error = new Error(typeof detail === "string" ? detail : "Có lỗi xảy ra. Hãy thử lại.");
      error.status = response.status;
      throw error;
    }
    return result;
  }
  const post = (path, data = {}) => request(path, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(data)});
  function feedback(message = "", isError = true) {
    const target = find("#srt-error");
    target.textContent = message; target.hidden = !message;
    target.classList.toggle("srt-error", isError);
  }
  function notify(message, isError = false) {
    if (typeof window.toast === "function") window.toast(message, isError);
    else feedback(message, isError);
  }
  function isActive(value = run) { return value && ["queued", "running", "cancelling"].includes(value.status); }
  function retryable(file) { return ["pending", "waiting", "queued", "failed", "cancelled"].includes(file.status || "pending"); }
  function selectedFiles() { return files.filter(retryable); }
  function savedSettings() {
    const saved = readSaved(storageKey, {});
    return Object.fromEntries(editableSettings
      .filter(key => Object.hasOwn(saved, key))
      .map(key => [key, saved[key]]));
  }
  function formSettings() {
    return {
      voice_id: find("#srt-voice").value,
      speed: find("#srt-speed").value,
      nano_concurrency: nanoConcurrency(find("#srt-nano-concurrency").value),
      audio_format: find("#srt-format").value,
      output_directory: find("#srt-output-directory").value,
    };
  }
  function saveSettings(settings = formSettings()) {
    remember(storageKey, settings);
  }
  function showEngineHints() {
    const concurrency = nanoConcurrency(find("#srt-nano-concurrency").value);
    find("#srt-synthesis-hint").textContent = `Sinh liên tục tối đa ${concurrency} câu song song, nhận câu mới khi có chỗ trống. Nano được chuẩn bị trong nền và giữ giữa các lượt. Đổi giọng dùng lại mô hình.${concurrency > 2 ? " Mức 3–4 cần thêm bộ nhớ xử lý; so sánh Toàn lượt để chọn mức nhanh hơn cho phụ đề của bạn." : ""}`;
    if (config?.backend_ready === false) find("#srt-synthesis-hint").textContent = "Chưa có Nano-vLLM trên backend cục bộ. Chạy install-nano-vllm.ps1 rồi mở lại trang.";
    const hint = find("#srt-engine-hint");
    const unavailable = config?.speed_engine_ready === false;
    if (unavailable || config?.backend_ready === false) find(".srt-advanced").open = true;
    hint.hidden = !config;
    hint.classList.toggle("srt-engine-unavailable", Boolean(unavailable));
    if (config?.speed_engine_ready === false) {
      hint.textContent = "Thiếu bộ căn tốc độ Rubber Band R3 để tạo SRT. Chạy install-rubberband.ps1 trong thư mục dự án rồi khởi động lại tool.";
    } else {
      hint.textContent = "Tool tự chọn cách giữ sắc giọng khi tăng tốc và căn câu theo mốc SRT. Câu vừa khung ở 1× giữ nguyên nhịp đọc.";
    }
  }
  function updateControls() {
    const active = Boolean(isActive()), locked = active || starting;
    for (const selector of ["#srt-voice", "#srt-speed", "#srt-nano-concurrency", "#srt-format", "#srt-output-directory"]) find(selector).disabled = locked;
    find("#srt-add-files").disabled = locked || uploading;
    find("#srt-upload").disabled = locked || uploading;
    find("#srt-dropzone").classList.toggle("is-disabled", locked || uploading);
    const backendUnavailable = config?.backend_ready === false;
    const selected = selectedFiles();
    find("#srt-run").disabled = !loaded || !config || backendUnavailable || config.speed_engine_ready === false || locked || uploading || !find("#srt-voice").value || !selected.length;
    find("#srt-stop").disabled = !active || cancelling || run?.status === "cancelling";
    find("#srt-stop").lastChild.textContent = cancelling || run?.status === "cancelling" ? "Đang dừng…" : "Dừng";
    find("#srt-queue-count").textContent = files.length;
    const summary = find("#srt-selection-summary");
    summary.replaceChildren(node("span", "", `${selected.length} file sẵn sàng`), node("span", "", `${selected.reduce((total, file) => total + Number(file.cue_count ?? file.total ?? 0), 0)} câu thoại`), node("span", "", `${clock(selected.reduce((total, file) => total + Number(file.duration || 0), 0))} thời lượng`));
    find("#srt-queue-hint").textContent = active ? "Lượt đang chạy giữ nguyên giọng và thiết lập đã chọn." : !files.length ? "Thêm file SRT để bắt đầu." : !selected.length ? "Không có file cần đọc. Thêm file SRT mới để tiếp tục." : "Ctrl + Enter để chạy · Bỏ qua file đã hoàn tất.";
    const directory = find("#srt-output-directory").value;
    find("#srt-output-summary").textContent = directory || "Chưa chọn thư mục lưu";
    find("#srt-output-summary").title = directory;
    find("#srt-copy-directory").disabled = !directory;
    const voiceName = voiceRows.find(voice => voice.id === find("#srt-voice").value)?.name || "Chưa chọn giọng";
    find("#srt-queue-voice").textContent = `${voiceName} · ${modeNames.faithful} · ${find("#srt-format").value.toUpperCase()}`;
  }
  function showVoice() {
    const voice = voiceRows.find(item => item.id === find("#srt-voice").value), audio = find("#srt-voice-preview");
    find("#srt-voice-description").textContent = voice ? `${voice.name}${voice.description ? ` · ${voice.description}` : ""}` : "Chưa có giọng nào. Hãy tạo và lưu giọng trong thư viện trước.";
    const url = voice ? localUrl(voice.audio_url) : "";
    if (localUrl(audio.dataset.listenSource || audio.getAttribute("src")) !== url) {
      audio.pause();
      if (url) audio.src = url; else audio.removeAttribute("src");
      audio.load();
    }
    audio.hidden = !url;
    updateControls();
  }
  async function loadVoices() {
    const version = ++voiceLoadVersion, rows = await request("/api/voices");
    if (version !== voiceLoadVersion) return;
    voiceRows = rows;
    const select = find("#srt-voice");
    // An explicit library choice must win over the previous SRT selection.
    // A running job keeps its voice until it finishes.
    const candidates = isActive() || starting ? [select.value] : [savedSettings().voice_id, select.value, localStorage.getItem("giong-nha-voice")];
    const previous = candidates.find(id => rows.some(voice => voice.id === id));
    select.replaceChildren();
    if (!rows.length) select.append(node("option", "", "Chưa có giọng đã lưu"));
    for (const voice of rows) { const option = node("option", "", voice.name); option.value = voice.id; select.append(option); }
    if (rows.some(voice => voice.id === previous)) select.value = previous;
    showVoice();
  }
  function drawFiles() {
    const list = find("#srt-queue-list"); list.replaceChildren();
    if (!files.length) list.append(node("div", "srt-queue-empty", "Chưa có file trong hàng đợi. Thêm phụ đề để bắt đầu."));
    const query = searchable(find("#srt-file-search").value.trim()), filter = find("#srt-file-filter").value;
    let visible = 0;
    files.forEach((file, index) => {
      if (!searchable(file.filename).includes(query) || filter === "ready" && !retryable(file) || filter === "failed" && file.status !== "failed") return;
      visible++;
      const row = node("article", "srt-file-row"); row.dataset.fileId = file.id;
      const number = node("span", "srt-file-number", String(index + 1).padStart(2, "0"));
      const copy = node("div", "srt-file-copy"), name = node("strong", "", file.filename);
      name.title = file.filename;
      const current = Number(file.current ?? file.processed ?? file.cue_current ?? 0), total = Number(file.total ?? file.cue_count ?? 0);
      const detail = node("span", "srt-file-detail", `${total} mục phụ đề · ${clock(file.duration)}${current > 0 ? ` · Đã xử lý ${current}/${total}` : ""}`);
      copy.append(name, detail);
      if (file.message && ["running", "failed", "cancelled"].includes(file.status)) copy.append(node("p", "srt-file-message", file.message));
      if (file.status === "running") {
        const progress = node("progress", "srt-file-progress"); progress.max = total || 1; progress.value = Math.min(current, progress.max);
        progress.setAttribute("aria-label", `Tiến trình ${file.filename}`); copy.append(progress);
      }
      const status = node("span", "srt-file-status", names[file.status] || "Đang chờ"); status.dataset.status = file.status || "pending";
      const remove = node("button", "srt-remove-file", "Bỏ khỏi hàng đợi"); remove.type = "button";
      remove.setAttribute("aria-label", `Bỏ ${file.filename} khỏi hàng đợi`);
      remove.disabled = Boolean(isActive()) || starting || file.status === "running";
      remove.addEventListener("click", async () => {
        remove.disabled = true; feedback();
        try { await request(`/api/srt/files/${encodeURIComponent(file.id)}`, {method: "DELETE"}); files = files.filter(item => item.id !== file.id); drawFiles(); }
        catch (error) { feedback(error.message); remove.disabled = false; }
      });
      row.append(number, copy, status, remove); list.append(row);
    });
    if (files.length && !visible) list.append(node("div", "srt-queue-empty", "Không tìm thấy file phù hợp. Thử đổi từ khóa hoặc bộ lọc."));
    updateControls();
  }
  function applyConfig(value) {
    config = value;
    const saved = {...value, ...savedSettings()};
    const formats = Array.isArray(value.audio_formats) ? value.audio_formats : ["wav", "flac", "mp3"];
    const available = new Set(formats.filter(item => typeof item === "string" || item.available !== false).map(item => String(typeof item === "string" ? item : item.value || item.name).toLowerCase()));
    find("#srt-format").querySelectorAll("option").forEach(option => { option.disabled = !available.has(option.value); });
    if (available.has(saved.audio_format)) find("#srt-format").value = saved.audio_format;
    if (!available.has(find("#srt-format").value)) find("#srt-format").value = [...available][0] || "wav";
    find("#srt-nano-concurrency").value = String(nanoConcurrency(saved.nano_concurrency));
    if (Number(saved.speed) >= .5 && Number(saved.speed) <= 2) find("#srt-speed").value = saved.speed;
    if (!isActive() && !starting && voiceRows.some(voice => voice.id === saved.voice_id)) find("#srt-voice").value = saved.voice_id;
    if (!find("#srt-output-directory").value) find("#srt-output-directory").value = saved.output_directory || value.output_directory || "";
    showPreparation(value);
    showEngineHints(); showVoice();
  }
  function showPreparation(value) {
    const status = find("#srt-backend-status");
    const preparation = value.model_preparation || {};
    const mismatched = (preparation.voice_id !== undefined && (preparation.voice_id || "") !== find("#srt-voice").value)
      || (preparation.read_mode !== undefined && preparation.read_mode !== "faithful")
      || (preparation.nano_concurrency !== undefined && Number(preparation.nano_concurrency) !== nanoConcurrency(find("#srt-nano-concurrency").value));
    const labels = {idle: "Chờ chuẩn bị", loading: "Đang nạp mô hình…", warming: "Đang chuẩn bị giọng và kernel…", ready: mismatched ? "Chờ cấu hình đã chọn" : "Sẵn sàng", busy: "Đang xử lý", error: "Cần thử nạp lại", released: "Chờ dùng lại GPU"};
    const label = value.backend_ready === false ? "Chưa cài Nano-vLLM"
      : `Nano-vLLM · ${["loading", "warming"].includes(preparation.state) ? labels[preparation.state] : isActive() ? labels.busy : labels[preparation.state] || labels.idle}`;
    status.replaceChildren(node("span", "status-dot"), document.createTextNode(label));
    status.title = preparation.message || "";
    status.classList.toggle("is-offline", value.backend_ready === false || preparation.state === "error");
  }
  function preparationVisible() { return location.hash === "#srt" && !document.hidden; }
  function schedulePreparationPoll(delay = 2000) {
    clearTimeout(preparationTimer);
    if (preparationVisible() && loaded) preparationTimer = setTimeout(refreshPreparation, delay);
  }
  async function refreshPreparation() {
    if (!preparationVisible() || preparationInFlight) return;
    preparationInFlight = true;
    try {
      const value = await request("/api/srt/config");
      config = {...config, backend_ready: value.backend_ready, model_preparation: value.model_preparation};
      if (preparationVisible()) { showPreparation(config); showEngineHints(); updateControls(); }
    } catch (error) {
      if (preparationVisible()) find("#srt-backend-status").title = error.message;
    } finally {
      preparationInFlight = false;
      schedulePreparationPoll();
    }
  }
  function queuePreparation() {
    clearTimeout(prepareTimer);
    const version = ++prepareVersion;
    if (!preparationVisible() || !loaded || isActive() || starting || config?.backend_ready === false) return;
    prepareTimer = setTimeout(async () => {
      if (version !== prepareVersion || !preparationVisible() || isActive() || starting) return;
      const values = {voice_id: find("#srt-voice").value || null, nano_concurrency: nanoConcurrency(find("#srt-nano-concurrency").value)};
      try {
        const value = await post("/api/srt/prepare", values);
        if (version !== prepareVersion || !preparationVisible()) return;
        config = {...config, model_preparation: value.model_preparation || value};
        showPreparation(config); schedulePreparationPoll(300);
      } catch (error) {
        if (version === prepareVersion && preparationVisible()) find("#srt-backend-status").title = error.message;
      }
    }, 500);
  }
  function pausePolling() {
    clearTimeout(preparationTimer); clearTimeout(prepareTimer); clearTimeout(pollTimer);
    prepareVersion++;
  }
  function downloadLink(label, href) {
    const link = node("a", "button button-light", label); link.href = localUrl(href); link.download = "";
    if (!link.getAttribute("href")) { link.removeAttribute("href"); link.setAttribute("aria-disabled", "true"); }
    return link;
  }
  function timingText(timings) {
    if (!timings || typeof timings !== "object") return "";
    return [["Xử lý file", timings.total ?? timings.total_seconds], ["Sinh giọng", timings.model ?? timings.model_seconds], ["Căn tốc độ", timings.tempo ?? timings.tempo_seconds], ["Xuất file", timings.export ?? timings.export_seconds], ["Chuẩn bị mô hình cho lượt", timings.setup]].filter(([, value]) => value !== undefined).map(([key, value]) => `${key}: ${seconds(value)}`).join(" · ");
  }
  async function loadHistory() {
    const response = await request("/api/srt/history"), rows = Array.isArray(response) ? response : response.results || [];
    const signature = JSON.stringify(rows);
    if (signature === historySignature) return;
    historySignature = signature;
    const list = find("#srt-history-list");
    list.querySelectorAll("audio").forEach(audio => audio.pause()); list.replaceChildren();
    if (!rows.length) list.append(node("div", "empty-history", "Audio và SRT đã tạo sẽ xuất hiện ở đây, kể cả khi mở lại tool."));
    for (const result of rows) {
      const card = node("article", "panel srt-result-card"); card.dataset.resultId = result.id;
      const heading = node("div", "srt-result-heading"), title = node("div", "srt-result-copy");
      title.append(node("h3", "", result.filename || result.source_filename || result.folder_name));
      const date = result.created_at ? new Date(result.created_at).toLocaleString("vi-VN") : "";
      const resultBackend = result.synthesis_backend || result.settings?.synthesis_backend || "pytorch";
      title.append(node("p", "", [result.voice_name, backendLabel(resultBackend, result.nano_concurrency ?? result.settings?.nano_concurrency), modeNames[result.settings?.read_mode], clock(result.duration), date].filter(Boolean).join(" · ")));
      const badge = node("span", "voice-badge", `${String(result.audio_format || result.format || "WAV").toUpperCase()} · 48 kHz`);
      heading.append(title, badge);
      const audio = node("audio"); audio.controls = true; audio.preload = "none";
      const audioUrl = localUrl(result.audio_url); if (audioUrl) audio.src = audioUrl;
      audio.setAttribute("aria-label", `Nghe kết quả ${result.filename || result.folder_name}`);
      const folder = node("p", "srt-result-folder", result.folder || result.output_directory || result.folder_name || ""); folder.title = folder.textContent;
      const timing = node("p", "srt-result-timings", timingText(result.timings));
      timing.title = resultBackend === "nano"
        ? "Nano dùng lại mô hình đã chuẩn bị trong nền. Sinh giọng là thời gian chờ nhận audio; Căn tốc độ cộng thời gian các tác vụ CPU chạy song song. Hai phần có thể chồng nhau. So sánh tốc độ bằng Toàn lượt, gồm cả phần chuẩn bị còn lại."
        : "PyTorch nạp mô hình ở câu đầu nếu chưa có trong bộ nhớ; thời gian nạp được tính trong Sinh giọng.";
      const accelerated = result.sped_up_cues ?? result.accelerated_count;
      if (accelerated !== undefined) timing.textContent += `${timing.textContent ? " · " : ""}${accelerated} mục tự tăng tốc thêm`;
      if (Number.isFinite(Number(result.max_tempo)) && Number(result.max_tempo) > 0) {
        timing.textContent += `${timing.textContent ? " · " : ""}Tốc độ cao nhất ${fixed(result.max_tempo)}×`;
      }
      if (Number(result.smoothed_cues) > 0) timing.textContent += ` · Đã làm êm biên ${Number(result.smoothed_cues)} câu`;
      if (Number(result.max_speech_tempo) > 0 && Number(result.max_speech_tempo) < Number(result.max_tempo) - .01) timing.textContent += ` · Phần có lời dự kiến tối đa ${fixed(result.max_speech_tempo)}×`;
      const engineNames = {"speech-wsola-r3": "Giữ giọng khi căn tốc độ", "wsola-speech": "WSOLA lời nói", "rubberband-r3-offline": "Rubber Band R3 offline", "rubberband-r3-fallback": "R3 dự phòng", "rubberband-r3-speech": "R3 an toàn", "rubberband-r3-adaptive": "R3 thích ứng bản cũ", "rubberband-r3-speech-fallback": "R3 giữ giọng dự phòng", unchanged: "Giữ tốc độ 1×"};
      const used = Object.entries(result.tempo_engines_used || {}).map(([key, count]) => `${engineNames[key] || key}: ${count} câu`).join(" · ");
      const tempoEngine = used || engineNames[result.tempo_engine] || result.tempo_engine;
      const engine = tempoEngine ? node("p", "srt-result-timings srt-result-engine", `Căn tốc độ khi tạo: ${tempoEngine}`) : null;
      const actions = node("div", "srt-result-actions");
      const viewSubtitle = node("a", "button button-light", "Xem SRT"); viewSubtitle.href = localUrl(result.srt_url);
      viewSubtitle.target = "_blank"; viewSubtitle.rel = "noopener";
      if (!viewSubtitle.getAttribute("href")) { viewSubtitle.removeAttribute("href"); viewSubtitle.setAttribute("aria-disabled", "true"); }
      actions.append(downloadLink(`Tải ${String(result.audio_format || result.format || "WAV").toUpperCase()}`, result.download_url || result.audio_url), viewSubtitle, downloadLink("Tải SRT", result.srt_download_url || result.srt_url), downloadLink("Tải cả bộ ZIP", result.bundle_url));
      const open = node("button", "button button-ghost"); open.type = "button"; open.append(icon("folder"), document.createTextNode("Mở thư mục"));
      open.addEventListener("click", async () => {
        open.disabled = true;
        try { await post(`/api/srt/results/${encodeURIComponent(result.id)}/open-folder`); notify("Đã mở thư mục kết quả trên máy chạy tool."); }
        catch (error) { feedback(error.message); notify(error.message, true); }
        finally { open.disabled = false; }
      });
      actions.append(open); card.append(heading, audio, folder);
      if (timing.textContent) card.append(timing);
      if (engine) card.append(engine);
      card.append(actions); list.append(card);
      card.dataset.search = searchable([result.filename, result.source_filename, result.folder_name, result.voice_name].filter(Boolean).join(" "));
    }
    filterHistory();
  }
  function filterHistory() {
    const list = find("#srt-history-list"), cards = [...list.querySelectorAll(".srt-result-card")];
    const query = searchable(find("#srt-history-search").value.trim());
    let count = 0;
    for (const card of cards) {
      card.hidden = !card.dataset.search.includes(query);
      if (card.hidden) card.querySelectorAll("audio").forEach(audio => audio.pause());
      else count++;
    }
    find("#srt-history-count").textContent = query ? `${count}/${cards.length}` : cards.length;
    let empty = find("#srt-history-no-match");
    if (!empty) { empty = node("div", "empty-history", "Không tìm thấy kết quả phù hợp."); empty.id = "srt-history-no-match"; list.append(empty); }
    empty.hidden = !cards.length || count > 0;
  }
  function describeLog(entry) {
    if (typeof entry === "string") return entry;
    if (!entry || typeof entry !== "object") return String(entry ?? "");
    if (entry.message) return String(entry.message);
    return Object.entries(entry).map(([key, value]) => `${key}: ${typeof value === "object" ? JSON.stringify(value) : value}`).join(" · ");
  }
  function drawRun() {
    find("#srt-run-progress").hidden = !run;
    if (!run) return;
    const completed = Number(run.completed_files ?? run.files?.filter(file => file.status === "completed").length ?? 0);
    const failed = Number(run.failed_files ?? run.files?.filter(file => file.status === "failed").length ?? 0);
    const count = Number(run.total_files ?? run.files?.length ?? 0);
    const cueTotal = Number(run.total ?? run.files?.reduce((total, file) => total + Number(file.total ?? file.cue_count ?? 0), 0) ?? 0);
    const activeFile = run.files?.find(file => file.status === "running");
    let label = isActive() ? run.message || (activeFile ? `Đang đọc ${activeFile.filename}` : "Đang chuẩn bị hàng đợi…") : run.status === "cancelled" ? "Đã dừng hàng đợi" : run.status === "failed" ? "Lượt chạy có lỗi" : "Đã xử lý xong hàng đợi";
    if (cancelling || run.status === "cancelling") label = "Đang dừng sau bước xử lý hiện tại…";
    find("#srt-progress-label").textContent = label;
    find("#srt-progress-detail").textContent = `${completed}/${count} file hoàn tất${failed ? ` · ${failed} file lỗi` : ""} · ${Number(run.current || 0)}/${cueTotal} mục`;
    const current = Number(run.current ?? completed);
    find("#srt-progress-bar").max = cueTotal || 1; find("#srt-progress-bar").value = Math.min(current, cueTotal);
    const settings = run.settings || {};
    if (isActive() && settings.synthesis_backend === "nano") {
      const status = find("#srt-backend-status");
      status.replaceChildren(node("span", "status-dot"), document.createTextNode("Nano-vLLM · Đang xử lý"));
      status.classList.remove("is-offline");
    }
    const voiceName = run.voice_name || settings.voice_name || voiceRows.find(voice => voice.id === settings.voice_id)?.name;
    find("#srt-run-settings").textContent = [voiceName, backendLabel(settings.synthesis_backend || "pytorch", settings.nano_concurrency), modeNames[settings.read_mode], settings.seed !== undefined ? `Seed ${settings.seed}` : "", settings.speed !== undefined ? `${fixed(settings.speed)}× tối thiểu` : "", settings.audio_format?.toUpperCase(), run.timings ? `Toàn lượt ${seconds(run.timings.total)} (chuẩn bị ${seconds(run.timings.setup)})` : "", run.status === "failed" ? run.message : ""].filter(Boolean).join(" · ");
    const log = find("#srt-logs"), atBottom = log.scrollHeight - log.scrollTop - log.clientHeight < 45;
    const logs = (run.logs || []).map(describeLog).join("\n");
    log.textContent = logs || "Đang chờ nhật ký xử lý…";
    if (atBottom) log.scrollTop = log.scrollHeight;
    find("#srt-log-summary").textContent = `${run.logs?.length || 0} cập nhật · Mốc thời gian và tốc độ thực tế`;
  }
  function applyRun(value) {
    run = value;
    if (!isActive()) cancelling = false;
    else cancelling = cancelling || Boolean(value.cancel_requested);
    if (Array.isArray(value.files)) {
      const updates = new Map(value.files.map(file => [file.id, file]));
      files = files.map(file => updates.has(file.id) ? {...file, ...updates.get(file.id)} : file).filter(file => file.status !== "completed");
    }
    if (isActive()) remember(runKey, run.id); else remember(runKey, null);
    drawFiles(); drawRun();
  }
  async function refreshFiles() {
    const response = await request("/api/srt/files");
    files = (Array.isArray(response) ? response : response.files || []).filter(file => file.status !== "completed");
    drawFiles(); return response.active_run_id;
  }
  async function pollRun() {
    if (!run?.id || pollInFlight) return;
    pollInFlight = true;
    try {
      const value = await request(`/api/srt/runs/${encodeURIComponent(run.id)}`);
      applyRun(value);
      if (!isActive()) {
        cancelling = false;
        await refreshFiles(); await loadHistory();
        applyConfig(await request("/api/srt/config"));
        if (value.status === "completed" && preparationVisible()) queuePreparation();
        if (value.status === "completed") notify("Đã xử lý xong hàng đợi phụ đề.");
        if (value.status === "cancelled") notify("Đã dừng. Kết quả hoàn tất được giữ lại; các file chưa chạy vẫn đang chờ.");
      } else await loadHistory();
    } catch (error) {
      feedback(error.message);
      if (error.status === 404) { remember(runKey, null); run = null; cancelling = false; drawRun(); }
    } finally {
      pollInFlight = false; updateControls();
      if (isActive() && preparationVisible()) pollTimer = setTimeout(pollRun, 850);
    }
  }
  async function uploadFiles(inputFiles) {
    if (!inputFiles.length || uploading || isActive() || starting) return;
    const form = new FormData(); Array.from(inputFiles).forEach(file => form.append("files", file));
    uploading = true; feedback(); updateControls();
    const status = find("#srt-upload-status"); status.hidden = false; status.classList.remove("srt-error"); status.textContent = `Đang đọc ${inputFiles.length} file phụ đề…`;
    try {
      const result = await request("/api/srt/files", {method: "POST", body: form});
      const added = result.files || [], errors = result.errors || [];
      await refreshFiles();
      status.textContent = [`Đã thêm ${added.length} file vào hàng đợi.`, ...errors.map(item => `${item.filename}: ${item.message}`)].join("\n");
      status.classList.toggle("srt-error", Boolean(errors.length));
    } catch (error) { status.textContent = error.message; status.classList.add("srt-error"); }
    finally { uploading = false; find("#srt-upload").value = ""; updateControls(); }
  }
  async function startRun() {
    if (starting || isActive()) return;
    const speedInput = find("#srt-speed");
    if (!speedInput.checkValidity()) find(".srt-advanced").open = true;
    if (!speedInput.reportValidity()) return;
    const settings = formSettings();
    const speed = Number(settings.speed), outputDirectory = settings.output_directory.trim();
    if (!Number.isFinite(speed) || speed < .5 || speed > 2) { feedback("Tốc độ tối thiểu cần nằm trong khoảng 0,5–2,0×."); return; }
    if (!outputDirectory) { feedback("Hãy nhập thư mục lưu kết quả trên máy."); find(".srt-advanced").open = true; find("#srt-output-directory").focus(); return; }
    const ids = selectedFiles().map(file => file.id);
    if (!ids.length) return;
    saveSettings(settings); feedback(); starting = true; updateControls();
    clearTimeout(prepareTimer); prepareVersion++;
    try {
      const requestSettings = {...settings, file_ids: ids, speed, output_directory: outputDirectory};
      const result = await post("/api/srt/runs", requestSettings);
      if (!result.settings) result.settings = {...requestSettings, read_mode: "faithful", synthesis_backend: "nano", voice_name: voiceRows.find(voice => voice.id === settings.voice_id)?.name};
      cancelling = false; applyRun(result);
      find("#srt-log-panel").open = true;
      clearTimeout(pollTimer); pollTimer = setTimeout(pollRun, 250);
    } catch (error) { feedback(error.message); }
    finally { starting = false; drawFiles(); }
  }
  async function stopRun() {
    if (!isActive() || cancelling) return;
    cancelling = true; feedback(); updateControls(); drawRun();
    try {
      const result = await post(`/api/srt/runs/${encodeURIComponent(run.id)}/cancel`);
      if (result.id && result.status) applyRun(result);
      notify("Đã gửi yêu cầu dừng. Tool sẽ kết thúc bước đang chạy trước khi dừng.");
    } catch (error) { cancelling = false; feedback(error.message); updateControls(); drawRun(); }
  }
  async function activate() {
    if (location.hash !== "#srt" || loading) return;
    loading = true;
    try {
      if (!loaded) {
        const results = await Promise.allSettled([request("/api/srt/config"), refreshFiles(), loadHistory(), loadVoices()]);
        if (results[0].status === "fulfilled") applyConfig(results[0].value);
        const errors = results.filter(result => result.status === "rejected").map(result => result.reason.message);
        feedback([...new Set(errors)].join("\n"));
        loaded = results[0].status === "fulfilled" && results[1].status === "fulfilled";
        const activeId = results[1].status === "fulfilled" && results[1].value || config?.active_run_id || readSaved(runKey);
        if (activeId) {
          try { applyRun(await request(`/api/srt/runs/${encodeURIComponent(activeId)}`)); if (isActive()) { clearTimeout(pollTimer); pollTimer = setTimeout(pollRun, 250); } }
          catch (error) { if (error.status === 404) remember(runKey, null); else feedback(error.message); }
        }
      } else {
        const results = await Promise.allSettled([loadVoices(), refreshFiles(), loadHistory(), request("/api/srt/config")]);
        const errors = results.filter(result => result.status === "rejected").map(result => result.reason.message);
        if (results[3].status === "fulfilled") applyConfig(results[3].value);
        if (errors.length) feedback([...new Set(errors)].join("\n"));
      }
    } finally {
      loading = false; updateControls();
      if (preparationVisible()) {
        schedulePreparationPoll(300);
        if (isActive()) { clearTimeout(pollTimer); pollTimer = setTimeout(pollRun, 250); }
        else queuePreparation();
      }
    }
  }

  find("#srt-add-files").addEventListener("click", () => find("#srt-upload").click());
  find("#srt-upload").addEventListener("change", event => uploadFiles(event.target.files));
  find("#srt-run").addEventListener("click", startRun);
  find("#srt-stop").addEventListener("click", stopRun);
  find("#srt-file-search").addEventListener("input", drawFiles);
  find("#srt-file-filter").addEventListener("change", drawFiles);
  find("#srt-edit-settings").addEventListener("click", () => {
    find("#srt-settings-title").scrollIntoView({behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth", block: "start"});
    find("#srt-voice").focus({preventScroll: true});
  });
  find("#srt-history-search").addEventListener("input", filterHistory);
  find("#srt-toggle-history").addEventListener("click", event => {
    const content = find("#srt-history-content"), button = event.currentTarget;
    content.hidden = !content.hidden;
    button.setAttribute("aria-expanded", String(!content.hidden));
    button.textContent = content.hidden ? "Hiện kết quả" : "Thu gọn";
    if (content.hidden) content.querySelectorAll("audio").forEach(audio => audio.pause());
  });
  find("#srt-copy-directory").addEventListener("click", async () => {
    const input = find("#srt-output-directory");
    try { await navigator.clipboard.writeText(input.value); notify("Đã sao chép đường dẫn thư mục lưu."); }
    catch { find(".srt-advanced").open = true; input.focus(); input.select(); notify("Nhấn Ctrl+C để sao chép đường dẫn đã chọn."); }
  });
  find("#srt-voice").addEventListener("change", () => { showVoice(); saveSettings(); queuePreparation(); });
  for (const selector of ["#srt-speed", "#srt-nano-concurrency", "#srt-format", "#srt-output-directory"]) find(selector).addEventListener("change", () => { showEngineHints(); saveSettings(); updateControls(); if (selector === "#srt-nano-concurrency") queuePreparation(); });
  find("#srt-refresh-history").addEventListener("click", async event => {
    event.currentTarget.disabled = true;
    try { await loadHistory(); } catch (error) { feedback(error.message); }
    finally { find("#srt-refresh-history").disabled = false; }
  });
  const dropzone = find("#srt-dropzone");
  dropzone.addEventListener("dragover", event => { event.preventDefault(); if (!isActive() && !uploading && !starting) dropzone.classList.add("dragging"); });
  dropzone.addEventListener("dragleave", event => { if (!dropzone.contains(event.relatedTarget)) dropzone.classList.remove("dragging"); });
  dropzone.addEventListener("drop", event => { event.preventDefault(); dropzone.classList.remove("dragging"); uploadFiles(event.dataTransfer.files); });
  window.addEventListener("hashchange", () => { if (preparationVisible()) activate().catch(error => feedback(error.message)); else pausePolling(); });
  document.addEventListener("visibilitychange", () => { if (preparationVisible()) { schedulePreparationPoll(0); if (isActive()) { clearTimeout(pollTimer); pollTimer = setTimeout(pollRun, 250); } } else pausePolling(); });
  window.addEventListener("pagehide", pausePolling);
  async function selectLibraryVoice(id) {
    if (typeof id !== "string" || !id) return;
    // Update only the voice so a library click cannot save uninitialised controls.
    saveSettings({...savedSettings(), voice_id: id});
    if (!preparationVisible() || isActive() || starting) return;
    await loadVoices();
    if (config) showPreparation(config);
    queuePreparation();
  }
  window.addEventListener("giong-nha:voice-selected", event => selectLibraryVoice(event.detail?.voice_id).catch(error => feedback(error.message)));
  window.addEventListener("storage", event => { if (event.key === "giong-nha-voice") selectLibraryVoice(event.newValue).catch(error => feedback(error.message)); });
  activate().catch(error => feedback(error.message));
})();
