"use strict";

(() => {
  const players = new WeakMap(), livePlayers = new Set();
  const speeds = [.5, .75, 1, 1.15, 1.25, 1.5, 2];
  let serial = 0;

  function sourceDetails(audio) {
    const raw = audio.getAttribute("src");
    if (!raw) return null;
    try {
      const url = new URL(raw, location.href);
      if (url.origin !== location.origin) return null;
      const match = url.pathname.match(/^\/api\/(srt\/results|renders|voices|references)\/([a-f0-9]{32})\/audio$/);
      if (!match) return null;
      return {url: url.href, path: url.pathname + url.search, kind: {"srt/results": "srt", renders: "render", voices: "voice", references: "reference"}[match[1]], id: match[2]};
    } catch { return null; }
  }

  const label = (speed) => `${String(speed).replace(".", ",")}×`;
  function status(player, text = "", error = false) {
    player.status.textContent = text;
    player.status.hidden = !text;
    player.status.classList.toggle("is-error", error);
    player.wrapper.setAttribute("aria-busy", text && !error && player.controller ? "true" : "false");
  }
  function nativeRate(audio) {
    if (audio.playbackRate !== 1) audio.playbackRate = 1;
    if (audio.defaultPlaybackRate !== 1) audio.defaultPlaybackRate = 1;
    audio.preservesPitch = true;
    if ("webkitPreservesPitch" in audio) audio.webkitPreservesPitch = true;
    audio.setAttribute("controlsList", "noplaybackrate");
  }
  function collectUrls(player) {
    for (const url of player.urls) {
      if (url !== player.workingUrl && url !== player.audio.src) { URL.revokeObjectURL(url); player.urls.delete(url); }
    }
  }
  function snapshot(player) {
    return player.transition || {time: (Number(player.audio.currentTime) || 0) * player.speed, playing: !player.audio.paused && !player.audio.ended};
  }
  function loadSource(player, url, signal) {
    return new Promise((resolve, reject) => {
      const audio = player.audio;
      const cleanup = () => { audio.removeEventListener("loadedmetadata", ready); audio.removeEventListener("error", failed); signal?.removeEventListener("abort", aborted); clearTimeout(timer); };
      const ready = () => { if (audio.currentSrc === url) { cleanup(); resolve(); } };
      const failed = () => { cleanup(); reject(new Error("Trình duyệt chưa phát được bản nghe này.")); };
      const aborted = () => { cleanup(); reject(new DOMException("Aborted", "AbortError")); };
      const timer = setTimeout(() => { cleanup(); reject(new Error("Chưa tải được bản nghe. Hãy thử lại.")); }, 30000);
      audio.addEventListener("loadedmetadata", ready);
      audio.addEventListener("error", failed);
      signal?.addEventListener("abort", aborted, {once: true});
      if (signal?.aborted) { aborted(); return; }
      player.selfSource = url; audio.src = url; audio.load(); nativeRate(audio);
    });
  }
  async function restore(player, saved, signal) {
    await loadSource(player, player.workingUrl, signal);
    const target = saved.time / player.speed;
    player.audio.currentTime = Math.max(0, Math.min(target, Number.isFinite(player.audio.duration) ? player.audio.duration : target));
    player.transition = null;
    if (saved.playing) await player.audio.play().catch(() => {});
    collectUrls(player);
  }
  async function changeSpeed(player) {
    const requested = Number(player.select.value), version = ++player.version;
    player.controller?.abort();
    const controller = new AbortController(); player.controller = controller;
    if (requested === player.speed && !player.transition) { player.controller = null; status(player); return; }
    status(player, `Đang chuẩn bị bản nghe ${label(requested)}…`);
    try {
      let url = player.source.url;
      if (requested !== 1) {
        const response = await fetch(`/api/playback/${player.source.kind}/${player.source.id}?speed=${requested}`, {signal: controller.signal});
        if (!response.ok) {
          const result = await response.json().catch(() => ({}));
          throw new Error(typeof result.detail === "string" ? result.detail : "Chưa đổi được tốc độ nghe. Bản hiện tại vẫn được giữ lại.");
        }
        const blob = await response.blob();
        if (controller.signal.aborted || version !== player.version) return;
        url = URL.createObjectURL(blob); player.urls.add(url);
      }
      if (controller.signal.aborted || version !== player.version) return;
      const saved = snapshot(player); player.transition = saved;
      player.audio.pause();
      await loadSource(player, url, controller.signal);
      if (version !== player.version) return;
      const target = saved.time / requested;
      player.audio.currentTime = Math.max(0, Math.min(target, Number.isFinite(player.audio.duration) ? player.audio.duration : target));
      player.speed = requested; player.workingUrl = url; player.transition = null;
      player.audio.dataset.listenSpeed = String(requested);
      player.select.value = String(requested); player.controller = null;
      nativeRate(player.audio); collectUrls(player); status(player);
      if (saved.playing) {
        await player.audio.play().catch(() => { if (version === player.version) status(player, "Đã sẵn sàng. Nhấn phát để nghe tiếp."); });
      }
    } catch (error) {
      if (error.name === "AbortError" || version !== player.version) return;
      if (player.transition) {
        try { await restore(player, player.transition, controller.signal); }
        catch (restoreError) { if (restoreError.name === "AbortError" || version !== player.version) return; }
      }
      if (version !== player.version) return;
      player.select.value = String(player.speed); player.controller = null;
      const message = error instanceof TypeError ? "Chưa kết nối được bộ đổi tốc độ nghe." : error.message;
      status(player, `${message} Đang giữ bản nghe ${label(player.speed)}.`, true);
      collectUrls(player);
    }
  }
  function destroy(player) {
    player.version += 1; player.controller?.abort(); player.audio.pause();
    player.audio.removeEventListener("ratechange", player.onRate);
    delete player.audio.dataset.listenSource; delete player.audio.dataset.listenSpeed;
    for (const url of player.urls) URL.revokeObjectURL(url);
    player.urls.clear(); livePlayers.delete(player); players.delete(player.audio);
    if (player.wrapper.parentNode) player.wrapper.replaceWith(player.audio);
  }
  function attach(audio) {
    if (players.has(audio)) return;
    const source = sourceDetails(audio);
    if (!source || !audio.isConnected) return;
    const wrapper = document.createElement("div"); wrapper.className = "listen-player";
    audio.before(wrapper); wrapper.append(audio);
    const controls = document.createElement("div"); controls.className = "listen-controls";
    const field = document.createElement("label"); field.className = "listen-speed-label";
    const select = document.createElement("select"); select.className = "listen-speed";
    select.id = `listen-speed-${++serial}`;
    select.title = "Chỉ đổi tốc độ nghe. File tải về giữ nguyên.";
    field.htmlFor = select.id; field.append(document.createTextNode("Tốc độ nghe"));
    for (const speed of speeds) {
      const option = document.createElement("option"); option.value = String(speed); option.textContent = label(speed); select.append(option);
    }
    select.value = "1";
    const message = document.createElement("span"); message.className = "listen-status"; message.id = `${select.id}-status`; message.hidden = true;
    message.setAttribute("role", "status"); message.setAttribute("aria-live", "polite"); select.setAttribute("aria-describedby", message.id);
    controls.append(field, select, message); wrapper.append(controls); wrapper.hidden = audio.hidden;
    const player = {audio, source, wrapper, select, status: message, speed: 1, workingUrl: source.url, selfSource: null, controller: null, version: 0, transition: null, urls: new Set()};
    player.onRate = () => {
      if (audio.playbackRate !== 1 || audio.defaultPlaybackRate !== 1) { nativeRate(audio); status(player, "Dùng mục Tốc độ nghe để thay đổi tốc độ phát."); }
    };
    audio.addEventListener("ratechange", player.onRate);
    select.addEventListener("change", () => changeSpeed(player));
    audio.dataset.listenSpeed = "1";
    audio.dataset.listenSource = source.path;
    nativeRate(audio); players.set(audio, player); livePlayers.add(player);
  }
  function changedSource(audio) {
    const player = players.get(audio);
    if (!player) { attach(audio); return; }
    player.wrapper.hidden = audio.hidden;
    if (player.selfSource && audio.src === player.selfSource) { player.selfSource = null; return; }
    if (player.urls.has(audio.src)) return;
    const source = sourceDetails(audio);
    if (!source) { destroy(player); return; }
    player.version += 1; player.controller?.abort(); player.controller = null;
    player.source = source; player.workingUrl = source.url; player.speed = 1; player.transition = null;
    player.select.value = "1"; audio.dataset.listenSpeed = "1";
    audio.dataset.listenSource = source.path;
    nativeRate(audio); collectUrls(player); status(player);
  }
  const observer = new MutationObserver(records => {
    const changed = new Set();
    for (const record of records) {
      if (record.type === "attributes" && record.target instanceof HTMLAudioElement) {
        if (record.attributeName === "src") changed.add(record.target);
        else { const player = players.get(record.target); if (player) player.wrapper.hidden = record.target.hidden; }
      }
      for (const added of record.addedNodes) {
        if (!(added instanceof Element)) continue;
        if (added instanceof HTMLAudioElement) attach(added);
        added.querySelectorAll("audio").forEach(attach);
      }
    }
    changed.forEach(changedSource);
    for (const player of livePlayers) if (!player.audio.isConnected) destroy(player);
  });
  document.querySelectorAll("audio").forEach(attach);
  observer.observe(document.body, {subtree: true, childList: true, attributes: true, attributeFilter: ["src", "hidden"]});
})();
