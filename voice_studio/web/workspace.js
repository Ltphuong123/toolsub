"use strict";

(() => {
  const find = selector => document.querySelector(selector);
  const draftKey = "giong-nha-text";
  const historyKey = "giong-nha-read-history-collapsed";
  let saveTimer = null, draftDirty = false;

  function notify(message, error = false) {
    if (typeof window.toast === "function") window.toast(message, error);
  }
  function readStored(key) {
    try { return localStorage.getItem(key); } catch { return null; }
  }
  function draftStatus(message) {
    const status = find("#read-draft-status");
    if (status) status.textContent = message;
  }
  function readBusy() {
    const progress = find("#read-progress");
    return Boolean(find("#read-text")?.disabled || progress && !progress.hidden);
  }
  function updateTools() {
    const content = find("#read-text")?.value || "";
    const busy = readBusy();
    for (const selector of ["#read-import-button", "#read-import-file", "#read-clear-text"]) {
      const control = find(selector);
      if (control) control.disabled = busy || selector === "#read-clear-text" && !content;
    }
    const copy = find("#read-copy-text");
    if (copy) copy.disabled = !content;
  }
  function restoreDraft() {
    const editor = find("#read-text");
    if (!editor) return;
    if (draftDirty) { updateTools(); return; }
    const stored = readStored(draftKey);
    if (!editor.value && stored) {
      editor.value = stored;
      // Other scripts maintain the character count from the input event.
      editor.dispatchEvent(new Event("input", {bubbles: true}));
      // Restoration is not an edit and must not create a new saved draft.
      draftDirty = false;
      clearTimeout(saveTimer);
    }
    if (!draftDirty) draftStatus(stored && editor.value === stored ? "Đã lưu bản nháp" : "Bản nháp tự lưu");
    updateTools();
  }
  function saveDraft() {
    clearTimeout(saveTimer);
    if (!draftDirty) return;
    const editor = find("#read-text");
    if (!editor) return;
    try {
      if (editor.value) localStorage.setItem(draftKey, editor.value);
      else localStorage.removeItem(draftKey);
      draftDirty = false;
      draftStatus(editor.value ? "Đã lưu bản nháp" : "Bản nháp tự lưu");
    } catch {
      draftStatus("Chưa lưu được bản nháp");
    }
  }
  function edited() {
    draftDirty = true;
    draftStatus("Đang lưu…");
    clearTimeout(saveTimer);
    saveTimer = setTimeout(saveDraft, 300);
    updateTools();
  }
  function updateHistory(collapsed) {
    const list = find("#history-list"), button = find("#toggle-read-history");
    if (!list || !button) return;
    list.hidden = collapsed;
    button.setAttribute("aria-expanded", String(!collapsed));
    button.setAttribute("aria-controls", "history-list");
    const label = button.querySelector("[data-history-toggle-label]");
    if (label) label.textContent = collapsed ? "Hiện lịch sử" : "Thu gọn";
    else button.textContent = collapsed ? "Hiện lịch sử" : "Thu gọn";
    if (collapsed) list.querySelectorAll("audio").forEach(audio => audio.pause());
  }
  async function importText(file) {
    if (!file || readBusy()) return;
    const editor = find("#read-text");
    if (!editor) return;
    if (!file.name.toLowerCase().endsWith(".txt")) {
      notify("Hãy chọn file văn bản .txt được lưu bằng UTF-8.", true);
      return;
    }
    if (file.size > 1024 * 1024) {
      notify("File văn bản quá lớn. Hãy chọn file nhỏ hơn hoặc bằng 1 MB.", true);
      return;
    }
    try {
      const bytes = await file.arrayBuffer();
      const text = new TextDecoder("utf-8", {fatal: true}).decode(bytes).replace(/^\uFEFF/, "");
      const limit = editor.maxLength > 0 ? editor.maxLength : 6000;
      if (text.length > limit) {
        notify(`Nội dung có ${text.length.toLocaleString("vi-VN")} ký tự, vượt giới hạn ${limit.toLocaleString("vi-VN")}. Hãy chia thành đoạn ngắn hơn.`, true);
        return;
      }
      if (readBusy()) return;
      if (editor.value && editor.value !== text && !window.confirm("Thay nội dung đang nhập bằng văn bản trong file này?")) return;
      editor.value = text;
      editor.dispatchEvent(new Event("input", {bubbles: true}));
      editor.focus();
      notify(`Đã nhập ${file.name}.`);
    } catch (error) {
      notify(error instanceof TypeError
        ? "Không đọc được file UTF-8. Hãy lưu lại file dưới dạng UTF-8 rồi thử lại."
        : "Không đọc được file văn bản. Hãy thử chọn lại file.", true);
    }
  }
  async function copyText() {
    const editor = find("#read-text");
    if (!editor?.value) return;
    try {
      if (!navigator.clipboard?.writeText) throw new Error("Clipboard unavailable");
      await navigator.clipboard.writeText(editor.value);
    } catch {
      const focused = document.activeElement;
      const temporary = document.createElement("textarea");
      temporary.value = editor.value;
      temporary.setAttribute("readonly", "");
      temporary.style.cssText = "position:fixed;left:-10000px;top:0;opacity:0";
      document.body.append(temporary);
      temporary.select();
      let copied = false;
      try { copied = document.execCommand("copy"); } catch { /* Show the manual alternative below. */ }
      temporary.remove();
      focused?.focus({preventScroll: true});
      if (!copied) {
        editor.focus(); editor.select();
        notify("Hãy nhấn Ctrl+C hoặc ⌘C để sao chép nội dung đã chọn.");
        return;
      }
    }
    notify("Đã sao chép nội dung.");
  }
  function textTarget(target) {
    return target instanceof Element && (target.matches("input, textarea, select") || target.isContentEditable);
  }
  function bind() {
    const editor = find("#read-text");
    if (!editor) return;
    editor.addEventListener("input", edited);
    find("#read-import-button")?.addEventListener("click", () => {
      if (!readBusy()) find("#read-import-file")?.click();
    });
    find("#read-import-file")?.addEventListener("change", event => {
      const file = event.currentTarget.files?.[0];
      event.currentTarget.value = "";
      importText(file);
    });
    find("#read-clear-text")?.addEventListener("click", () => {
      if (!editor.value || readBusy() || !window.confirm("Xóa nội dung đang nhập và bản nháp đã lưu?")) return;
      editor.value = "";
      editor.dispatchEvent(new Event("input", {bubbles: true}));
      saveDraft();
      editor.focus();
      notify("Đã xóa nội dung. Các bản đọc đã tạo vẫn được giữ lại.");
    });
    find("#read-copy-text")?.addEventListener("click", copyText);
    find("#toggle-read-history")?.addEventListener("click", () => {
      const collapsed = !find("#history-list")?.hidden;
      updateHistory(collapsed);
      try { localStorage.setItem(historyKey, collapsed ? "1" : "0"); } catch { /* The current view still works without storage. */ }
    });
    const progress = find("#read-progress");
    if (progress) new MutationObserver(updateTools).observe(progress, {attributes: true, attributeFilter: ["hidden"]});
    new MutationObserver(updateTools).observe(editor, {attributes: true, attributeFilter: ["disabled"]});
    updateHistory(readStored(historyKey) === "1");
    restoreDraft();
  }
  document.addEventListener("keydown", event => {
    if (event.defaultPrevented || event.repeat || event.isComposing || find("dialog[open]")) return;
    if ((event.ctrlKey || event.metaKey) && !event.altKey && !event.shiftKey && event.key === "Enter") {
      if (event.target instanceof Element && event.target.isContentEditable) return;
      const selector = find("#page-srt.active") ? "#srt-run" : find("#page-read.active") ? "#speak-button" : null;
      const button = selector && find(selector);
      if (button && !button.disabled) { event.preventDefault(); button.click(); }
      return;
    }
    const search = find("#voice-search");
    if (!find("#page-library.active") || !search) return;
    if (event.key === "/" && !event.ctrlKey && !event.metaKey && !event.altKey && !textTarget(event.target)) {
      event.preventDefault(); search.focus();
    } else if (event.key === "Escape" && document.activeElement === search && search.value) {
      event.preventDefault(); search.value = "";
      search.dispatchEvent(new Event("input", {bubbles: true}));
    }
  });
  window.addEventListener("giong-nha:ready", restoreDraft);
  window.addEventListener("pagehide", saveDraft);
  document.addEventListener("visibilitychange", () => { if (document.hidden) saveDraft(); });
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", bind, {once: true});
  else bind();
})();
