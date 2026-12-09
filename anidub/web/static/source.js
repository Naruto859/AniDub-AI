import { api, byId, fill, mediaUrl, safeText, setupGuidance, timecode } from "./controls.js?v=studio-finish";

const VIDEO_SUFFIX = /\.(mp4|mov|mkv|webm|m4v|avi|mpeg|mpg|ogv)$/i;
const ENGINE_MULTIPLIER = { chatterbox: 1.6, voxcpm2: 2.0, omnivoice: 1.45, all: 3.7 };

function youtubeId(value) {
  const url = new URL(value);
  let id = "";
  if (url.hostname === "youtu.be") id = url.pathname.split("/")[1];
  if (["youtube.com", "www.youtube.com", "m.youtube.com"].includes(url.hostname)) {
    if (url.pathname === "/watch") id = url.searchParams.get("v");
    else if (/^\/(shorts|embed|live)\//.test(url.pathname)) id = url.pathname.split("/")[2];
  }
  return /^[\w-]{11}$/.test(id || "") ? id : "";
}

export function setupSource(onChange) {
  const input = byId("urlInput");
  const upload = byId("fileInput");
  const drop = byId("drop");
  const urlForm = byId("urlForm");
  const picker = byId("sourcePicker");
  const guidance = setupGuidance(byId("sourceGuidance"), byId("sourceAnnouncement"));
  const video = byId("previewVideo");
  let image;
  const frame = byId("previewFrame");
  let current = null;
  let timer;
  let engine = "chatterbox";
  let provider = "";
  let creditsPerHour;

  function guideUrl(message, invalid = false) {
    guidance.show(message, input, { surface: urlForm, scope: picker, invalid });
  }

  function guideFile(message) {
    guidance.show(message, drop, { scope: picker });
  }

  function guideStart() {
    const raw = input.value.trim();
    if (!raw) guideFile("Add a video file or paste a URL to start dubbing.");
    else if (!mediaUrl(raw)) guideUrl("Enter a video URL starting with https:// or http://.", true);
    else guideUrl("Preview this video URL before starting a dub.");
  }

  function estimates() {
    const duration = current?.duration;
    fill(byId("durationValue"), duration > 0 ? timecode(duration) : "--:--");
    if (provider === "colab") {
      fill(byId("gpuEstimate"), "--");
      fill(byId("creditEstimate"), "--");
      fill(byId("estimateNote"), "Colab runs outside this Studio.");
      return;
    }
    if (!duration) {
      fill(byId("gpuEstimate"), "--");
      fill(byId("creditEstimate"), "--");
      fill(byId("estimateNote"), current?.probing ? "Reading the clip duration..." : "Estimates need a video duration.");
      return;
    }
    const minutes = Math.max(1, Math.ceil((35 + duration * (ENGINE_MULTIPLIER[engine] || 1.6)) / 60));
    fill(byId("gpuEstimate"), "~" + minutes + " min");
    if (provider === "kaggle") {
      fill(byId("creditEstimate"), "0 paid");
      fill(byId("estimateNote"), "Kaggle uses GPU quota. Queue time is extra.");
    } else if (provider === "lightning" && Number.isFinite(creditsPerHour)) {
      const cost = minutes * creditsPerHour / 60;
      fill(byId("creditEstimate"), "~" + cost.toFixed(2) + " cr");
      fill(byId("estimateNote"), "Estimated Lightning credits. Actual usage can vary.");
    } else {
      fill(byId("creditEstimate"), "--");
      fill(byId("estimateNote"), "GPU time is approximate. Credit rates depend on the provider.");
    }
  }

  function progress(label, percent = null) {
    const bar = byId("transferBar");
    byId("transfer").hidden = !label;
    if (label) {
      fill(byId("transferText"), label);
      fill(byId("transferValue"), percent === null ? "" : percent + "%");
      if (percent === null) bar.removeAttribute("value");
      else bar.value = percent;
    }
  }

  function reset() {
    const previous = current;
    current = null;
    previous?.request?.abort();
    previous?.stopProbe?.();
    if (previous?.blob) URL.revokeObjectURL(previous.blob);
    video.removeAttribute("src");
    video.load();
    image?.remove();
    image = null;
    delete frame.dataset.media;
    frame.dataset.loading = "false";
    byId("preview").hidden = true;
    progress("");
  }

  function show(title, kind, meta) {
    byId("preview").hidden = false;
    frame.dataset.loading = "true";
    fill(byId("sourceKind"), kind);
    fill(byId("sourceName"), title);
    fill(byId("sourceMeta"), meta);
    estimates();
    onChange();
  }

  function probe(entry, src, fallback) {
    function cleanup() {
      clearTimeout(timeout);
      video.removeEventListener("loadedmetadata", metadata);
      video.removeEventListener("loadeddata", thumbnail);
      video.removeEventListener("seeked", showFrame);
      video.removeEventListener("error", fail);
    }
    function metadata() {
      if (current !== entry) return;
      if (Number.isFinite(video.duration) && video.duration > 0) entry.duration = video.duration;
      estimates();
      if (!video.videoWidth) fail();
    }
    function thumbnail() {
      if (current !== entry) return;
      try {
        if (video.duration > 1) video.currentTime = Math.min(1, video.duration * .12);
        else showFrame();
      } catch { showFrame(); }
    }
    function showFrame() {
      if (current !== entry) return;
      cleanup();
      frame.dataset.media = "video";
      frame.dataset.loading = "false";
      entry.probing = false;
      if (entry.kind === "url") {
        progress("");
        fill(byId("sourceMeta"), entry.meta);
      }
      estimates();
      onChange();
    }
    function fail() {
      if (current !== entry) return;
      cleanup();
      video.removeAttribute("src");
      video.load();
      frame.dataset.loading = "false";
      entry.probing = false;
      fallback();
      estimates();
      onChange();
    }
    const timeout = setTimeout(fail, 8500);
    entry.stopProbe = cleanup;
    video.addEventListener("loadedmetadata", metadata);
    video.addEventListener("loadeddata", thumbnail);
    video.addEventListener("seeked", showFrame);
    video.addEventListener("error", fail);
    video.src = src;
  }

  function displayThumbnail(url) {
    image?.remove();
    image = document.createElement("img");
    image.id = "previewImage";
    image.alt = "";
    image.width = 160;
    image.height = 90;
    image.loading = "lazy";
    image.addEventListener("error", (event) => event.currentTarget.remove(), { once: true });
    image.src = url;
    frame.append(image);
  }

  function selectFile(file) {
    clearTimeout(timer);
    guidance.clear();
    if (!file.type.startsWith("video/") && !VIDEO_SUFFIX.test(file.name)) {
      guideFile("Choose a video file such as MP4, MOV, or MKV.");
      onChange();
      return;
    }
    reset();
    input.value = "";
    const entry = { kind: "file", blob: URL.createObjectURL(file), path: "", probing: true, uploading: true };
    current = entry;
    const size = (file.size / (1024 * 1024)).toFixed(1) + " MB";
    show(safeText(file.name) || "Selected video", "Local video", size);
    progress("Uploading video", 0);
    probe(entry, entry.blob, () => {
      if (entry.thumbnail) displayThumbnail(entry.thumbnail);
      if (entry.path) fill(byId("sourceMeta"), size + " / Ready to dub");
    });

    const xhr = new XMLHttpRequest();
    entry.request = xhr;
    xhr.open("POST", "/api/upload");
    xhr.timeout = 30 * 60 * 1000;
    xhr.responseType = "json";
    xhr.setRequestHeader("X-Filename", (safeText(file.name).replace(/[\x00-\x1F]/g, " ") || "video.mp4").slice(0, 80));
    xhr.setRequestHeader("Content-Type", "application/octet-stream");
    xhr.upload.onprogress = (event) => {
      if (current === entry && event.lengthComputable) {
        const percent = Math.floor(100 * event.loaded / event.total);
        progress(percent < 100 ? "Uploading video" : "Reading video details", percent);
      }
    };
    const uploadFailed = () => {
      if (current !== entry) return;
      entry.uploading = false;
      progress("");
      fill(byId("sourceMeta"), "Upload failed. Choose the file again to retry.");
      onChange();
    };
    xhr.onerror = uploadFailed;
    xhr.ontimeout = uploadFailed;
    xhr.onload = () => {
      if (current !== entry) return;
      const payload = xhr.response;
      if (xhr.status < 200 || xhr.status >= 300 || !payload?.path) return uploadFailed();
      entry.path = payload.path;
      entry.uploading = false;
      entry.duration ||= Number(payload.duration_seconds) || null;
      if (typeof payload.thumbnail_url === "string" && payload.thumbnail_url.startsWith("/api/media/thumbnail/")) {
        entry.thumbnail = payload.thumbnail_url;
        if (!entry.probing && frame.dataset.media !== "video") displayThumbnail(entry.thumbnail);
      }
      if (payload.has_audio === false || payload.has_video === false) {
        entry.path = "";
        fill(byId("sourceMeta"), "Choose a video file with an audio track.");
      } else {
        fill(byId("sourceMeta"), size + " / Ready to dub");
      }
      progress("");
      estimates();
      onChange();
    };
    xhr.send(file);
  }

  async function selectUrl() {
    clearTimeout(timer);
    const raw = input.value.trim();
    const src = mediaUrl(raw);
    if (!src) {
      guideUrl(raw ? "Enter a video URL starting with https:// or http://." : "Paste a video URL to preview it.", Boolean(raw));
      return;
    }
    guidance.clear();
    if (current?.url === src) return;
    const host = new URL(src).hostname;
    const id = youtubeId(src);
    if (!id && /(^|\.)(youtube\.com|youtu\.be)$/.test(host)) {
      guideUrl("Use a link to a single YouTube video.", true);
      return;
    }
    reset();
    const entry = { kind: "url", url: src, path: src, probing: true, meta: host };
    current = entry;
    show(id ? "YouTube video" : "Linked video", "URL preview", host);
    progress("Fetching video details");
    if (!id) {
      probe(entry, src, () => {
        progress("");
        fill(byId("sourceMeta"), "Preview unavailable in this browser. You can still try to dub the link.");
      });
      return;
    }
    displayThumbnail("https://i.ytimg.com/vi/" + id + "/hqdefault.jpg");
    try {
      const controller = new AbortController();
      entry.request = controller;
      const result = await api("/api/media/preview?youtube_id=" + encodeURIComponent(id), { signal: controller.signal });
      if (current !== entry) return;
      entry.duration = Number(result.duration_seconds) || null;
      fill(byId("sourceMeta"), entry.duration ? host : "Duration unavailable for this video.");
    } catch {
      if (current === entry) fill(byId("sourceMeta"), "Could not read the video duration. You can still try to dub the link.");
    } finally {
      if (current === entry) {
        entry.probing = false;
        frame.dataset.loading = "false";
        progress("");
        estimates();
        onChange();
      }
    }
  }

  drop.addEventListener("click", () => upload.click());
  upload.addEventListener("change", () => {
    if (upload.files[0]) selectFile(upload.files[0]);
    upload.value = "";
  });
  let dragDepth = 0;
  drop.addEventListener("dragenter", (event) => {
    event.preventDefault();
    dragDepth++;
    drop.dataset.drag = "true";
  });
  drop.addEventListener("dragover", (event) => { event.preventDefault(); event.dataTransfer.dropEffect = "copy"; });
  drop.addEventListener("dragleave", () => { if (--dragDepth <= 0) drop.dataset.drag = "false"; });
  drop.addEventListener("drop", (event) => {
    event.preventDefault();
    dragDepth = 0;
    drop.dataset.drag = "false";
    if (event.dataTransfer.files[0]) selectFile(event.dataTransfer.files[0]);
  });
  urlForm.addEventListener("submit", (event) => { event.preventDefault(); selectUrl(); });
  input.addEventListener("input", () => {
    clearTimeout(timer);
    guidance.clear();
    const nextUrl = mediaUrl(input.value.trim());
    if ((current?.kind === "url" && current.url !== nextUrl) || (current?.kind === "file" && nextUrl)) {
      reset();
      onChange();
    }
    if (nextUrl) timer = setTimeout(selectUrl, 550);
  });
  byId("clearSource").addEventListener("click", () => {
    clearTimeout(timer);
    input.value = "";
    reset();
    guidance.clear();
    drop.focus();
    onChange();
  });
  return {
    get path() { return current?.path || ""; },
    get selectionPending() { return Boolean(current?.uploading || (current?.kind === "url" && current.probing)); },
    guideStart,
    clearGuidance: guidance.clear,
    configure(values) {
      ({ engine, provider, creditsPerHour } = values);
      estimates();
    },
  };
}
