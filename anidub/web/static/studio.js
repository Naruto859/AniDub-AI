import { api, byId, element, fill, icon, link, post, safeText, settingChange, setupSettings, timecode, toast, ENGINE_NAME } from "./controls.js?v=polish";
import { setupSource } from "./source.js?v=polish";
import { emptyState, jobTakes, setupPlayback } from "./playback.js?v=polish";

const STAGES = [
  ["Music Split", "Separating music and sound effects..."],
  ["Speakers", "Detecting speakers and assigning voices..."],
  ["Overlap", "Separating overlapping dialogue..."],
  ["Transcribe", "Transcribing the original dialogue..."],
  ["Hindi", "Translating dialogue into Hindi..."],
  ["Voice Clone", "Cloning character voices and mixing the dub..."],
];
const ACTIVE = new Set(["queued", "running"]);
const stageTiles = [...byId("steps").children];
const nav = [...document.querySelectorAll(".nav-tab")];
const navList = document.querySelector(".navigation");
const navIndicator = navList.querySelector(".nav-indicator");
const desktop = matchMedia("(min-width: 900px)");
const state = { job: null, settings: { tts_engine: "chatterbox" }, provider: "", starting: false, cancelling: false };
let view = "studio";
let settingsQueue = Promise.resolve();
let settingsPending = 0;
let revision = 0;
let lastPoll = 0;
let pollRunning = false;
let connectionLost = false;
let chatWaiting = false;
let announcedGpu = "";
let lastHistory;
let lastLogs;
let lastCancelError = "";
let logJob = "";
let logLines = [];
const logCursor = element("span", "log-cursor");
logCursor.setAttribute("aria-hidden", "true");

const playback = setupPlayback();
const source = setupSource(refreshActions);
const settings = setupSettings(saveSettings);

function setView(next, focus = true, animate = false, writeHash = true) {
  if (view !== next) playback.pause();
  view = next;
  navList.dataset.slide = String(animate);
  navIndicator.style.setProperty("--nav-index", String(nav.findIndex(tab => tab.dataset.view === next)));
  if (writeHash && location.hash !== "#" + next) history.replaceState(null, "", "#" + next);
  for (const tab of nav) {
    const selected = tab.dataset.view === next;
    tab.tabIndex = selected ? 0 : -1;
    tab.setAttribute("aria-selected", String(selected));
    byId(tab.getAttribute("aria-controls")).hidden = !selected;
    if (selected && focus) tab.focus({ preventScroll: true });
  }
  if (next === "compare") playback.compare(state.job);
  if (next === "history") paintHistory();
  if (focus) window.scrollTo(0, 0);
}

function applyOrientation() {
  navList.dataset.slide = "false";
  navList.setAttribute("aria-orientation", desktop.matches ? "vertical" : "horizontal");
}

function syncView() {
  const target = nav.find(tab => "#" + tab.dataset.view === location.hash);
  setView(target?.dataset.view || "studio", false, false, false);
}

applyOrientation();
syncView();
window.addEventListener("hashchange", () => {
  if (location.hash !== "#workspace") syncView();
});
desktop.addEventListener("change", applyOrientation);
for (const [index, tab] of nav.entries()) {
  tab.addEventListener("click", (event) => setView(tab.dataset.view, true, event.detail > 0));
  tab.addEventListener("keydown", (event) => {
    let move;
    if (event.key === (desktop.matches ? "ArrowDown" : "ArrowRight")) move = (index + 1) % nav.length;
    if (event.key === (desktop.matches ? "ArrowUp" : "ArrowLeft")) move = (index + nav.length - 1) % nav.length;
    if (event.key === "Home") move = 0;
    if (event.key === "End") move = nav.length - 1;
    if (move !== undefined) {
      event.preventDefault();
      setView(nav[move].dataset.view);
    }
  });
}

function paintLogs(job, running) {
  const lines = Array.isArray(job?.logs) ? job.logs.map(safeText) : [];
  const activeId = job?.id || "";
  const text = lines.join("\n");
  const update = text !== lastLogs || activeId !== logJob || (!lines.length && running !== logCursor.isConnected);
  const body = byId("logBody");
  if (update) {
    const follow = body.scrollHeight - body.scrollTop - body.clientHeight < 28;
    let overlap = 0;
    if (activeId === logJob && logLines.length) {
      overlap = Math.min(logLines.length, lines.length);
      while (overlap && !logLines.slice(-overlap).every((line, index) => line === lines[index])) overlap--;
    }
    logCursor.remove();
    if (overlap) {
      for (let index = logLines.length - overlap; index > 0; index--) body.firstElementChild.remove();
      body.querySelectorAll(".fresh").forEach(line => line.classList.remove("fresh"));
    } else {
      body.replaceChildren();
    }
    if (lines.length) {
      const batch = document.createDocumentFragment();
      for (let index = overlap; index < lines.length; index++) {
        const fresh = running && index >= lines.length - 4 && !byId("logsBox").hidden;
        const line = element("span", fresh ? "log-line fresh" : "log-line", lines[index]);
        line.append("\n");
        batch.append(line);
      }
      body.append(batch);
    } else {
      fill(body, running ? "Waiting for the first log line..." : "Waiting for a job...");
    }
    if (running) body.append(logCursor);
    if (follow) body.scrollTop = body.scrollHeight;
    fill(byId("logCount"), lines.length + (lines.length === 1 ? " line" : " lines"));
    lastLogs = text;
    logJob = activeId;
    logLines = lines;
  } else if (running && !logCursor.isConnected) {
    body.append(logCursor);
  } else if (!running) {
    logCursor.remove();
  }
  byId("copyLogs").disabled = !lines.length;
}

function refreshActions() {
  const running = ACTIVE.has(state.job?.status);
  const stopRequested = state.cancelling || state.job?.cancel_requested === true;
  const start = byId("startBtn");
  const cancel = byId("cancelBtn");
  const paused = !source.path || source.selectionPending || state.starting || running || !state.connected || settingsPending > 0 || chatWaiting;
  start.setAttribute("aria-disabled", String(paused));
  fill(byId("startLabel"), state.starting ? "Starting Dubbing" : running ? "Dubbing in Progress" : "Start Dubbing");
  if (!running && !cancel.hidden && document.activeElement === cancel) start.focus();
  cancel.hidden = !running;
  const jump = byId("sessionJump");
  jump.hidden = !running && byId("outputPanel").hidden;
  const destination = running ? "#progress-heading" : "#output-heading";
  if (jump.getAttribute("href") !== destination) jump.setAttribute("href", destination);
  fill(byId("sessionJumpLabel"), running ? "View Progress" : "View Output");
  cancel.disabled = stopRequested;
  fill(byId("cancelLabel"), stopRequested ? "Cancelling..." : "Cancel Job");
  const hint = !state.connected ? "Waiting for the studio connection."
    : stopRequested && running ? "Waiting for the provider to stop this job."
      : running ? "Cancel Job requests a stop for this run."
        : source.selectionPending ? "Preparing your source video..."
          : settingsPending || chatWaiting ? "Waiting for settings for your next run..."
            : source.path ? "Ready when you are." : "Add a source video to start a dub.";
  fill(byId("startHint"), hint);
}

byId("sessionJump").addEventListener("click", (event) => {
  byId(event.currentTarget.hash.slice(1)).focus({ preventScroll: true });
});
byId("logsToggle").addEventListener("click", (event) => {
  const panel = byId("logsBox");
  panel.hidden = !panel.hidden;
  event.currentTarget.setAttribute("aria-expanded", String(!panel.hidden));
});

function configureSource() {
  source.configure({
    engine: state.settings.tts_engine, provider: state.provider, creditsPerHour: state.creditsPerHour,
  });
}

function saveSettings(patch) {
  settingsPending++;
  revision++;
  refreshActions();
  const task = settingsQueue.then(async () => {
    try {
      const result = await post("/api/settings", patch);
      state.settings = result.settings;
      toast("Settings saved.");
      return true;
    } catch (error) {
      settings.paint(state.settings, true);
      toast(error.message || "Could not save settings.", true);
      return false;
    } finally {
      settingsPending--;
      revision++;
      if (!settingsPending) settings.paint(state.settings, true);
      configureSource();
      refreshActions();
    }
  });
  settingsQueue = task;
  return task;
}

function backendSetup(data) {
  const backend = data.backend;
  const readiness = data.lightning;
  state.provider = backend === "auto"
    ? readiness?.ready ? "lightning" : readiness?.detail === "checking" ? "" : "kaggle"
    : backend === "lightning" || backend === "kaggle" ? backend : "";
  if ((backend === "auto" || backend === "lightning") && readiness && !readiness.ready && readiness.detail !== "checking") {
    fill(byId("backendNote"), backend === "auto"
        ? "Kaggle T4 fallback. Lightning is unavailable."
      : "Lightning is unavailable. Check the account setup.");
    byId("backendNote").title = safeText(readiness.detail);
  } else {
    fill(byId("backendNote"), state.provider === "lightning" ? "Lightning T4 available"
      : state.provider === "kaggle" ? "Kaggle T4 provider" : backend === "dry" ? "Dry run mode" : "Checking GPU provider...");
    byId("backendNote").removeAttribute("title");
  }
  state.creditsPerHour = typeof data.t4_credits_per_hour === "number" ? data.t4_credits_per_hour : undefined;
  configureSource();
}

function showJob(job) {
  lastPoll = performance.now();
  state.job = job;
  const running = ACTIVE.has(job?.status);
  const done = job?.status === "done";
  const failed = job?.status === "failed";
  const cancelled = failed && (job.cancelled === true || /^cancelled$/i.test(job.error || ""));
  const rawIndex = Number(job?.stage_index) || 0;
  const preparing = running && ["queued", "preparing", "waking"].includes(job.gpu_state);
  const kind = running ? "active" : done ? "done" : failed && !cancelled ? "failed" : "idle";
  const rendered = playback.output(job);
  byId("progressPanel").dataset.running = String(running);
  byId("steps").hidden = !(running || done || (failed && !cancelled));
  byId("activity").hidden = !(running || failed || (done && !rendered));
  byId("activityTelemetry").hidden = !running;
  byId("brandMark").dataset.running = String(running);
  byId("sessionTag").dataset.state = kind;
  fill(byId("sessionTag"), running ? job.cancel_requested ? "Stopping" : "Running"
    : done ? "Complete" : cancelled ? "Cancelled" : failed ? "Error" : "Standby");

  for (const [index, tile] of stageTiles.entries()) {
    const step = job?.stages?.[index];
    const mode = done ? "done" : step?.state === "done" ? "done"
      : step?.state === "failed" && !cancelled ? "failed"
        : running && !preparing && (step?.state === "active" || (!step && index === rawIndex)) ? "active" : "pending";
    tile.dataset.state = mode;
    if (mode === "active") tile.setAttribute("aria-current", "step");
    else tile.removeAttribute("aria-current");
    const label = STAGES[index][0];
    tile.title = label;
    const status = { pending: "waiting", active: "in progress", done: "complete", failed: "failed" };
    fill(tile.querySelector(".sr-only"), label + ": " + status[mode]);
  }
  byId("activity").dataset.state = kind;
  const gpuPhase = job?.gpu_state;
  const title = done ? "Hindi dub complete" : cancelled ? "Job cancelled" : failed ? "Dubbing stopped on an error"
    : !running ? "Waiting for a job" : job.cancel_requested ? "Stopping the current job..."
      : gpuPhase === "waking" || gpuPhase === "queued" ? "Waking T4 GPU..."
        : gpuPhase === "preparing" ? "Preparing the source video..."
          : gpuPhase === "idle" || gpuPhase === "collecting" ? "Collecting your video and exports..."
            : STAGES[rawIndex]?.[1] || "Processing your video...";
  fill(byId("jobTitle"), title);
  const provider = job?.backend === "lightning" ? "Lightning T4" : job?.backend === "kaggle" ? "Kaggle T4"
    : job?.backend === "dry" ? "Dry run" : "GPU provider";
  const summary = failed && !cancelled ? job.error || "Open Live logs for details."
    : done ? jobTakes(job).length + " takes finished. No playable MP4 is available."
      : cancelled ? "This run was stopped."
        : running ? provider + (preparing ? " / Preparing" : " / Stage " + (rawIndex + 1) + " of 6")
          : "Start a dub to see each stage here.";
  fill(byId("jobMeta"), summary);
  const cancelError = job?.cancel_error || "";
  const cancelHelp = byId("cancelHelp");
  cancelHelp.hidden = !cancelError;
  if (cancelError) {
    fill(byId("cancelError"), cancelError);
    const providerLink = byId("providerRun");
    providerLink.hidden = !job.remote_url?.startsWith("https://www.kaggle.com/code/");
    if (!providerLink.hidden) providerLink.href = job.remote_url;
    if (cancelError !== lastCancelError) toast(cancelError, true);
  }
  lastCancelError = cancelError;
  paintLogs(job, running);
  const logLink = byId("openLogs");
  logLink.hidden = !job?.id;
  if (job?.id) logLink.href = "/api/jobs/" + encodeURIComponent(job.id) + "/logs";
  playback.speakers(job);
  if (view === "compare") playback.compare(job);
  if (view === "history") paintHistory();
  tick();
  refreshActions();
}

function tick() {
  const job = state.job;
  const running = ACTIVE.has(job?.status);
  const sincePoll = Math.max(0, (performance.now() - lastPoll) / 1000);
  const seconds = (Number(job?.seconds) || 0) + (running ? sincePoll : 0);
  if (running) fill(byId("elapsed"), timecode(seconds));
  let kind = "off";
  let label = "GPU Off";
  const gpu = job?.gpu_state;
  if (gpu === "unconfirmed") {
    label = "Check GPU";
    kind = "unconfirmed";
  } else if (running && (gpu === "waking" || gpu === "queued" || (!gpu && job.status === "queued"))) {
    const early = job.gpu_state_since && job.started_at ? job.gpu_state_since - job.started_at : 0;
    label = "Waking T4... " + Math.max(0, Math.floor(seconds - early)) + "s";
    kind = "waking";
  } else if ((gpu === "idle" || (!gpu && !running && job?.status === "done")) && job.auto_stop_seconds_left > 0) {
    const remaining = Math.max(0, Math.ceil(job.auto_stop_seconds_left - sincePoll));
    label = remaining ? "Auto-Stop in " + remaining + "s" : "Stopping GPU...";
    kind = "idle";
  } else if (running && (gpu === "active" || gpu === "stopping" || (!gpu && job.backend !== "dry"))) {
    label = gpu === "stopping" || job.cancel_requested ? "Stopping GPU..." : "GPU Active";
    kind = "active";
  }
  byId("gpuPill").dataset.state = kind;
  fill(byId("gpuText"), label);
  if (running) {
    byId("pipelineGpu").dataset.state = kind;
    fill(byId("pipelineGpuText"), kind === "waking" ? "Waking T4" : kind === "idle" ? "GPU idle" : label);
  }
  if (announcedGpu !== kind) {
    announcedGpu = kind;
    fill(byId("gpuAnnouncement"), kind === "waking" ? "Waking T4 GPU" : kind === "idle" ? "GPU idle; auto-stop timer is running" : label);
  }
}

function paintHistory() {
  const job = state.job;
  const key = JSON.stringify([job?.id, job?.status, job?.error, job?.cancelled, job?.outputs]);
  if (key === lastHistory) return;
  lastHistory = key;
  const box = byId("historyBody");
  if (!job?.id) {
    box.replaceChildren(emptyState("history", "No runs yet", "Start a dub to see the latest run here."));
    return;
  }
  const row = element("article", "history-row");
  const details = element("div");
  const title = safeText(job.label || job.id);
  const takeName = ENGINE_NAME[job.settings?.tts_engine] || "Hindi dub";
  details.append(element("h3", "", title), element("p", "", takeName + " / " + (job.backend || "GPU") + " / " + timecode(job.seconds)));
  if (job.error && !job.cancelled) details.append(element("p", "", job.error));
  const status = element("span", "technical-tag status-tag", job.cancelled ? "Cancelled"
    : job.status === "done" ? "Complete" : job.status === "failed" ? "Failed" : "Running");
  status.dataset.state = job.cancelled ? "idle" : job.status === "running" ? "active" : job.status;
  row.append(details, status);
  const actions = element("div", "exports");
  const open = element("button", "button compact", job.status === "done" ? "View in Studio" : "Open live session");
  open.type = "button";
  open.addEventListener("click", () => setView("studio"));
  const logs = link("/api/jobs/" + encodeURIComponent(job.id) + "/logs", "Full log", "external", false);
  logs.target = "_blank";
  logs.rel = "noopener";
  actions.append(open, logs);
  box.replaceChildren(row, actions);
}

async function loadState() {
  if (pollRunning) return;
  pollRunning = true;
  const requestVersion = revision;
  try {
    const data = await api("/api/state", { signal: AbortSignal.timeout(8000) });
    if (requestVersion !== revision) return;
    state.connected = true;
    connectionLost = false;
    settings.build(data.schema);
    if (data.settings && !settingsPending && !chatWaiting) {
      state.settings = data.settings;
      settings.paint(state.settings);
    }
    backendSetup(data);
    showJob(data.job);
  } catch {
    state.connected = false;
    fill(byId("backendNote"), "Studio connection lost. Retrying...");
    if (!connectionLost) toast("Could not reach AniDub Studio. Retrying...", true);
    connectionLost = true;
    refreshActions();
  } finally {
    pollRunning = false;
  }
}

byId("startBtn").addEventListener("click", async () => {
  if (byId("startBtn").getAttribute("aria-disabled") === "true") return;
  state.starting = true;
  revision++;
  refreshActions();
  try {
    const result = await post("/api/jobs", { source: source.path, settings: state.settings });
    revision++;
    showJob(result.job);
    if (view === "studio" && !byId("cancelBtn").hidden) {
      byId("cancelBtn").scrollIntoView({ block: "nearest" });
      byId("cancelBtn").focus({ preventScroll: true });
    }
    toast("Dubbing job started.");
  } catch (error) {
    toast(error.message || "Could not start the job.", true);
  } finally {
    state.starting = false;
    refreshActions();
    loadState();
  }
});

byId("cancelBtn").addEventListener("click", async () => {
  if (state.cancelling || !ACTIVE.has(state.job?.status)) return;
  const jobId = state.job.id;
  state.cancelling = true;
  refreshActions();
  try {
    const result = await post("/api/jobs/cancel?job_id=" + encodeURIComponent(jobId));
    if (!result.ok) throw new Error("Could not request cancellation.");
    revision++;
    if (state.job?.id === jobId && ACTIVE.has(state.job.status)) {
      showJob({ ...state.job, cancel_requested: true });
    }
    toast("Cancellation requested.");
  } catch (error) {
    toast(error.message || "Could not cancel the job.", true);
  } finally {
    state.cancelling = false;
    refreshActions();
    loadState();
  }
});

function copyWithoutClipboard(text) {
  const field = element("textarea", "sr-only");
  field.value = text;
  field.readOnly = true;
  document.body.append(field);
  field.focus({ preventScroll: true });
  field.select();
  try {
    return document.execCommand("copy");
  } finally {
    field.remove();
    byId("copyLogs").focus({ preventScroll: true });
  }
}

byId("copyLogs").addEventListener("click", async () => {
  if (!lastLogs) return;
  try {
    if (navigator.clipboard?.writeText) {
      try { await navigator.clipboard.writeText(lastLogs); }
      catch { if (!copyWithoutClipboard(lastLogs)) throw new Error("Clipboard unavailable"); }
    } else if (!copyWithoutClipboard(lastLogs)) {
      throw new Error("Clipboard unavailable");
    }
    toast("Logs copied.");
  } catch {
    toast("Could not copy logs. Open Full log to copy them.", true);
  }
});

byId("chooseCompare").addEventListener("click", async () => {
  setView("studio");
  await saveSettings({ tts_engine: "all" });
  document.querySelector('input[name="engine"][value="all"]').focus();
});

function appendMessage(text, type) {
  const message = element("div", "message " + type + "-message");
  if (text) message.append(element("p", "", text));
  const chat = byId("chatBody");
  chat.append(message);
  chat.scrollTop = chat.scrollHeight;
  return message;
}

function paintChatButtons(busy) {
  byId("chatSend").disabled = busy;
  byId("suggestions").querySelectorAll("button").forEach((button) => { button.disabled = busy; });
  refreshActions();
}

async function sendChat(text) {
  const message = text.trim();
  if (chatWaiting || !message) return;
  chatWaiting = true;
  paintChatButtons(true);
  byId("chatInput").value = "";
  appendMessage(safeText(message) || "Message sent.", "user");
  const thinking = appendMessage("", "assistant");
  thinking.classList.add("thinking");
  const bars = element("span", "thinking-bars");
  bars.setAttribute("aria-hidden", "true");
  bars.append(element("i"), element("i"), element("i"));
  thinking.append(bars, element("span", "", "Thinking..."));
  try {
    await settingsQueue;
    const prior = { ...state.settings };
    const data = await post("/api/chat", { message });
    const diffs = Object.entries(data.changed || {}).map(([key, value]) => [key, data.values?.[key] ?? value]);
    state.settings = data.values || { ...state.settings, ...Object.fromEntries(diffs) };
    revision++;
    settings.paint(state.settings, true);
    configureSource();
    thinking.remove();
    const reply = data.source === "fallback"
      ? diffs.length ? "I applied the available settings. They will be used for the next dub."
        : "The assistant is unavailable. You can still change settings in Studio."
      : safeText(data.reply) || (diffs.length ? "These settings will be used for the next dub." : "The assistant sent an empty reply.");
    const answer = appendMessage(reply, "assistant");
    const changes = diffs.filter(([key, value]) => prior[key] !== value);
    if (changes.length) {
      const badges = element("div", "changed-list");
      const title = element("strong", "updated-label");
      title.append(icon("check"), document.createTextNode("Settings Updated"));
      badges.append(title);
      for (const [key, value] of changes) badges.append(element("span", "setting-change mono", settingChange(key, prior[key], value)));
      answer.append(badges);
      byId("chatBody").scrollTop = byId("chatBody").scrollHeight;
    }
  } catch (error) {
    thinking.remove();
    appendMessage("The settings assistant could not reply. Try again in a moment.", "assistant");
    toast(error.message || "Chat request failed.", true);
  } finally {
    chatWaiting = false;
    paintChatButtons(false);
    loadState();
  }
}

byId("chatForm").addEventListener("submit", (event) => {
  event.preventDefault();
  sendChat(byId("chatInput").value);
});
byId("suggestions").addEventListener("click", (event) => {
  const message = event.target.closest("button")?.dataset.message;
  if (message) sendChat(message);
});

refreshActions();
loadState();
setInterval(loadState, 1600);
setInterval(tick, 250);
