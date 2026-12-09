import { byId, element, fill, safeText, setupGuidance } from "./controls.js?v=studio-finish";

const active = new Set(["queued", "running"]);
const logPath = (id) => "/api/jobs/" + encodeURIComponent(id) + "/logs";

export function setupLogs() {
  const dialog = byId("logsDialog");
  const body = byId("logBody");
  const copy = byId("copyLogs");
  const full = byId("openLogs");
  const terminal = byId("headerLogs");
  const pipeline = byId("logsToggle");
  const guidance = setupGuidance(byId("logGuidance"), byId("logAnnouncement"));
  const cursor = element("span", "log-cursor");
  cursor.setAttribute("aria-hidden", "true");
  let latest;
  let historical;
  let features = {};
  let renderedId;
  let lines = [];
  let opener;
  let request;
  let fetched;
  let pointerOnBackdrop = false;

  function paint(rows, running, message) {
    const same = lines.length === rows.length && lines.every((line, index) => line === rows[index]);
    const scrollTop = body.scrollTop;
    const follow = body.scrollHeight - scrollTop - body.clientHeight < 28;
    cursor.remove();
    if (!rows.length) {
      fill(body, message);
    } else if (!same) {
      let overlap = Math.min(lines.length, rows.length);
      while (overlap && !lines.slice(-overlap).every((line, index) => line === rows[index])) overlap--;
      const removed = lines.length - overlap;
      const retained = overlap ? body.children[removed] : null;
      const anchor = retained?.offsetTop || 0;
      if (retained) {
        for (let index = 0; index < removed; index++) body.firstElementChild.remove();
      } else {
        body.replaceChildren();
      }
      const batch = document.createDocumentFragment();
      for (let index = overlap; index < rows.length; index++) {
        const fresh = running && index >= rows.length - 4;
        const row = element("span", fresh ? "log-line fresh" : "log-line", rows[index]);
        row.append("\n");
        batch.append(row);
      }
      body.append(batch);
      if (retained && !follow) body.scrollTop = Math.max(0, scrollTop - anchor + retained.offsetTop);
    }
    if (running) body.append(cursor);
    if (follow) body.scrollTop = body.scrollHeight;
    lines = rows;
    if (rows.length) guidance.clear();
    fill(byId("logCount"), rows.length + (rows.length === 1 ? " line" : " lines"));
  }

  function selection() {
    return !historical || historical.id === latest?.id ? latest : historical;
  }

  async function load(job, token, url) {
    const current = new AbortController();
    request = current;
    try {
      const signal = AbortSignal.any([current.signal, AbortSignal.timeout(6500)]);
      const response = await fetch(url, { cache: "no-store", signal });
      if (!response.ok) throw new Error("Could not load logs.");
      const content = await response.text();
      if (current.signal.aborted || !dialog.open || selection()?.id !== job.id) return;
      const rows = content.split(/\r?\n/).map(safeText).filter(Boolean);
      const running = active.has(selection()?.status);
      paint(rows, running, running ? "Waiting for the first log line..." : "No logs were saved for this run.");
      fetched = token;
    } catch {
      if (!current.signal.aborted && dialog.open && !lines.length) {
        paint([], active.has(selection()?.status), "Could not load logs. Try Full Log.");
      }
    } finally {
      if (request === current) request = null;
    }
  }

  function refresh() {
    if (!dialog.open) return;
    const job = selection();
    const id = job?.id || "";
    const running = active.has(job?.status);
    const preview = Array.isArray(job?.logs) ? job.logs.map(safeText) : [];
    const changed = id !== renderedId;
    if (changed) {
      guidance.clear();
      request?.abort();
      request = null;
      fetched = null;
      renderedId = id;
      lines = [];
      body.replaceChildren();
      fill(byId("logFeedback"), "");
      fill(byId("logsScope"), id ? job.label || id : "No dubbing run selected.");
    }
    dialog.dataset.running = String(running);
    const url = id ? logPath(id) + (features.full_logs ? "?full=true" : "") : "";
    full.hidden = !url;
    if (url) full.href = url;
    else full.removeAttribute("href");
    const needRequest = id && (features.full_logs || !Array.isArray(job.logs));
    if (changed || !needRequest) {
      paint(preview, running, !id ? "Start a dub to see its logs here."
        : running ? "Waiting for the first log line..." : "No logs were saved for this run.");
    }
    const token = JSON.stringify([id, running, preview]);
    if (needRequest && fetched !== token && !request) load(job, token, url);
  }

  function open(trigger, job = null) {
    if (dialog.open) return;
    opener = trigger;
    historical = job;
    renderedId = undefined;
    dialog.showModal();
    refresh();
    body.scrollTop = body.scrollHeight;
  }

  function backdrop(event) {
    const bounds = dialog.getBoundingClientRect();
    return event.target === dialog && (event.clientX < bounds.left || event.clientX >= bounds.right ||
      event.clientY < bounds.top || event.clientY >= bounds.bottom);
  }

  terminal.addEventListener("click", () => open(terminal));
  pipeline.addEventListener("click", () => open(pipeline));
  byId("closeLogs").addEventListener("click", () => dialog.close());
  dialog.addEventListener("pointerdown", (event) => { pointerOnBackdrop = backdrop(event); });
  dialog.addEventListener("click", (event) => {
    if (pointerOnBackdrop && backdrop(event)) dialog.close();
    pointerOnBackdrop = false;
  });
  dialog.addEventListener("close", () => {
    if (dialog.open) return;
    guidance.clear();
    request?.abort();
    request = null;
    if (opener?.isConnected && opener.getClientRects().length) opener.focus({ preventScroll: true });
    else terminal.focus({ preventScroll: true });
  });

  function copyFallback(text) {
    const field = element("textarea", "sr-only");
    field.value = text;
    field.readOnly = true;
    dialog.append(field);
    field.focus({ preventScroll: true });
    field.select();
    try { return document.execCommand("copy"); }
    finally {
      field.remove();
      if (dialog.open) copy.focus({ preventScroll: true });
    }
  }

  copy.addEventListener("click", async () => {
    if (!lines.length) {
      const job = selection();
      const message = !job?.id ? "Start a dub to create logs you can copy."
        : active.has(job.status) ? "You can copy logs once the first line appears."
          : "There are no log lines to copy for this run.";
      guidance.show(message, body);
      return;
    }
    const text = lines.join("\n");
    try {
      if (navigator.clipboard?.writeText) {
        try { await navigator.clipboard.writeText(text); }
        catch { if (!copyFallback(text)) throw new Error("Clipboard unavailable"); }
      } else if (!copyFallback(text)) throw new Error("Clipboard unavailable");
      fill(byId("logFeedback"), "Logs copied.");
    } catch {
      fill(byId("logFeedback"), "Could not copy. Open Full Log to copy the text.");
    }
  });

  return {
    open,
    update(job, capabilities) {
      latest = job;
      features = capabilities || {};
      const running = active.has(job?.status);
      const failed = job?.status === "failed" && !job.cancelled && job.error !== "cancelled";
      terminal.dataset.state = running ? "running" : failed ? "failed" : "idle";
      fill(byId("headerLogsStatus"), running ? "Current run active" : failed ? "Latest run failed" : "");
      pipeline.hidden = !job?.id;
      refresh();
    },
  };
}
