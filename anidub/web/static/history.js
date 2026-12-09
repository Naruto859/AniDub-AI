import { api, byId, element, fill, icon, timecode, toast, ENGINE_NAME } from "./controls.js?v=studio-finish";
import { emptyState, playableTakes } from "./playback.js?v=studio-finish";

const providerNames = { lightning: "Lightning AI", kaggle: "Kaggle", dry: "Dry run" };
const statuses = { queued: "Queued", running: "Running", done: "Complete", failed: "Failed" };

function action(label, glyph) {
  const button = element("button", "button compact");
  button.type = "button";
  button.append(icon(glyph), element("span", "", label));
  return button;
}

export function setupHistory(playback, logs, openStudio) {
  const box = byId("historyBody");
  const more = byId("moreRuns");
  const cards = new Map();
  let latest;
  let supported = false;
  let archive = [];
  let next = null;
  let loadedFor;
  let loading = false;
  let watching;
  let serial = 0;

  function closeWatch() {
    if (!watching) return;
    const card = watching;
    watching = null;
    card.stopPlayback?.();
    card.player.hidden = true;
    card.watch.setAttribute("aria-expanded", "false");
    fill(card.watch.lastElementChild, "Watch");
  }

  function build(job) {
    const root = element("article", "history-card");
    const row = element("div", "history-row");
    const details = element("div");
    const title = element("h2");
    const meta = element("p");
    const error = element("p");
    details.append(title, meta, error);
    const status = element("span", "technical-tag status-tag");
    row.append(details, status);
    const actions = element("div", "exports history-actions");
    const watch = action("Watch", "play");
    const view = action("View in Studio", "clapperboard");
    const openLogs = action("Logs", "terminal");
    const player = element("div", "history-player");
    player.id = "history-player-" + ++serial;
    player.hidden = true;
    watch.setAttribute("aria-controls", player.id);
    watch.setAttribute("aria-expanded", "false");
    openLogs.setAttribute("aria-haspopup", "dialog");
    openLogs.setAttribute("aria-controls", "logsDialog");
    actions.append(watch, openLogs, view);
    root.append(row, actions, player);
    const card = { root, title, meta, error, status, watch, view, player, job };
    watch.addEventListener("click", () => {
      if (watching === card) return closeWatch();
      closeWatch();
      watching = card;
      player.hidden = false;
      card.stopPlayback = playback.history(player, card.job);
      watch.setAttribute("aria-expanded", "true");
      fill(watch.lastElementChild, "Hide Player");
    });
    openLogs.addEventListener("click", () => logs.open(openLogs, card.job));
    view.addEventListener("click", openStudio);
    return card;
  }

  function render() {
    const jobs = new Map([latest, ...archive].filter(job => job?.id).map(job => [job.id, job]));
    if (latest?.id) jobs.set(latest.id, latest);
    for (const [id, card] of cards) {
      if (jobs.has(id)) continue;
      if (watching === card) closeWatch();
      card.root.remove();
      cards.delete(id);
    }
    if (!jobs.size) {
      if (!box.childElementCount) {
        box.append(emptyState("history", "No runs yet", "Start a dub to see playback, downloads, and logs here."));
      }
      return;
    }
    box.querySelector(".empty-state")?.remove();
    let position = box.firstElementChild;
    for (const [id, job] of jobs) {
      let card = cards.get(id);
      if (!card) {
        card = build(job);
        cards.set(id, card);
      }
      card.job = job;
      fill(card.title, job.label || "Dubbing run");
      const engine = ENGINE_NAME[job.settings?.tts_engine] || "Hindi dub";
      fill(card.meta, engine + " / " + (providerNames[job.backend] || "GPU") + " / " + timecode(job.seconds));
      card.error.hidden = !job.error || job.cancelled;
      fill(card.error, job.error);
      fill(card.status, job.cancelled ? "Cancelled" : statuses[job.status] || "Unknown");
      card.status.dataset.state = job.cancelled ? "idle" : job.status === "running" || job.status === "queued" ? "active" : job.status;
      card.watch.hidden = !playableTakes(job).length;
      card.view.hidden = id !== latest?.id;
      if (card.root !== position) box.insertBefore(card.root, position);
      position = card.root.nextElementSibling;
    }
  }

  async function load(offset) {
    if (loading) return;
    loading = true;
    more.disabled = true;
    const id = latest?.id || "";
    try {
      const page = await api("/api/jobs?offset=" + offset, { signal: AbortSignal.timeout(6500) });
      if (id !== (latest?.id || "")) return;
      archive = offset ? archive.concat(page.jobs) : page.jobs;
      next = page.next_offset;
      loadedFor = id;
      render();
    } catch {
      loadedFor = id;
      next = offset;
      toast("Could not load run history. Try Load More Runs.", true);
    } finally {
      loading = false;
      more.disabled = false;
      more.hidden = next === null;
    }
  }

  function update(job, available) {
    if (available && latest?.id && latest.id !== job?.id && !archive.some(entry => entry.id === latest.id)) {
      archive.unshift(latest);
    }
    latest = job;
    supported = available;
    render();
    if (supported && loadedFor !== (latest?.id || "")) load(0);
  }

  more.addEventListener("click", () => { if (supported && next !== null) load(next); });
  return { enter: update, update, leave: closeWatch };
}
