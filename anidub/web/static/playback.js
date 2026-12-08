import { byId, element, fill, icon, link, outputUrl, toast, ENGINE_NAME } from "./controls.js?v=cinema";
import { attachBuffer, setupSpectrum } from "./spectrum.js?v=cinema";

export function emptyState(glyph, title, description) {
  const box = element("div", "empty-state");
  const mark = element("span", "section-icon");
  mark.append(icon(glyph));
  box.append(mark, element("strong", "", title), element("p", "", description));
  return box;
}

function engineLabel(key) {
  return Object.hasOwn(ENGINE_NAME, key) ? ENGINE_NAME[key] : "Hindi render";
}

function makeVideo(src, label) {
  const video = element("video");
  video.controls = true;
  video.playsInline = true;
  video.preload = "metadata";
  video.setAttribute("aria-label", label);
  video.src = src;
  return video;
}

let cueSource;
let cueText;

function captionText(url) {
  if (cueSource !== url) {
    cueSource = url;
    cueText = fetch(url).then(async (response) => {
      if (!response.ok || Number(response.headers.get("content-length")) > 1024 * 1024) return "";
      const source = (await response.text()).replace(/\r\n?/g, "\n").trim();
      if (source.length > 1024 * 1024) return "";
      const pattern = /^(\d{2,}:\d{2}:\d{2})[,.](\d{3}) --> (\d{2,}:\d{2}:\d{2})[,.](\d{3})(?: .*)?$/;
      const cues = [];
      for (const block of source.split(/\n[ \t]*\n/)) {
        const [, time, ...copy] = block.split("\n");
        const match = pattern.exec(time || "");
        if (match && copy.length) {
          const text = copy.join("\n").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
          cues.push(match[1] + "." + match[2] + " --> " + match[3] + "." + match[4] + "\n" + text);
        }
      }
      return cues.length ? "WEBVTT\n\n" + cues.join("\n\n") : "";
    }).catch(() => "");
  }
  return cueText;
}

async function addCaptions(video, url, signal) {
  const src = outputUrl(url);
  if (!src) return;
  const text = await captionText(src);
  if (!text || signal.aborted) return;
  const track = element("track");
  track.kind = "captions";
  track.label = "English";
  track.srclang = "en";
  track.src = URL.createObjectURL(new Blob([text], { type: "text/vtt" }));
  signal.addEventListener("abort", () => URL.revokeObjectURL(track.src), { once: true });
  video.append(track);
  if (video.dataset.captions === "true") track.track.mode = "showing";
}

function appendExports(box, take, subtitles) {
  const src = outputUrl(take?.video);
  const srt = outputUrl(take?.subtitles || subtitles);
  if (src) box.append(link(src, "MP4"));
  if (srt) {
    const download = link(srt, "SRT");
    download.setAttribute("aria-label", "Download English subtitles (SRT)");
    download.title = "Download English subtitles";
    box.append(download);
  }
}

function audioButton(text, selected) {
  const button = element("button", "", text);
  button.type = "button";
  button.setAttribute("aria-pressed", String(selected));
  return button;
}

export function jobTakes(job) {
  return job?.takes?.length ? job.takes : job?.outputs || [];
}

export function setupPlayback() {
  const emptyMonitor = byId("resultBody").firstElementChild;
  let renderingKey;
  let speakerKey;
  let compareKey;
  let sample = null;
  let sampleButton = null;
  let outputSpectrum;
  let compareSpectra = [];
  let outputCaptions;
  let compareCaptions;

  function pauseSample() {
    if (sample) sample.pause();
    sample = null;
    if (sampleButton) sampleButton.setAttribute("aria-pressed", "false");
    sampleButton = null;
  }

  function pause(except) {
    for (const player of document.querySelectorAll(".player-frame video, .take video, .take audio")) {
      if (player !== except) player.pause();
    }
    pauseSample();
  }

  function output(job) {
    const takes = jobTakes(job);
    const take = takes.find((item) => outputUrl(item.video));
    const originalSrc = outputUrl(job?.original_video);
    const key = JSON.stringify([job?.id, job?.status, originalSrc, takes, job?.subtitles]);
    if (key === renderingKey) return;
    renderingKey = key;
    const box = byId("resultBody");
    const tag = byId("outputTag");
    box.querySelectorAll("video").forEach((video) => video.pause());
    outputSpectrum?.destroy();
    outputCaptions?.abort();
    if (job?.status !== "done" || !take) {
      const working = ["queued", "running"].includes(job?.status);
      tag.dataset.state = working ? "active" : "idle";
      fill(tag, working ? "Rendering" : "Standby");
      fill(emptyMonitor.querySelector(".monitor-state"), working ? "RENDERING" : "STANDBY");
      fill(emptyMonitor.querySelector("#emptyOutputCopy"),
        working ? "Your dub will appear when this session finishes." : "Your dub and downloads will appear here.");
      box.replaceChildren(emptyMonitor);
      return;
    }
    tag.dataset.state = "done";
    fill(tag, "Ready");
    const frame = element("div", "player-frame");
    const hindi = makeVideo(take.video, "Hindi dubbed video");
    frame.append(hindi);
    hindi.addEventListener("play", () => pause(hindi));
    const original = originalSrc ? makeVideo(originalSrc, "Original video") : null;
    if (original) {
      original.hidden = true;
      original.addEventListener("play", () => pause(original));
      frame.append(original);
    }
    const videoTracks = original ? [hindi, original] : [hindi];
    outputSpectrum = setupSpectrum();
    outputCaptions = new AbortController();
    for (const track of videoTracks) {
      outputSpectrum.attach(track);
      addCaptions(track, take.subtitles || job.subtitles, outputCaptions.signal);
    }
    attachBuffer(frame, videoTracks);
    const toolbar = element("div", "player-toolbar");
    const switcher = element("div", "audio-switch");
    switcher.dataset.track = "hindi";
    switcher.setAttribute("role", "group");
    switcher.setAttribute("aria-label", "Playback audio");
    const originalButton = audioButton("Original", false);
    const hindiButton = audioButton("Hindi", true);
    originalButton.disabled = !original;
    switcher.append(originalButton, hindiButton);
    const exports = element("div", "exports");
    appendExports(exports, take, job.subtitles);
    toolbar.append(switcher, exports);
    const playbackNote = element("p", "player-note",
      original ? "Switch tracks at the same point in the scene." : "Original preview is unavailable for this run.");

    let active = hindi;
    let pending = null;
    let generation = 0;
    function select(target, animate) {
      if (!target || (active === target && !pending)) return;
      const snapshot = pending || {
        time: active.currentTime, playing: !active.paused && !active.ended,
        rate: active.playbackRate, volume: active.volume, muted: active.muted,
        captions: [...active.textTracks].some(track => track.mode === "showing"),
      };
      const change = ++generation;
      pending = snapshot;
      active.pause();
      active.hidden = true;
      active = target;
      active.hidden = false;
      switcher.dataset.track = target === hindi ? "hindi" : "original";
      switcher.dataset.slide = String(animate);
      originalButton.setAttribute("aria-pressed", String(target === original));
      hindiButton.setAttribute("aria-pressed", String(target === hindi));
      const apply = () => {
        if (change !== generation) return;
        pending = null;
        const end = Number.isFinite(target.duration) ? Math.max(0, target.duration - .05) : snapshot.time;
        target.currentTime = Math.min(snapshot.time, end);
        target.playbackRate = snapshot.rate;
        target.volume = snapshot.volume;
        target.muted = snapshot.muted;
        target.dataset.captions = String(snapshot.captions);
        if (target.textTracks[0]) target.textTracks[0].mode = snapshot.captions ? "showing" : "disabled";
        if (snapshot.playing && !frame.closest("[hidden]")) target.play().catch(() => {
          if (generation === change) fill(playbackNote, "Press play to resume at the same point.");
        });
      };
      fill(playbackNote, "Switch tracks at the same point in the scene.");
      if (target.readyState) apply();
      else {
        target.addEventListener("loadedmetadata", apply, { once: true });
        if (target.error) playerError(target);
      }
    }
    function playerError(player) {
      if (player !== active) return;
      pending = null;
      fill(playbackNote, player === original
        ? "This browser could not play the original. Switch back to Hindi."
        : "This browser could not play the Hindi render. You can download the MP4.");
    }
    originalButton.addEventListener("click", (event) => select(original, event.detail > 0));
    hindiButton.addEventListener("click", (event) => select(hindi, event.detail > 0));
    original?.addEventListener("error", () => playerError(original));
    hindi.addEventListener("error", () => playerError(hindi));
    box.replaceChildren(frame, outputSpectrum.root, toolbar, playbackNote);
  }

  function speakers(job) {
    const entries = job?.speakers || [];
    const key = JSON.stringify([job?.id, entries]);
    if (key === speakerKey) return;
    speakerKey = key;
    pauseSample();
    const box = byId("speakerBody");
    box.replaceChildren();
    byId("speakerPanel").hidden = !entries.length;
    for (const [index, speaker] of entries.entries()) {
      const label = speaker.label || "Speaker " + (index + 1);
      const count = Number(speaker.segment_count) || 0;
      const chip = element("div", "speaker-chip");
      chip.append(element("strong", "", label), element("span", "mono", count + (count === 1 ? " segment" : " segments")));
      const src = outputUrl(speaker.sample_url);
      if (src) {
        const switchSample = element("button", "icon-button sample-button");
        switchSample.type = "button";
        switchSample.setAttribute("aria-label", "Play sample for " + label);
        switchSample.setAttribute("aria-pressed", "false");
        switchSample.append(icon("play"));
        switchSample.addEventListener("click", () => {
          if (sampleButton === switchSample) return pauseSample();
          pause();
          const player = new Audio(src);
          sample = player;
          sampleButton = switchSample;
          switchSample.setAttribute("aria-pressed", "true");
          const finish = (failed) => {
            if (sample !== player) return;
            pauseSample();
            if (failed) toast("This speaker sample could not play.", true);
          };
          player.addEventListener("ended", () => finish(false), { once: true });
          player.addEventListener("error", () => finish(true), { once: true });
          player.play().catch(() => finish(true));
        });
        chip.append(switchSample);
      }
      box.append(chip);
    }
  }

  function compare(job) {
    const takes = jobTakes(job).filter((item) => outputUrl(item.video) || outputUrl(item.audio));
    const comparison = job?.settings?.tts_engine === "all" || takes.length > 1;
    const key = JSON.stringify([job?.id, job?.status, takes, job?.subtitles]);
    if (key === compareKey) return;
    compareKey = key;
    const box = byId("compareBody");
    box.querySelectorAll("video, audio").forEach((media) => media.pause());
    compareSpectra.forEach(spectrum => spectrum.destroy());
    compareSpectra = [];
    compareCaptions?.abort();
    fill(byId("takeCount"), (comparison ? takes.length : 0) + (comparison && takes.length === 1 ? " take" : " takes"));
    byId("chooseCompare").hidden = comparison && (job?.status === "done" || job?.status === "running");
    if (!comparison || !takes.length) {
      const running = comparison && ["queued", "running"].includes(job?.status);
      box.replaceChildren(emptyState("columns", running ? "Rendering voice takes" : "No comparison yet",
        running ? "The completed takes will appear here." : "Choose Compare All 3 in Studio, then start a dub."));
      return;
    }
    compareCaptions = new AbortController();
    const grid = element("div", "take-grid");
    takes.forEach((take) => {
      const tile = element("article", "take");
      const name = engineLabel(take.engine);
      const title = element("h3", "", name);
      title.translate = false;
      tile.append(title);
      const video = outputUrl(take.video);
      const audio = outputUrl(take.audio);
      if (video || audio) {
        const player = video ? makeVideo(video, name + " Hindi take") : element("audio");
        if (!video) {
          player.src = audio;
          player.controls = true;
          player.preload = "metadata";
          player.setAttribute("aria-label", name + " Hindi take");
        }
        player.addEventListener("play", () => pause(player));
        const spectrum = setupSpectrum();
        spectrum.attach(player);
        compareSpectra.push(spectrum);
        if (video) {
          const frame = element("div", "player-frame");
          frame.append(player);
          attachBuffer(frame, [player]);
          addCaptions(player, take.subtitles || job.subtitles, compareCaptions.signal);
          tile.append(frame);
        } else {
          tile.append(player);
        }
        tile.append(spectrum.root);
      }
      const exports = element("div", "exports");
      appendExports(exports, take, job.subtitles);
      tile.append(exports);
      grid.append(tile);
    });
    box.replaceChildren(grid);
  }

  return { output, speakers, compare, pause };
}
