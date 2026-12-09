import { element } from "./controls.js?v=studio-finish";

const reduced = matchMedia("(prefers-reduced-motion: reduce)");
let audioContext;

export function setupSpectrum() {
  const root = element("div", "spectrum");
  root.setAttribute("aria-hidden", "true");
  const canvas = element("canvas");
  canvas.width = 432;
  canvas.height = 36;
  root.append(element("span", "mono", "AUDIO"), canvas);
  const pen = canvas.getContext("2d");
  const events = new AbortController();
  const graphs = new Map();
  let current;
  let frame = 0;
  let nextDraw = 0;
  let ink = "";
  let onScreen = true;

  function draw(data) {
    if (!pen) return;
    pen.clearRect(0, 0, canvas.width, canvas.height);
    pen.fillStyle = ink;
    const count = 36;
    for (let index = 0; index < count; index++) {
      const ratio = index / (count - 1);
      const bin = 1 + Math.floor(61 * ratio ** 2);
      const level = data ? Math.max(data[bin], data[bin + 1] * .92) : 0;
      const height = 2 + level / 255 * 31;
      pen.globalAlpha = level > 0 ? .45 + level / 465 : .53;
      pen.fillRect(index * 12 + 2, Math.round((36 - height) / 2), 7, height);
    }
  }

  function pauseDisplay() {
    cancelAnimationFrame(frame);
    frame = 0;
    root.dataset.playing = "false";
    ink = getComputedStyle(root).color;
    draw();
  }

  function animate(timestamp) {
    if (timestamp >= nextDraw) {
      const graph = graphs.get(current);
      if (!graph) return pauseDisplay();
      graph.analyser.getByteFrequencyData(graph.values);
      draw(graph.values);
      nextDraw = timestamp + 1000 / 30;
    }
    frame = requestAnimationFrame(animate);
  }

  function isLive(media) {
    return media && media === current && !media.paused && !media.ended && media.readyState >= 3 &&
      !events.signal.aborted && !document.hidden;
  }

  function resumeDisplay() {
    if (frame || !isLive(current) || !graphs.has(current) || !onScreen || reduced.matches ||
        document.documentElement.dataset.motion === "reduced") return;
    root.dataset.playing = "true";
    ink = getComputedStyle(root).color;
    nextDraw = 0;
    frame = requestAnimationFrame(animate);
  }

  async function play(media) {
    current = media;
    if (!pen || reduced.matches || document.documentElement.dataset.motion === "reduced") return;
    try {
      const Constructor = window.AudioContext || window.webkitAudioContext;
      if (!Constructor) return;
      audioContext ||= new Constructor();
      if (audioContext.state !== "running") await audioContext.resume();
      // Only intercept native audio once the browser has allowed the audio graph to run.
      if (!isLive(media) || audioContext.state !== "running") return;
      if (!graphs.has(media)) {
        const analyser = audioContext.createAnalyser();
        analyser.fftSize = 128;
        analyser.smoothingTimeConstant = .65;
        const source = audioContext.createMediaElementSource(media);
        source.connect(analyser);
        analyser.connect(audioContext.destination);
        graphs.set(media, { source, analyser, values: new Uint8Array(analyser.frequencyBinCount) });
      }
      resumeDisplay();
    } catch {
      pauseDisplay();
    }
  }

  function attach(media) {
    const options = { signal: events.signal };
    media.addEventListener("playing", () => play(media), options);
    for (const name of ["pause", "ended", "waiting", "error"]) {
      media.addEventListener(name, () => { if (current === media) pauseDisplay(); }, options);
    }
  }

  function refresh() {
    pauseDisplay();
    if (isLive(current)) play(current);
  }
  document.addEventListener("visibilitychange", refresh, { signal: events.signal });
  document.addEventListener("studioappearance", refresh, { signal: events.signal });
  reduced.addEventListener("change", refresh, { signal: events.signal });
  const visibility = new IntersectionObserver(([entry]) => {
    onScreen = entry.isIntersecting;
    if (onScreen) refresh();
    else pauseDisplay();
  });
  visibility.observe(root);
  queueMicrotask(pauseDisplay);

  return {
    root, attach,
    destroy() {
      events.abort();
      visibility.disconnect();
      pauseDisplay();
      for (const { source, analyser } of graphs.values()) {
        source.disconnect();
        analyser.disconnect();
      }
      graphs.clear();
    },
  };
}

export function attachBuffer(frame, media) {
  const notice = element("div", "playback-buffer");
  notice.hidden = true;
  notice.setAttribute("aria-hidden", "true");
  const wave = element("span", "thinking-bars");
  wave.append(element("i"), element("i"), element("i"));
  notice.append(wave, element("span", "", "Buffering..."));
  frame.append(notice);
  let wait;
  let owner;

  function clear(player) {
    if (owner && owner !== player) return;
    clearTimeout(wait);
    notice.hidden = true;
    owner = null;
  }
  for (const player of media) {
    player.addEventListener("waiting", () => {
      clearTimeout(wait);
      owner = player;
      wait = setTimeout(() => {
        if (!player.paused && !player.hidden && player.isConnected) notice.hidden = false;
      }, 140);
    });
    for (const name of ["playing", "canplay", "pause", "ended", "error"]) {
      player.addEventListener(name, () => clear(player));
    }
  }
}
