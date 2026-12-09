export const byId = (id) => document.getElementById(id);

export function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = safeText(text);
  return node;
}

export function icon(name) {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  const use = document.createElementNS(ns, "use");
  svg.setAttribute("class", "icon");
  svg.setAttribute("aria-hidden", "true");
  use.setAttribute("href", "#i-" + name);
  svg.append(use);
  return svg;
}

export function safeText(value) {
  return String(value ?? "").replace(/[^\x09\x0A\x0D\x20-\x7E]+/g, " ").trim();
}

export function fill(node, value) {
  const text = safeText(value);
  if (node.textContent !== text) node.textContent = text;
}

export function timecode(value) {
  const seconds = Math.max(0, Math.floor(Number(value) || 0));
  return String(Math.floor(seconds / 60)).padStart(2, "0") + ":" + String(seconds % 60).padStart(2, "0");
}

function showToast(message, tone) {
  const list = byId("toasts");
  const note = element("div", "toast");
  const guidance = tone === "guidance";
  note.dataset.error = String(tone === "error");
  if (guidance) {
    note.classList.add("guidance-note");
    list.querySelector(".guidance-note")?.remove();
  }
  note.append(icon(guidance ? "info" : tone === "error" ? "alert" : "check"), element("span", "", message));
  list.append(note);
  while (list.childElementCount > 3) list.firstElementChild.remove();
  setTimeout(() => note.classList.add("leaving"), 3100);
  setTimeout(() => note.remove(), 3350);
}

export function toast(message, error = false) {
  showToast(message, error ? "error" : "success");
}

export function guidanceToast(message) {
  showToast(message, "guidance");
}

export function setupGuidance(note, announcement) {
  const copy = element("span");
  note.append(icon("info"), copy);
  let restore;

  function clear() {
    restore?.();
    restore = undefined;
    note.hidden = true;
    fill(announcement, "");
  }

  function show(message, target, { surface = target, scope = surface, invalid = false, scrollTarget = surface } = {}) {
    clear();
    const previous = target.getAttribute("aria-describedby") || "";
    target.setAttribute("aria-describedby", [previous, note.id].filter(Boolean).join(" "));
    if (invalid) target.setAttribute("aria-invalid", "true");
    fill(copy, message);
    note.hidden = false;
    surface.classList.add("is-guided");

    const cleanup = new AbortController();
    restore = () => {
      cleanup.abort();
      if (previous) target.setAttribute("aria-describedby", previous);
      else target.removeAttribute("aria-describedby");
      if (invalid) target.removeAttribute("aria-invalid");
      surface.classList.remove("is-guided");
    };
    for (const event of ["pointerdown", "keydown", "input", "change"]) {
      scope.addEventListener(event, clear, { signal: cleanup.signal });
    }

    const focused = document.activeElement === target;
    target.focus({ preventScroll: true });
    if (focused) fill(announcement, message);
    const reduced = document.documentElement.dataset.motion === "reduced" || matchMedia("(prefers-reduced-motion: reduce)").matches;
    scrollTarget.scrollIntoView({ behavior: reduced ? "auto" : "smooth", block: "nearest", inline: "nearest" });
  }

  return { clear, show };
}

export async function api(path, options) {
  const response = await fetch(path, { cache: "no-store", ...options });
  const result = await response.json().catch(() => ({}));
  if (!response.ok) {
    const detail = result.detail || result.error;
    throw new Error(typeof detail === "string" ? safeText(detail) : "Request failed (HTTP " + response.status + ").");
  }
  return result;
}

export function post(path, payload) {
  return api(path, {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload || {}),
  });
}

export function link(url, label, glyph = "download", download = true) {
  const anchor = element("a", "button compact");
  anchor.href = url;
  if (download) anchor.download = "";
  anchor.append(icon(glyph), document.createTextNode(label));
  return anchor;
}

export function mediaUrl(value) {
  try {
    const parsed = new URL(value);
    if (!["http:", "https:"].includes(parsed.protocol) || parsed.username || parsed.password) return "";
    return parsed.href;
  } catch { return ""; }
}

export function outputUrl(value) {
  if (typeof value !== "string" || !value.startsWith("/api/jobs/")) return "";
  return value;
}

export const ENGINE_NAME = {
  chatterbox: "Chatterbox", voxcpm2: "VoxCPM2", omnivoice: "OmniVoice", all: "Compare All 3",
};

const FIELDS = [
  ["source_lang", "Source Language", "Choose the dialogue language or detect it automatically."],
  ["exaggeration", "Exaggeration", "Higher values give the voice more expression.", .05],
  ["cfg_weight", "CFG Weight", "Controls how closely VoxCPM2 follows its reference voice.", .05],
  ["bgm_duck_db", "BGM Ducking", "Lower values quiet the original voices under the dub.", 1, " dB"],
  ["max_segments", "Max Segments", "Set 0 to dub every segment; use a limit for a short test."],
  ["speed_max", "Max Voice Speed", "Limits how much voices can speed up to fit the scene.", .05, "x"],
  ["auto_stop_minutes", "Auto-Stop Timer", "Stops Lightning after this much idle time.", 1, " min"],
];
const LANGUAGES = { auto: "Auto detect", ja: "Japanese", zh: "Chinese", en: "English" };
const LANGUAGE_PILLS = { auto: "Auto", ja: "JA", zh: "ZH", en: "EN" };
const LABELS = { tts_engine: "Voice Engine", ...Object.fromEntries(FIELDS.map(([key, label]) => [key, label])) };

export function settingChange(key, before, after) {
  const names = key === "tts_engine" ? ENGINE_NAME : key === "source_lang" ? LANGUAGES : {};
  const from = before === undefined ? "Previous" : Object.hasOwn(names, before) ? names[before] : before;
  const to = Object.hasOwn(names, after) ? names[after] : after;
  return (Object.hasOwn(LABELS, key) ? LABELS[key] : key) + ": " + from + " -> " + to;
}

function languageSetting(key, label, description, field, onSave) {
  const row = element("fieldset", "setting language-setting");
  row.id = "setting-" + key;
  const help = element("p", "", description);
  help.id = row.id + "-help";
  row.setAttribute("aria-describedby", help.id);
  const group = element("div", "language-pills");
  const radios = [];
  for (const [value, shortLabel] of Object.entries(LANGUAGE_PILLS)) {
    if (!field.choices?.includes(value)) continue;
    const pill = element("label", "language-pill");
    const radio = element("input");
    radio.type = "radio";
    radio.name = key;
    radio.value = value;
    radio.setAttribute("aria-label", value === "auto" ? LANGUAGES[value] : shortLabel + " - " + LANGUAGES[value]);
    radio.addEventListener("change", () => { if (radio.checked) onSave({ [key]: value }); });
    radios.push(radio);
    pill.append(radio, element("span", "", shortLabel));
    group.append(pill);
  }
  row.append(element("legend", "setting-name", label), group, help);
  return { row, paint: (value) => { for (const radio of radios) radio.checked = radio.value === value; } };
}

function numericSetting(key, label, description, field, step, unit, onSave) {
  const row = element("div", "setting");
  const labelRow = element("div", "setting-label");
  const name = element("label", "setting-name", label);
  const help = element("p", "", description);
  const control = element("input");
  control.id = "setting-" + key;
  control.name = key;
  control.type = step ? "range" : "number";
  control.min = field.min;
  control.max = field.max;
  control.step = step || 1;
  control.inputMode = step ? "decimal" : "numeric";
  control.required = true;
  name.htmlFor = control.id;
  help.id = control.id + "-help";
  control.setAttribute("aria-describedby", help.id);
  labelRow.append(name);

  const face = element("div", step ? "fader" : "number-stepper");
  const readout = step ? element("span", "fader-value mono") : null;
  const error = step ? null : element("p", "guidance-note");
  const numberHint = "Enter a whole number from " + field.min + " to " + field.max + ".";
  const paintValue = () => {
    if (!readout) return;
    const value = control.valueAsNumber;
    const fraction = (value - Number(control.min)) / (Number(control.max) - Number(control.min));
    const text = value + (unit || "");
    face.style.setProperty("--fader-fill", Number.isFinite(fraction) ? fraction : 0);
    fill(readout, text);
    if (unit) control.setAttribute("aria-valuetext", text);
  };
  const validateNumber = (invalid) => {
    if (!error) return;
    fill(error.lastElementChild, invalid ? numberHint : "");
    error.hidden = !invalid;
    if (invalid) control.setAttribute("aria-invalid", "true");
    else control.removeAttribute("aria-invalid");
    control.setAttribute("aria-describedby", invalid ? help.id + " " + error.id : help.id);
  };
  const commit = () => {
    const valid = control.validity.valid;
    validateNumber(!valid);
    if (valid) onSave({ [key]: control.valueAsNumber });
  };

  if (readout) {
    readout.setAttribute("aria-hidden", "true");
    labelRow.append(readout);
    const rail = element("span", "fader-rail");
    rail.setAttribute("aria-hidden", "true");
    face.append(rail, control);
  } else {
    const stepButton = (direction) => {
      const button = element("button", "number-step-button");
      button.type = "button";
      button.setAttribute("aria-label", (direction < 0 ? "Decrease " : "Increase ") + label.toLowerCase());
      button.append(icon(direction < 0 ? "minus" : "plus"));
      button.addEventListener("click", () => {
        const prior = control.value;
        if (direction < 0) control.stepDown();
        else control.stepUp();
        if (control.value !== prior || !control.validity.valid) commit();
        else guidanceToast(label + " is already at its " + (direction < 0 ? "minimum." : "maximum."));
      });
      return button;
    };
    face.append(stepButton(-1), control, stepButton(1));
    error.id = control.id + "-error";
    error.hidden = true;
    error.setAttribute("role", "status");
    error.append(icon("info"), element("span"));
  }
  control.addEventListener("input", () => {
    paintValue();
    if (control.validity.valid) validateNumber(false);
  });
  control.addEventListener("change", commit);
  row.append(labelRow, face, help);
  if (error) row.append(error);
  return {
    row,
    paint(value, force) {
      if (!force && (document.activeElement === control || control.hasAttribute("aria-invalid"))) return;
      control.value = value;
      paintValue();
      validateNumber(false);
    },
  };
}

export function setupSettings(onSave) {
  const controls = new Map();
  let schemaReady = false;
  const engineRadios = [...document.querySelectorAll('input[name="engine"]')];
  for (const radio of engineRadios) {
    radio.addEventListener("change", () => onSave({ tts_engine: radio.value }));
  }

  function build(schema) {
    if (schemaReady || !schema) return;
    schemaReady = true;
    const body = byId("advBody");
    body.replaceChildren();
    for (const [key, label, description, step, unit] of FIELDS) {
      const field = schema[key];
      if (!field) continue;
      const setting = key === "source_lang" ? languageSetting(key, label, description, field, onSave)
        : numericSetting(key, label, description, field, step, unit, onSave);
      controls.set(key, setting.paint);
      body.append(setting.row);
    }
  }

  return {
    build,
    paint(settings, force = false) {
      for (const radio of engineRadios) radio.checked = radio.value === settings.tts_engine;
      for (const [key, paintValue] of controls) if (settings[key] !== undefined) paintValue(settings[key], force);
      fill(byId("idleSetting"), (settings.auto_stop_minutes || 2) + " min idle stop");
    },
  };
}
