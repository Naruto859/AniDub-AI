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

export function toast(message, error = false) {
  const list = byId("toasts");
  const note = element("div", "toast");
  note.dataset.error = String(error);
  note.append(icon(error ? "alert" : "check"), element("span", "", message));
  list.append(note);
  while (list.childElementCount > 3) list.firstElementChild.remove();
  setTimeout(() => note.classList.add("leaving"), 3100);
  setTimeout(() => note.remove(), 3350);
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
const LABELS = { tts_engine: "Voice Engine", ...Object.fromEntries(FIELDS.map(([key, label]) => [key, label])) };

export function settingChange(key, before, after) {
  const names = key === "tts_engine" ? ENGINE_NAME : key === "source_lang" ? LANGUAGES : {};
  const from = before === undefined ? "Previous" : Object.hasOwn(names, before) ? names[before] : before;
  const to = Object.hasOwn(names, after) ? names[after] : after;
  return (Object.hasOwn(LABELS, key) ? LABELS[key] : key) + ": " + from + " -> " + to;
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
      const row = element("div", "setting");
      const labelRow = element("div", "setting-label");
      const name = element("label", "", label);
      const help = element("p", "", description);
      const control = element(field.kind === "choice" ? "select" : "input");
      control.id = "setting-" + key;
      control.name = key;
      name.htmlFor = control.id;
      help.id = control.id + "-help";
      control.setAttribute("aria-describedby", help.id);
      labelRow.append(name);
      if (field.kind === "choice") {
        for (const value of field.choices || []) {
          const option = element("option", "", LANGUAGES[value] || value);
          option.value = value;
          control.append(option);
        }
      } else {
        control.type = step ? "range" : "number";
        control.min = field.min;
        control.max = field.max;
        control.step = step || 1;
        control.inputMode = step ? "decimal" : "numeric";
        control.required = true;
      }
      const valueLabel = step ? element("output", "mono") : null;
      if (valueLabel) {
        valueLabel.htmlFor = control.id;
        labelRow.append(valueLabel);
      }
      const paintValue = () => {
        if (valueLabel) fill(valueLabel, Number(control.value) + (unit || ""));
      };
      control.addEventListener("input", paintValue);
      control.addEventListener("change", () => {
        if (!control.checkValidity()) {
          control.reportValidity();
          return;
        }
        onSave({ [key]: field.kind === "choice" ? control.value : Number(control.value) });
      });
      controls.set(key, { control, paintValue });
      row.append(labelRow, control, help);
      body.append(row);
    }
  }

  return {
    build,
    paint(settings, force = false) {
      for (const radio of engineRadios) radio.checked = radio.value === settings.tts_engine;
      for (const [key, { control, paintValue }] of controls) {
        if ((force || document.activeElement !== control) && settings[key] !== undefined) {
          control.value = settings[key];
          paintValue();
        }
      }
      fill(byId("idleSetting"), (settings.auto_stop_minutes || 2) + " min idle stop");
    },
  };
}
