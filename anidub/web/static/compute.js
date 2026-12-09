import { byId, fill } from "./controls.js?v=studio-finish";

const preferenceKey = "anidub-compute-backend";
const notebookPath = "/api/colab/notebook";

export function setupCompute(onChange) {
  const radios = [...byId("computeBackend").querySelectorAll('input[name="compute"]')];
  const note = byId("backendNote");
  const companion = byId("colabPanel");
  const download = byId("colabDownload");
  const unavailable = byId("colabUnavailable");
  let selected = "auto";
  let readiness;
  let notebook;
  try { selected = localStorage.getItem(preferenceKey) || selected; } catch { /* Storage can be disabled. */ }
  if (!radios.some(radio => radio.value === selected)) selected = "auto";

  function provider() {
    if (selected !== "auto") return selected;
    if (readiness?.ready) return "lightning";
    return readiness && readiness.detail !== "checking" ? "kaggle" : "";
  }

  function paint() {
    const effective = provider();
    fill(note, selected === "auto" ? effective === "lightning" ? "Using Lightning AI when available."
      : effective === "kaggle" ? "Lightning AI is unavailable. Auto will use Kaggle."
        : "Lightning AI first, with Kaggle as a fallback."
      : selected === "lightning" ? readiness && !readiness.ready && readiness.detail !== "checking"
        ? "Lightning AI is unavailable. Check your account or choose Auto."
        : "Use your Lightning AI studio."
      : selected === "kaggle" ? "Use your Kaggle GPU quota. Queue time may vary."
        : "Run the notebook in a separate Colab session.");
    companion.hidden = selected !== "colab";
    const available = notebook === notebookPath;
    download.hidden = !available;
    if (available) download.href = notebook;
    else download.removeAttribute("href");
    unavailable.hidden = available;
    fill(unavailable, notebook === undefined ? "Checking notebook availability..." : "The notebook is unavailable on this server.");
  }

  for (const radio of radios) {
    radio.checked = radio.value === selected;
    radio.addEventListener("change", () => {
      if (!radio.checked) return;
      selected = radio.value;
      try { localStorage.setItem(preferenceKey, selected); } catch { /* Keep the choice for this visit. */ }
      paint();
      onChange();
    });
  }
  paint();

  return {
    get selection() { return selected; },
    get provider() { return provider(); },
    focus() { radios.find(radio => radio.checked)?.focus(); },
    update(data) {
      readiness = data.lightning;
      notebook = data.studio_features?.colab_notebook_url ?? null;
      paint();
    },
  };
}
