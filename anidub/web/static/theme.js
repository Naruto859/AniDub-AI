(() => {
  const key = "anidub-theme";
  const motionKey = "anidub-reduce-motion";
  const system = matchMedia("(prefers-color-scheme: light)");
  const systemMotion = matchMedia("(prefers-reduced-motion: reduce)");
  const root = document.documentElement;
  let preferred;
  try {
    preferred = localStorage.getItem(key);
    if (localStorage.getItem(motionKey) === "true") root.dataset.motion = "reduced";
  } catch { /* Storage can be disabled. */ }
  let switching;

  function paint() {
    const theme = preferred === "dark" || preferred === "light"
      ? preferred : system.matches ? "light" : "dark";
    root.dataset.theme = theme;
    document.querySelector('meta[name="theme-color"]').content = theme === "dark" ? "#04130D" : "#F2F5F1";
    document.dispatchEvent(new Event("studioappearance"));
    const button = document.getElementById("themeBtn");
    if (button) {
      const label = theme === "dark" ? "Switch to light mode" : "Switch to dark mode";
      button.setAttribute("aria-label", label);
      button.title = label;
    }
  }

  paint();
  system.addEventListener("change", paint);
  document.addEventListener("DOMContentLoaded", () => {
    paint();
    document.getElementById("themeBtn").addEventListener("click", (event) => {
      preferred = (preferred || root.dataset.theme) === "dark" ? "light" : "dark";
      try { localStorage.setItem(key, preferred); } catch { /* Keep the choice for this visit. */ }
      if (switching) {
        switching.skipTransition();
        paint();
      } else if (document.startViewTransition && event.detail && !systemMotion.matches && root.dataset.motion !== "reduced") {
        switching = document.startViewTransition(paint);
        const clearSwitch = () => { switching = null; };
        switching.finished.then(clearSwitch, clearSwitch);
      } else {
        paint();
      }
    });
    const motion = document.getElementById("motionSetting");
    motion.checked = root.dataset.motion === "reduced";
    motion.addEventListener("change", () => {
      if (motion.checked) root.dataset.motion = "reduced";
      else delete root.dataset.motion;
      try { localStorage.setItem(motionKey, String(motion.checked)); } catch { /* Use the in-memory setting. */ }
      document.dispatchEvent(new Event("studioappearance"));
    });
  });
})();
