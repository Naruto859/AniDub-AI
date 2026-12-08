(() => {
  const key = "anidub-theme";
  const system = matchMedia("(prefers-color-scheme: light)");
  const root = document.documentElement;
  let preferred;
  try { preferred = localStorage.getItem(key); } catch { /* Storage can be disabled. */ }

  function paint() {
    const theme = preferred === "dark" || preferred === "light"
      ? preferred : system.matches ? "light" : "dark";
    root.dataset.theme = theme;
    document.querySelector('meta[name="theme-color"]').content = theme === "dark" ? "#06110C" : "#F7F6F2";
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
    document.getElementById("themeBtn").addEventListener("click", () => {
      preferred = root.dataset.theme === "dark" ? "light" : "dark";
      try { localStorage.setItem(key, preferred); } catch { /* Keep the choice for this visit. */ }
      paint();
    });
  });
})();
