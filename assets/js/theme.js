// loaded without defer at the top of <head>, so the theme is set before the first paint
(() => {
  const root = document.documentElement, system = matchMedia("(prefers-color-scheme: dark)");
  const TEXT_SIZES = ["100", "115", "130", "90"];
  const saved = () => { try { return localStorage.getItem("theme"); } catch { return null; } };
  function apply() {
    const t = saved();
    root.dataset.mode = t === "dark-mode" ? "dark" : t === "light-mode" ? "light" : "auto";
    root.dataset.theme = root.dataset.mode === "auto" ? (system.matches ? "dark" : "light") : root.dataset.mode;
    document.querySelectorAll(".theme-toggle").forEach((b) => b.setAttribute("aria-label", `Theme: ${root.dataset.mode}`));
    let size = null;
    try { size = localStorage.getItem("text-size"); } catch {}
    root.dataset.text = TEXT_SIZES.includes(size) ? size : "100";
    document.querySelectorAll(".text-toggle").forEach((b) => b.setAttribute("aria-label", `Text size: ${root.dataset.text}%`));
    document.querySelectorAll(".tx-value").forEach((v) => { v.textContent = `${root.dataset.text}%`; });
  }
  system.addEventListener("change", apply);
  addEventListener("storage", apply);
  document.addEventListener("click", (e) => {
    if (e.target.closest(".theme-toggle")) {
      const next = { auto: "light-mode", light: "dark-mode" }[root.dataset.mode];
      try { next ? localStorage.setItem("theme", next) : localStorage.removeItem("theme"); } catch {}
    } else if (e.target.closest(".text-toggle")) {
      const next = TEXT_SIZES[(TEXT_SIZES.indexOf(root.dataset.text) + 1) % TEXT_SIZES.length];
      try { next === "100" ? localStorage.removeItem("text-size") : localStorage.setItem("text-size", next); } catch {}
    } else {
      return;
    }
    apply();
  });
  apply();
  document.addEventListener("DOMContentLoaded", apply);
})();
