// loaded without defer at the top of <head>, so the theme is set before the first paint
(() => {
  const root = document.documentElement, system = matchMedia("(prefers-color-scheme: dark)");
  const TEXT_SIZES = ["90", "100", "110", "120", "135", "150"];
  const saved = () => { try { return localStorage.getItem("theme"); } catch { return null; } };
  function apply() {
    const t = saved();
    root.dataset.mode = t === "dark-mode" ? "dark" : t === "light-mode" ? "light" : "auto";
    root.dataset.theme = root.dataset.mode === "auto" ? (system.matches ? "dark" : "light") : root.dataset.mode;
    document.querySelectorAll(".theme-toggle").forEach((b) => b.setAttribute("aria-label", `Theme: ${root.dataset.mode}`));
    let size = null;
    try { size = localStorage.getItem("text-size"); } catch {}
    root.dataset.text = TEXT_SIZES.includes(size) ? size : "100";
    const i = TEXT_SIZES.indexOf(root.dataset.text);
    document.querySelectorAll(".tx-value").forEach((v) => { v.textContent = `${root.dataset.text}%`; });
    document.querySelectorAll(".tx-smaller").forEach((b) => { b.disabled = i === 0; });
    document.querySelectorAll(".tx-larger").forEach((b) => { b.disabled = i === TEXT_SIZES.length - 1; });
    document.querySelectorAll(".tx-reset").forEach((b) => { b.disabled = root.dataset.text === "100"; });
  }
  system.addEventListener("change", apply);
  addEventListener("storage", apply);
  document.addEventListener("click", (e) => {
    if (e.target.closest(".theme-toggle")) {
      const next = { auto: "light-mode", light: "dark-mode" }[root.dataset.mode];
      try { next ? localStorage.setItem("theme", next) : localStorage.removeItem("theme"); } catch {}
    } else if (e.target.closest(".tx-smaller, .tx-larger, .tx-reset")) {
      const i = TEXT_SIZES.indexOf(root.dataset.text);
      const next = e.target.closest(".tx-reset") ? "100" : TEXT_SIZES[Math.max(0, Math.min(TEXT_SIZES.length - 1, i + (e.target.closest(".tx-larger") ? 1 : -1)))];
      try { next === "100" ? localStorage.removeItem("text-size") : localStorage.setItem("text-size", next); } catch {}
    } else {
      return;
    }
    apply();
  });
  apply();
  document.addEventListener("DOMContentLoaded", apply);
})();
