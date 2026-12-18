"use strict";
(() => {
  const refinement = new TerrainHiGAN.RefinementScheduler(document.getElementById("world"));
  TerrainHiGAN.refinement = refinement;
  const progress = document.getElementById("render-progress-value");
  const progressLabel = document.getElementById("render-progress-label");
  const progressPanel = document.getElementById("render-progress");
  const updateButton = document.getElementById("reload-viewer");
  let loadedTiles = 0,
    totalTiles = 0,
    preparing = false,
    renderFailed = false,
    renderError = "",
    phase = "Starting",
    updateAvailable = false;
  TerrainHiGAN.scalePixels = document.querySelector(".scale i").getBoundingClientRect().width;
  const drawProgress = () => {
    const ratio = totalTiles > 0 ? Math.min(1, loadedTiles / totalTiles) : 0;
    const ready = totalTiles > 0 && ratio === 1 && !preparing && !renderFailed;
    refinement.setBusy(!ready && !renderFailed);
    progressPanel.hidden = ready && !updateAvailable;
    progressPanel.title = renderError;
    updateButton.hidden = !updateAvailable && !renderFailed;
    updateButton.textContent = updateAvailable ? "Reload" : "Retry";
    if (loadedTiles > 0 || renderFailed) progress.value = ratio;
    else progress.removeAttribute("value");
    progressLabel.textContent = updateAvailable
      ? "Update available"
      : renderFailed
        ? /out of memory|allocation|bad_alloc/i.test(renderError)
          ? "Out of memory"
          : "Render failed"
        : ready
          ? "Ready"
          : (phase || "Generating") +
            (totalTiles > 0
              ? ` · ${Math.round(ratio * 100)}% · ${loadedTiles}/${totalTiles} tiles`
              : "");
    progressPanel.dataset.state = updateAvailable
      ? "update"
      : renderFailed
        ? "failed"
        : ready
          ? "ready"
          : "rendering";
    if (ready) phase = "";
  };
  TerrainHiGAN.setRenderProgress = (loaded, total, options = {}) => {
    loadedTiles = loaded;
    totalTiles = total;
    preparing = options.preparing ?? false;
    renderFailed = options.failed ?? false;
    if (!renderFailed) renderError = "";
    drawProgress();
  };
  TerrainHiGAN.setRenderError = (message) => {
    renderError = message;
    renderFailed = true;
    drawProgress();
  };
  TerrainHiGAN.setRenderPhase = (message) => {
    phase = message;
    drawProgress();
  };
  TerrainHiGAN.notifyUpdate = () => {
    updateAvailable = true;
    updateButton.hidden = false;
    drawProgress();
  };
  TerrainHiGAN.DEFAULT_EXAGGERATION = 5;
  TerrainHiGAN.readViewOption = (value, min, max, fallback) => {
    const number = Number(value);
    return value && Number.isInteger(number) && number >= min && number <= max ? number : fallback;
  };
  TerrainHiGAN.fillViewOptions = (select, min, max, selected, label) => {
    for (let value = min; value <= max; value++) {
      select.add(new Option(label(value), value, false, value === selected));
    }
  };
  TerrainHiGAN.bindShare = (viewParams) => {
    const button = document.getElementById("share");
    const status = document.getElementById("share-status");
    let resetFeedback;
    button.addEventListener("click", async () => {
      const url = new URL(location.href);
      url.hash = viewParams();
      try {
        await navigator.clipboard.writeText(url.href);
        button.dataset.copied = "";
        button.title = status.textContent = "Link copied";
        clearTimeout(resetFeedback);
        resetFeedback = setTimeout(() => {
          delete button.dataset.copied;
          button.title = "Share";
          status.textContent = "";
        }, 2000);
      } catch {
        window.prompt("Copy this link", url.href);
      }
    });
  };
  updateButton.addEventListener("click", () => location.reload());
  const mobile = TerrainHiGAN.isMobileDevice() || matchMedia("(pointer: coarse)").matches;
  document.body.classList.toggle("mobile-ui", mobile);
  TerrainHiGAN.mobileView = mobile;
  const toggle = document.getElementById("toggle-controls");
  const setExpanded = (expanded) => {
    document.body.classList.toggle("controls-expanded", expanded);
    toggle.setAttribute("aria-expanded", String(expanded));
    toggle.setAttribute("aria-label", expanded ? "Hide controls" : "Show controls");
    toggle.title = expanded ? "Hide controls" : "Show controls";
    toggle.textContent = expanded ? "×" : "☰";
  };
  setExpanded(!mobile);
  toggle.addEventListener("click", () =>
    setExpanded(!document.body.classList.contains("controls-expanded")),
  );
  const fullscreen = document.getElementById("toggle-fullscreen");
  const element = document.documentElement;
  const activeFullscreen = () => document.fullscreenElement || document.webkitFullscreenElement;
  const fullscreenRequest = () =>
    element.requestFullscreen && document.fullscreenEnabled !== false
      ? element.requestFullscreen
      : document.webkitFullscreenEnabled !== false
        ? element.webkitRequestFullscreen
        : null;
  const canFullscreen = !!fullscreenRequest();
  fullscreen.hidden = !canFullscreen;
  const syncFullscreen = () => {
    const active = !!activeFullscreen();
    fullscreen.setAttribute("aria-pressed", String(active));
    const label = active ? "Exit fullscreen" : "Enter fullscreen";
    fullscreen.setAttribute("aria-label", label);
    fullscreen.title = label;
  };
  fullscreen.addEventListener("click", async () => {
    try {
      if (activeFullscreen()) {
        const exit = document.fullscreenElement
          ? document.exitFullscreen
          : document.webkitExitFullscreen;
        await exit.call(document);
      } else if (fullscreenRequest()) await fullscreenRequest().call(element);
      else fullscreen.hidden = true;
    } catch {
      fullscreen.hidden = true;
    }
    syncFullscreen();
  });
  document.addEventListener("fullscreenchange", syncFullscreen);
  document.addEventListener("webkitfullscreenchange", syncFullscreen);
  syncFullscreen();
})();
