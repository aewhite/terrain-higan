const sharedScripts = [
  "terrain-common.js",
  "refinement.js",
  "viewer-ui.js",
  "rendering.js",
  "globe-topology.js",
  "globe-mesh.js",
  "globe-tile-controller.js",
];

async function readModelBundle() {
  const response = await fetch("./assets/models/manifest.json", { cache: "no-store" });
  if (!response.ok) throw new Error(`Model manifest returned HTTP ${response.status}`);
  const { bundle } = await response.json();
  if (typeof bundle !== "string" || !/^[0-9a-f]{16}$/.test(bundle))
    throw new Error("Invalid model manifest");
  return bundle;
}

async function checkForUpdate(bundle) {
  if ((await readModelBundle()) === bundle) return false;
  TerrainHiGAN.notifyUpdate();
  return true;
}

function watchBundle(bundle) {
  let pending = false;
  const check = async () => {
    if (pending) return;
    pending = true;
    try {
      await checkForUpdate(bundle);
    } catch (error) {
      console.warn("Could not check model bundle:", error);
    } finally {
      pending = false;
    }
  };
  setInterval(check, 15000);
  addEventListener("focus", check);
  document.addEventListener("visibilitychange", () => {
    if (!document.hidden) check();
  });
}

function loadScript(url) {
  return new Promise((resolve, reject) => {
    const script = document.createElement("script");
    script.src = url;
    script.onload = resolve;
    script.onerror = () => reject(new Error(`Could not load ${url}`));
    document.body.append(script);
  });
}

export async function startViewer({ entry, scripts = [], modules = [], failureLabel }) {
  try {
    const bundle = await readModelBundle();
    const assetUrl = (file) => `./${file}?bundle=${bundle}`;
    globalThis.TerrainHiGAN = { bundle };
    document.getElementById("styles").href = assetUrl("styles.css");
    for (const file of [...sharedScripts, ...scripts]) await loadScript(assetUrl(file));
    for (const file of modules) await import(assetUrl(file));
    const { mountViewer } = await import(assetUrl(entry));
    // A deployment can change while the scripts are loading.
    if (await checkForUpdate(bundle)) return;
    mountViewer();
    const readout = document.getElementById("bundle");
    readout.textContent = bundle.slice(0, 8);
    readout.title = `Model bundle ${bundle}`;
    watchBundle(bundle);
  } catch (error) {
    const progress = document.getElementById("render-progress");
    progress.hidden = false;
    progress.dataset.state = "failed";
    progress.title = error.message;
    document.getElementById("render-progress-label").textContent =
      `Render failed: ${error.message}`;
    const indicator = document.getElementById("render-indicator");
    indicator.dataset.state = "failed";
    indicator.setAttribute("aria-label", failureLabel);
    indicator.title = error.message;
    console.error(error);
  }
}
