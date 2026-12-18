"use strict";
(() => {
  const { DEFAULT_EXAGGERATION } = TerrainHiGAN;
  const {
    GlobeRenderer,
    GlobeTileController,
    GlobeWalk,
    WalkMinimap,
    WALK_CEILING,
    WALK_MAX_SPEED,
    MIN_GLOBE_LEVEL,
    MAX_GLOBE_LEVEL,
    RADIUS,
    GLOBE_VERSION,
    greatCircle,
  } = TerrainHiGAN.globe;
  const canvas = document.getElementById("world");
  const element = (id) => document.getElementById(id);
  const hash = new URLSearchParams(location.hash.slice(1));
  const numeric = (name, fallback) =>
    hash.has(name) && Number.isFinite(Number(hash.get(name))) ? Number(hash.get(name)) : fallback;
  const state = {
    seed: TerrainHiGAN.parseSeed().toString(),
    map: ["realistic", "elevation", "contour"].includes(hash.get("map"))
      ? hash.get("map")
      : "realistic",
    shadows: hash.get("shadows") !== "0",
    exaggeration: TerrainHiGAN.readViewOption(hash.get("relief"), 1, 10, DEFAULT_EXAGGERATION),
    maxModel: TerrainHiGAN.readViewOption(
      hash.get("maxModel"),
      MIN_GLOBE_LEVEL,
      MAX_GLOBE_LEVEL,
      MAX_GLOBE_LEVEL,
    ),
  };
  try {
    if (hash.has("seed")) state.seed = TerrainHiGAN.parseSeed(hash.get("seed")).toString();
  } catch {}
  let renderer,
    controller,
    walk,
    minimap,
    worker,
    renderFrame = 0,
    pointerFrame = 0,
    statsTimer = 0,
    urlTimer = 0,
    hudUpdated = 0,
    hudStatus = "";
  let pointer = null,
    pointerDown = null,
    measurementStart = null,
    measurementEnd = null;
  let readyTimer = 0;
  let initialGlobeReady = false,
    terrainUpdateTimer = 0,
    lastTerrainUpdate = -Infinity;
  const showStatus = (label, phase, detail = label) => {
    const indicator = element("render-indicator");
    const name = `Globe ${label.toLowerCase()}`;
    if (indicator.title !== detail) indicator.title = detail;
    if (indicator.dataset.state !== phase) indicator.dataset.state = phase;
    if (indicator.getAttribute("aria-label") !== name) indicator.setAttribute("aria-label", name);
  };
  const distanceLabel = (meters) =>
    meters >= 1000
      ? `${(meters / 1000).toLocaleString(undefined, { maximumFractionDigits: 2 })} km`
      : `${meters.toLocaleString(undefined, { maximumFractionDigits: 1 })} m`;
  const elevationLabel = (meters) => `${Math.round(meters).toLocaleString()} m`;
  const fail = (message) => {
    clearTimeout(readyTimer);
    showStatus("Error", "failed", message);
    TerrainHiGAN.setRenderError(message);
    console.error(message);
  };
  const viewParams = () => {
    const view = renderer.view();
    return new URLSearchParams({
      globe: GLOBE_VERSION,
      seed: state.seed,
      map: state.map,
      lat: String(view.latitude),
      lon: String(view.longitude),
      altitude: String(view.altitude),
      shadows: state.shadows ? "1" : "0",
      relief: state.exaggeration.toString(),
      maxModel: String(state.maxModel),
      up: renderer.camera.up.toArray().join(","),
      ...(walk?.active
        ? {
            mode: "walk",
            heading: walk.heading
              .toArray()
              .map((value) => value.toFixed(10))
              .join(","),
            pitch: walk.pitch.toFixed(6),
            speed: walk.requestedSpeed.toString(),
            anchor: walk.anchor
              .toArray()
              .map((value) => value.toFixed(10))
              .join(","),
            orbitRelief: walk.previousRelief.toString(),
          }
        : {}),
    });
  };
  const updateURL = () => {
    if (urlTimer && walk?.active) return;
    clearTimeout(urlTimer);
    urlTimer = setTimeout(() => {
      urlTimer = 0;
      const hash = `#${viewParams()}`;
      if (location.hash !== hash) history.replaceState(null, "", hash);
    }, 200);
    element("flat-link").href =
      `./#seed=${state.seed}&map=${state.map}&shadows=${Number(state.shadows)}&exaggeration=${state.exaggeration}&maxModel=${state.maxModel}`;
  };
  const updateMeasurement = () => {
    const preview =
      measurementStart && !measurementEnd && pointer
        ? renderer.surfacePick(pointer.x, pointer.y)
        : null;
    const end = measurementEnd || preview;
    renderer.measure(measurementStart, end, !measurementEnd);
    element("distance").textContent =
      measurementStart && end ? distanceLabel(greatCircle(measurementStart, end)) : "--";
    element("distance").parentElement.hidden = !measurementStart;
    element("clear-measurement").disabled = !measurementStart;
  };
  const clearMeasurement = () => {
    measurementStart = measurementEnd = null;
    updateMeasurement();
    renderer.draw();
  };
  const updatePointer = () => {
    if (!pointer) {
      element("elevation").textContent = "--";
      return;
    }
    const point = renderer.surfacePick(pointer.x, pointer.y);
    if (!point) {
      element("elevation").textContent = "--";
      return;
    }
    const height = renderer.sample(point, controller.display);
    element("elevation").textContent = height === null ? "Loading" : elevationLabel(height);
    element("elevation").title =
      height < 0 && state.map === "realistic"
        ? "Generated seabed elevation; water surface is at sea level"
        : "Generated terrain elevation";
  };
  const updateStats = () => {
    if (walk?.active) {
      for (const id of ["view-min", "view-max"]) element(id).textContent = "--";
      canvas.dataset.samples = 0;
      return;
    }
    const tiles = controller.display;
    let minimum = Infinity,
      maximum = -Infinity,
      count = 0;
    for (let row = 0; row < 18; row++)
      for (let column = 0; column < 28; column++) {
        const point = renderer.pick(
          ((column + 0.5) * innerWidth) / 28,
          ((row + 0.5) * innerHeight) / 18,
        );
        if (!point) continue;
        const value = renderer.sample(point, tiles);
        if (value === null) continue;
        minimum = Math.min(minimum, value);
        maximum = Math.max(maximum, value);
        count++;
      }
    const values = [minimum, maximum];
    ["view-min", "view-max"].forEach((id, index) => {
      element(id).textContent = count ? elevationLabel(values[index]) : "--";
      element(id).title = `${count} visible screen-ray samples; terrain heights include bathymetry`;
    });
    canvas.dataset.samples = count;
  };
  const updateView = () => {
    if (!renderer || !controller) return;
    cancelAnimationFrame(pointerFrame);
    pointerFrame = 0;
    const now = performance.now();
    renderer.meshBudgetMs = TerrainHiGAN.refinement.meshBudgetMs;
    const interacting =
      document.body.classList.contains("mobile-ui") && !walk.active && (pointerDown || pinch);
    clearTimeout(terrainUpdateTimer);
    if (
      !interacting ||
      (!controller.active && controller.sequence.length) ||
      now - lastTerrainUpdate >= 120
    ) {
      controller.update();
      lastTerrainUpdate = now;
    } else {
      // Continue the bounded mesh work between more expensive view selections.
      if (controller.selection?.key === renderer.selectionKey)
        renderer.show(controller.display, controller.patches);
      terrainUpdateTimer = setTimeout(queueView, 120 - (now - lastTerrainUpdate));
    }
    minimap?.draw();
    const hudState = `${walk.status}:${walk.mouseBound}:${walk.requestedSpeed}`;
    if (walk.active && !walk.paused && now - hudUpdated < 100 && hudStatus === hudState) {
      renderer.draw();
      return;
    }
    hudUpdated = now;
    hudStatus = hudState;
    state.exaggeration = renderer.exaggeration;
    element("exaggeration").value = state.exaggeration;
    element("exaggeration").disabled = walk.active;
    element("toggle-walk").disabled =
      !walk.active &&
      (state.maxModel < MAX_GLOBE_LEVEL || renderer.view().altitude >= WALK_CEILING);
    element("toggle-walk").textContent = walk.active ? "Exit walk" : "Walk";
    element("walk-controls").hidden = !walk.active;
    element("walk-hint").textContent = walk.active
      ? renderer.view().altitude < 0
        ? "Underwater"
        : "20 km detail · elevation-aware horizon"
      : walk.status !== "Paused"
        ? walk.status
        : renderer.view().altitude >= WALK_CEILING
          ? "Zoom below 20 km to walk"
          : "Mouse walk available";
    element("walk-status").textContent = walk.status;
    element("walk-mouse").textContent = walk.mouseBound ? "Bound" : "Free";
    element("walk-requested").textContent = `${walk.requestedSpeed.toFixed(1)} m/s`;
    element("walk-actual").textContent = `${walk.speed.toFixed(1)} m/s`;
    element("walk-ground").textContent = walk.waiting
      ? "Loading"
      : `${walk.aboveGround.toFixed(1)} m`;
    element("walk-speed").value = walk.requestedSpeed;
    element("pause-walk").textContent = walk.paused ? "Resume" : "Pause";
    element("pause-walk").disabled = !walk.prepared;
    document.body.classList.toggle("walk-active", walk.active);
    Object.assign(canvas.dataset, {
      walk: walk.active,
      walkPaused: walk.paused,
      walkMouseBound: walk.mouseBound,
      walkSpeed: walk.speed,
      walkAltitude: renderer.view().altitude,
      walkClearance: walk.aboveGround,
      walkWaiting: walk.waiting,
      walkPrepared: walk.prepared,
      walkSceneTiles: walk.selection?.leaves.length || 0,
    });
    element("altitude").textContent = distanceLabel(renderer.view().altitude);
    const first = renderer.pick(innerWidth / 2, innerHeight / 2);
    const second = renderer.pick(innerWidth / 2 + 1, innerHeight / 2);
    const scale = first && second ? greatCircle(first, second) : null;
    element("resolution").textContent = scale
      ? `${(scale / TerrainHiGAN.displayPixelRatio()).toLocaleString(undefined, { maximumFractionDigits: 2 })} m`
      : "--";
    element("scale-label").textContent = scale
      ? distanceLabel(scale * TerrainHiGAN.scalePixels)
      : "--";
    if (!interacting) {
      updatePointer();
      updateMeasurement();
    }
    renderer.draw();
    updateURL();
    clearTimeout(statsTimer);
    statsTimer = setTimeout(updateStats, 180);
  };
  const queueView = () => {
    if (renderFrame) return;
    renderFrame = requestAnimationFrame(() => {
      renderFrame = 0;
      updateView();
    });
  };
  const queuePointer = () => {
    if (renderFrame || pointerFrame) return;
    pointerFrame = requestAnimationFrame(() => {
      pointerFrame = 0;
      updatePointer();
      if (measurementStart && !measurementEnd) {
        updateMeasurement();
        renderer.draw();
      }
    });
  };
  renderer = new GlobeRenderer(canvas, queueView);
  renderer.map = state.map;
  renderer.shadows = state.shadows;
  renderer.exaggeration = state.exaggeration;
  renderer.setView(
    Math.max(-90, Math.min(90, numeric("lat", 20))),
    numeric("lon", -25),
    numeric("altitude", RADIUS * 2),
  );
  if (hash.has("up")) {
    const up = hash.get("up").split(",").map(Number);
    if (up.length === 3 && up.every(Number.isFinite) && Math.hypot(...up) > 0.5) {
      renderer.camera.up.set(...up).normalize();
      renderer.updateCamera();
    }
  }
  controller = new GlobeTileController(
    renderer,
    (data) => worker.postMessage(data),
    (status) => {
      if (status.error) {
        if (walk?.active) walk.pause();
        fail(status.error);
        return;
      }
      if (!initialGlobeReady && (status.previewReady || status.ready)) {
        initialGlobeReady = true;
        if (!status.ready) TerrainHiGAN.setRenderPhase("Refining");
      }
      renderer.setLoading(!initialGlobeReady && !walk?.active);
      if (renderer.meshPending && !controller.sequence.length)
        TerrainHiGAN.setRenderPhase("Refining");
      TerrainHiGAN.setRenderProgress(status.loaded, status.total, { preparing: status.preparing });
      if (status.ready) {
        if (!readyTimer)
          readyTimer = setTimeout(() => {
            readyTimer = 0;
            if (!controller.sequence.length && !controller.failed) showStatus("Ready", "ready");
          }, 300);
      } else {
        clearTimeout(readyTimer);
        readyTimer = 0;
        showStatus("Loading", "rendering");
      }
      element("visible-tiles").textContent = `${status.loaded} / ${status.total}`;
      const levels = controller.display.map((tile) => tile.level);
      if (levels.length) {
        const low = Math.min(...levels),
          high = Math.max(...levels);
        element("model").textContent =
          low === high ? TerrainHiGAN.modelName(high) : `z${low}–${high}${high > 10 ? "s" : ""}`;
        canvas.dataset.maxModelLevel = high;
      } else {
        element("model").textContent = "Loading";
        delete canvas.dataset.maxModelLevel;
      }
      canvas.dataset.visibleTiles = status.visible;
      canvas.dataset.cachedTiles = status.cached;
      canvas.dataset.ready = status.ready;
      canvas.dataset.meshPending = !!renderer.meshPending;
      canvas.dataset.previewReady = status.previewReady;
      canvas.dataset.renderStage = status.ready
        ? "ready"
        : initialGlobeReady
          ? "refining"
          : "preview";
      canvas.dataset.tileCapacity = status.capacity;
      canvas.dataset.targetModelLevel = status.targetLevel;
      canvas.dataset.samplePixels = status.samplePixels;
    },
  );
  controller.setMaxModel(state.maxModel);
  walk = new GlobeWalk(renderer, controller, queueView);
  walk.bindInput(canvas);
  minimap = new WalkMinimap(walk);
  element("toggle-walk").addEventListener("click", () => {
    if (element("experimental").hidden) return;
    clearMeasurement();
    if (walk.active) walk.exit();
    else walk.enter();
  });
  element("pause-walk").addEventListener("click", () => {
    if (walk.paused) walk.resume();
    else walk.pause();
    queueView();
  });
  element("walk-speed").addEventListener("input", () => {
    walk.requestedSpeed = Math.max(
      0,
      Math.min(WALK_MAX_SPEED, Number(element("walk-speed").value)),
    );
    queueView();
  });
  const startWorker = () => {
    initialGlobeReady = false;
    if (worker && !controller.failed) {
      worker.postMessage({ type: "reset" });
      controller.reset(state.seed);
      return;
    }
    worker?.terminate();
    const options = new URLSearchParams(location.search);
    options.set("mobile", TerrainHiGAN.mobileView ? "1" : "0");
    options.delete("workers");
    options.delete("threads");
    options.set("bundle", TerrainHiGAN.bundle);
    worker = new Worker(`./globe-worker.js?${options}`);
    TerrainHiGAN.refinement.setWorker(worker);
    worker.onerror = (event) => controller.fail(event.message || "Globe worker failed");
    worker.onmessage = ({ data }) => {
      if (data.type === "bundle-changed") {
        TerrainHiGAN.notifyUpdate();
        return;
      }
      if (data.type === "phase") {
        TerrainHiGAN.setRenderPhase(data.message);
        return;
      }
      if (data.type === "progress") {
        if (controller.failed || !controller.sequence.length) return;
        canvas.dataset.modelRuns = data.metrics.modelRuns;
        return;
      }
      if (controller.failed || data.id !== controller.active?.id) return;
      if (data.type === "tile") {
        controller.pipelineSize =
          !TerrainHiGAN.mobileView &&
          data.provider.name === "webgpu" &&
          new URLSearchParams(location.search).get("batch") !== "1"
            ? 3
            : 1;
        element("backend").textContent = data.provider.name === "wasm" ? "CPU / WASM" : "WebGPU";
        element("backend").title = data.provider.detail || "";
        element("threads").textContent =
          data.provider.name === "webgpu" ? "GPU queue" : "1 CPU thread";
        Object.assign(canvas.dataset, {
          modelRuns: data.metrics.modelRuns,
          cacheBytes: data.metrics.cacheBytes,
          cacheHits: data.metrics.cacheHits,
          maxParallelRuns: data.metrics.maxParallelRuns,
          maxBatchSize: data.metrics.maxBatchSize,
          batchedRuns: data.metrics.batchedRuns,
          inferenceBlocks: data.metrics.inferenceBlocks,
        });
      }
      controller.receive(data, false);
      queueView();
    };
    controller.reset(state.seed);
  };
  const selectPalette = () => {
    document
      .querySelectorAll("[data-map]")
      .forEach((button) =>
        button.setAttribute("aria-pressed", String(button.dataset.map === state.map)),
      );
    renderer.restyle(controller.tiles.values(), state.map, state.exaggeration, state.shadows);
    queueView();
  };
  document.querySelectorAll("[data-map]").forEach((button) =>
    button.addEventListener("click", () => {
      state.map = button.dataset.map;
      selectPalette();
    }),
  );
  TerrainHiGAN.fillViewOptions(element("exaggeration"), 1, 10, state.exaggeration, (value) =>
    value === 1 ? "Off (1×)" : `${value}×`,
  );
  TerrainHiGAN.fillViewOptions(
    element("max-model"),
    MIN_GLOBE_LEVEL,
    MAX_GLOBE_LEVEL,
    state.maxModel,
    (value) => `z${value}`,
  );
  TerrainHiGAN.bindShare(viewParams);
  element("shadows").checked = state.shadows;
  element("shadows").addEventListener("change", () => {
    state.shadows = element("shadows").checked;
    selectPalette();
  });
  element("exaggeration").addEventListener("change", () => {
    state.exaggeration = Number(element("exaggeration").value);
    selectPalette();
  });
  element("max-model").addEventListener("change", () => {
    const level = Number(element("max-model").value);
    if (walk.active && level < MAX_GLOBE_LEVEL) walk.exit();
    state.maxModel = level;
    controller.setMaxModel(level);
    queueView();
    updateURL();
  });
  const setSeed = (seed) => {
    if (walk.active) walk.pause();
    state.seed = seed;
    clearMeasurement();
    startWorker();
    queueView();
  };
  element("randomize").addEventListener("click", () => {
    const words = crypto.getRandomValues(new Uint32Array(2));
    setSeed(((BigInt(words[0]) << 32n) | BigInt(words[1])).toString());
  });
  const touches = new Map();
  let pinch = null;
  const touchGesture = () => {
    const [a, b] = [...touches.values()];
    return {
      x: (a.x + b.x) / 2,
      y: (a.y + b.y) / 2,
      distance: Math.max(1, Math.hypot(b.x - a.x, b.y - a.y)),
    };
  };
  canvas.addEventListener("pointerdown", (event) => {
    if (walk.active) {
      canvas.focus();
      return;
    }
    if (event.button !== 0) return;
    if (event.pointerType === "touch") {
      touches.set(event.pointerId, { x: event.clientX, y: event.clientY, id: event.pointerId });
      canvas.setPointerCapture(event.pointerId);
      if (touches.size >= 2) {
        pinch = touchGesture();
        pointerDown = null;
        canvas.classList.add("dragging");
        return;
      }
    }
    pointerDown = {
      x: event.clientX,
      y: event.clientY,
      lastX: event.clientX,
      lastY: event.clientY,
      id: event.pointerId,
    };
    canvas.setPointerCapture(event.pointerId);
    canvas.classList.add("dragging");
  });
  canvas.addEventListener("pointermove", (event) => {
    pointer = { x: event.clientX, y: event.clientY };
    if (walk.active) {
      return;
    }
    if (touches.has(event.pointerId)) {
      touches.set(event.pointerId, { x: event.clientX, y: event.clientY, id: event.pointerId });
      if (pinch && touches.size >= 2) {
        const next = touchGesture();
        renderer.zoom(pinch.distance / next.distance, pinch.x, pinch.y);
        renderer.drag(pinch.x, pinch.y, next.x, next.y);
        pinch = next;
        queueView();
        return;
      }
    }
    if (pointerDown && pointerDown.id !== event.pointerId) return;
    if (pointerDown && Math.hypot(event.clientX - pointerDown.x, event.clientY - pointerDown.y) > 4)
      pointerDown.moved = true;
    if (pointerDown?.moved) {
      renderer.drag(pointerDown.lastX, pointerDown.lastY, event.clientX, event.clientY);
      pointerDown.lastX = event.clientX;
      pointerDown.lastY = event.clientY;
    }
    queuePointer();
  });
  const endTouch = (event) => {
    if (!touches.delete(event.pointerId) || !pinch) return false;
    if (touches.size >= 2) pinch = touchGesture();
    else {
      pinch = null;
      const remaining = touches.values().next().value;
      pointerDown = remaining
        ? { ...remaining, lastX: remaining.x, lastY: remaining.y, moved: true }
        : null;
      canvas.classList.toggle("dragging", !!remaining);
    }
    queueView();
    return true;
  };
  canvas.addEventListener(
    "pointerup",
    (event) => {
      if (walk.active) return;
      if (endTouch(event)) {
        if (canvas.hasPointerCapture(event.pointerId))
          canvas.releasePointerCapture(event.pointerId);
        return;
      }
      if (pointerDown?.id !== event.pointerId) return;
      if (pointerDown?.id === event.pointerId && !pointerDown.moved) {
        const point = renderer.surfacePick(event.clientX, event.clientY);
        if (point) {
          if (!measurementStart || measurementEnd) {
            measurementStart = point;
            measurementEnd = null;
          } else measurementEnd = point;
          updateMeasurement();
          renderer.draw();
        }
      }
      pointerDown = null;
      queueView();
      if (canvas.hasPointerCapture(event.pointerId)) canvas.releasePointerCapture(event.pointerId);
      canvas.classList.remove("dragging");
    },
    { capture: true },
  );
  for (const name of ["pointercancel", "lostpointercapture"])
    canvas.addEventListener(name, (event) => {
      if (endTouch(event) || pointerDown?.id !== event.pointerId) return;
      pointerDown = null;
      queueView();
      canvas.classList.remove("dragging");
    });
  canvas.addEventListener("pointerleave", (event) => {
    if (walk.active) {
      walk.mouse.x = walk.mouse.y = 0;
      if (!event.relatedTarget?.closest?.(".shell") && !walk.paused) walk.pause();
    }
    pointer = null;
    updatePointer();
    updateMeasurement();
    renderer.draw();
  });
  canvas.addEventListener(
    "wheel",
    (event) => {
      event.preventDefault();
      const delta =
        event.deltaY * (event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? innerHeight : 1);
      if (walk.active) {
        walk.adjustSpeed(Math.exp(Math.max(-0.5, Math.min(0.5, -delta * 0.0015))));
        return;
      }
      renderer.zoom(
        Math.exp(Math.max(-0.5, Math.min(0.5, delta * 0.0015))),
        event.clientX,
        event.clientY,
      );
      queueView();
    },
    { passive: false },
  );
  element("clear-measurement").addEventListener("click", clearMeasurement);
  const shortcuts = element("shortcuts-dialog");
  const toggleShortcuts = () => {
    if (walk.active) walk.pause();
    if (shortcuts.open) shortcuts.close();
    else shortcuts.showModal();
    element("toggle-shortcuts").setAttribute("aria-expanded", String(shortcuts.open));
  };
  element("toggle-shortcuts").addEventListener("click", toggleShortcuts);
  element("close-shortcuts").addEventListener("click", () => shortcuts.close());
  shortcuts.addEventListener("close", () =>
    element("toggle-shortcuts").setAttribute("aria-expanded", "false"),
  );
  addEventListener("keydown", (event) => {
    if (walk.active && event.key === "Escape") {
      walk.pause();
      return;
    }
    if (
      walk.active &&
      event.code === "Space" &&
      !event.target.matches("input:not([type=range]), select")
    ) {
      event.preventDefault();
      if (event.repeat) return;
      if (walk.paused) walk.resume();
      else walk.pause();
      return;
    }
    if (event.target.matches("input, select") || event.ctrlKey || event.metaKey || event.altKey)
      return;
    if (event.key === "?") {
      event.preventDefault();
      toggleShortcuts();
      return;
    }
    if (shortcuts.open) return;
    if (event.key === "Escape") {
      if (document.body.classList.contains("map-only")) document.body.classList.remove("map-only");
      else clearMeasurement();
    }
    if (event.key.toLowerCase() === "f") document.body.classList.toggle("map-only");
    if (event.key.toLowerCase() === "r") element("randomize").click();
    if (event.key === "Home") {
      event.preventDefault();
      if (walk.active) walk.exit();
      renderer.setView(20, -25, RADIUS * 2);
      queueView();
    }
    if (["+", "=", "-"].includes(event.key)) {
      event.preventDefault();
      if (walk.active) {
        walk.adjustSpeed(event.key === "-" ? 1 / 1.25 : 1.25);
        return;
      }
      renderer.zoom(event.key === "-" ? 1.35 : 1 / 1.35);
      queueView();
    }
  });
  addEventListener("resize", () => {
    renderer.resize();
    queueView();
  });
  element("bundle").textContent = TerrainHiGAN.bundle.slice(0, 8);
  let checkingBundle = false;
  const checkBundle = async () => {
    if (checkingBundle) return;
    checkingBundle = true;
    try {
      const response = await fetch("./assets/models/manifest.json", { cache: "no-store" });
      if (!response.ok) throw new Error(`Model manifest returned HTTP ${response.status}`);
      if ((await response.json()).bundle !== TerrainHiGAN.bundle) TerrainHiGAN.notifyUpdate();
    } catch (error) {
      console.warn("Could not check globe bundle", error);
    } finally {
      checkingBundle = false;
    }
  };
  setInterval(checkBundle, 15000);
  addEventListener("focus", checkBundle);
  document.addEventListener("visibilitychange", () => {
    if (document.hidden && walk.active) walk.pause();
    if (!document.hidden) checkBundle();
  });
  addEventListener("blur", () => {
    if (walk.active) walk.pause();
  });
  canvas.addEventListener("webglcontextlost", (event) => {
    event.preventDefault();
    controller.fail("Graphics context lost; reload to retry");
  });
  selectPalette();
  if (
    !element("experimental").hidden &&
    state.maxModel === MAX_GLOBE_LEVEL &&
    hash.get("mode") === "walk" &&
    numeric("altitude", RADIUS * 2) < WALK_CEILING
  ) {
    element("experimental").open = true;
    const heading = (hash.get("heading") || "").split(",").map(Number);
    const anchor = (hash.get("anchor") || "").split(",").map(Number);
    walk.requestedSpeed = Math.max(0, Math.min(WALK_MAX_SPEED, numeric("speed", 1.4)));
    walk.enter({
      altitude: numeric("altitude", 1000),
      heading: heading.length === 3 && heading.every(Number.isFinite) ? heading : null,
      pitch: numeric("pitch", 0),
      anchor:
        anchor.length === 3 && anchor.every(Number.isFinite) && Math.hypot(...anchor) > 0.5
          ? anchor
          : null,
    });
    walk.previousRelief = TerrainHiGAN.readViewOption(
      hash.get("orbitRelief"),
      1,
      10,
      DEFAULT_EXAGGERATION,
    );
    walk.pause();
  }
  startWorker();
  updateView();
})();
