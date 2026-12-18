const { demoRequire, rootDir } = require("../support/test-support.cjs");
const assert = require("node:assert/strict");
const fs = require("node:fs"),
  path = require("node:path");
const { chromium } = demoRequire("playwright");
const { browserOptions } = demoRequire("./browser-options.cjs");
const baseUrl = process.env.DEMO_URL || "http://127.0.0.1:4173/src/terrain_higan/demos/web/";

(async () => {
  const browser = await chromium.launch(
    browserOptions({ headless: false, args: ["--headless=new"] }),
  );
  try {
    const page = await browser.newPage();
    await page.route(baseUrl, (route) =>
      route.fulfill({
        contentType: "text/html",
        body: "<!doctype html><title>GPU batching contracts</title>",
      }),
    );
    await page.goto(baseUrl);
    const available = await page.evaluate(
      async () => !!(navigator.gpu && (await navigator.gpu.requestAdapter())),
    );
    if (!available) {
      assert.notEqual(process.env.WEBGPU_REQUIRED, "1", "A real WebGPU adapter is required");
      console.log("WebGPU batching skipped: no hardware adapter");
      return;
    }
    const result = await page.evaluate(async () => {
      await import("./terrain-common.js");
      const { bundle } = await (await fetch("./assets/models/manifest.json")).json();
      let id = 0;
      const request = (worker, zoom, x = -65, y = -65, width = 130, height = 130) =>
        new Promise((resolve, reject) => {
          const current = ++id;
          const timeout = setTimeout(
            () => reject(new Error("GPU batch request timed out")),
            120000,
          );
          const receive = ({ data }) => {
            if (data.id !== current || !["tile", "error"].includes(data.type)) return;
            clearTimeout(timeout);
            worker.removeEventListener("message", receive);
            if (data.type === "error") reject(new Error(data.message));
            else resolve(data);
          };
          worker.addEventListener("message", receive);
          worker.postMessage({
            type: "generate",
            id: current,
            key: String(current),
            seed: "4829347",
            zoom,
            x,
            y,
            width,
            height,
            map: "elevation",
          });
        });
      const reference = [];
      const reports = [];
      for (const batch of [1, 4, 8]) {
        const worker = new Worker(`./model-worker.js?bundle=${bundle}&batch=${batch}`);
        const started = performance.now();
        try {
          let metrics;
          for (let zoom = 0; zoom <= TerrainHiGAN.MAX_ZOOM; zoom++) {
            const tile = await request(worker, zoom);
            if (tile.provider.name !== "webgpu") throw new Error(`z${zoom} did not use WebGPU`);
            const values = new Float32Array(tile.elevations);
            if (batch === 1) reference.push(values);
            else
              for (let index = 0; index < values.length; index++)
                if (!Number.isFinite(values[index]) || values[index] !== reference[zoom][index])
                  throw new Error(
                    `Batch ${batch} changed z${zoom} pixel ${index}: ${values[index]} != ${reference[zoom][index]}`,
                  );
            metrics = tile.metrics;
          }
          const crop = new Float32Array((await request(worker, 10, -63, -63, 8, 8)).elevations);
          for (let row = 0; row < 8; row++)
            for (let column = 0; column < 8; column++)
              if (crop[row * 8 + column] !== reference[10][(row + 2) * 130 + column + 2])
                throw new Error("Cache crop identity changed");
          reports.push({ batch, elapsedMs: performance.now() - started, ...metrics });
        } finally {
          worker.terminate();
        }
      }
      // A different batch packing/cache history must produce the same terrain.
      const fresh = new Worker(`./model-worker.js?bundle=${bundle}&batch=4`);
      try {
        const crop = new Float32Array((await request(fresh, 10, -63, -63, 8, 8)).elevations);
        for (let row = 0; row < 8; row++)
          for (let column = 0; column < 8; column++)
            if (crop[row * 8 + column] !== reference[10][(row + 2) * 130 + column + 2])
              throw new Error("Fresh batch packing changed terrain");
      } finally {
        fresh.terminate();
      }
      // Spherical blocks include small roots and larger edge/corner collars.
      // Exercise their distinct shapes, seams, and derived vertex samples too.
      const globeReference = [];
      const addresses = [
        [0, 0, 0, 0],
        [0, 8, 0, 0],
        [4, 8, 128, 128],
      ];
      for (const batch of [1, 4, 8]) {
        const worker = new Worker(`./globe-worker.js?bundle=${bundle}&batch=${batch}`);
        try {
          for (const [index, [face, depth, tileX, tileY]] of addresses.entries()) {
            const tile = await new Promise((resolve, reject) => {
              const current = ++id;
              const timeout = setTimeout(() => reject(new Error("Globe batch timeout")), 120000);
              const receive = ({ data }) => {
                if (data.id !== current || !["tile", "error"].includes(data.type)) return;
                clearTimeout(timeout);
                worker.removeEventListener("message", receive);
                if (data.type === "error") reject(new Error(data.message));
                else resolve(data);
              };
              worker.addEventListener("message", receive);
              worker.postMessage({
                type: "tile",
                id: current,
                key: String(current),
                seed: "4829347",
                face,
                depth,
                tileX,
                tileY,
              });
            });
            if (tile.provider.name !== "webgpu") throw new Error("Globe did not use WebGPU");
            const fields = [new Float32Array(tile.values), new Float32Array(tile.vertexValues)];
            if (batch === 1) globeReference.push(fields);
            else
              for (const [field, values] of fields.entries())
                for (let pixel = 0; pixel < values.length; pixel++)
                  if (
                    !Number.isFinite(values[pixel]) ||
                    values[pixel] !== globeReference[index][field][pixel]
                  )
                    throw new Error(
                      `Batch ${batch} changed globe tile ${index} field ${field} pixel ${pixel}`,
                    );
          }
        } finally {
          worker.terminate();
        }
      }
      return reports;
    });
    for (const row of result.slice(1)) {
      assert(row.maxBatchSize > 1, "real ONNX calls contain multiple samples");
      assert(row.modelRuns < result[0].modelRuns, "batching reduces physical ONNX calls");
      assert.equal(row.inferenceWorkers, 1);
      assert.equal(row.maxParallelRuns, 1);
    }
    console.log("WebGPU batch contracts", result);
    await page.close();
    for (const view of ["", "globe.html"]) {
      const ui = await browser.newPage({ viewport: { width: 800, height: 600 } });
      const errors = [];
      ui.on("pageerror", (error) => errors.push(error.message));
      await ui.addInitScript(() => {
        globalThis.tileGroups = [];
        globalThis.uploadFrames = [];
        const nativeFrame = requestAnimationFrame;
        globalThis.requestAnimationFrame = (callback) =>
          nativeFrame((time) => {
            globalThis.currentTestFrame = time;
            callback(time);
          });
        const NativeWorker = Worker;
        globalThis.Worker = class extends NativeWorker {
          postMessage(message, ...rest) {
            if (message.ahead) tileGroups.push(message.ahead.length + 1);
            super.postMessage(message, ...rest);
          }
        };
      });
      await ui.goto(baseUrl + view + "#seed=4829347");
      await ui.waitForFunction(
        () =>
          ["ready", "failed"].includes(document.getElementById("render-indicator").dataset.state),
        {},
        { timeout: 180000 },
      );
      assert.equal(
        await ui.locator("#render-indicator").getAttribute("title"),
        "Ready",
        await ui.locator("#render-indicator").getAttribute("title"),
      );
      const before = await ui.evaluate(() => {
        const prototype =
          TerrainHiGAN.MapRenderer?.prototype || TerrainHiGAN.globe.GlobeRenderer.prototype;
        const name = TerrainHiGAN.MapRenderer ? "paint" : "uploadTile";
        const original = prototype[name];
        prototype[name] = function (...args) {
          uploadFrames.push(currentTestFrame);
          return original.apply(this, args);
        };
        return location.hash;
      });
      await ui.keyboard.press("+");
      await ui.mouse.move(440, 350);
      await ui.mouse.down();
      await ui.mouse.move(640, 410, { steps: 20 });
      await ui.mouse.up();
      await ui.waitForFunction((before) => location.hash !== before, before);
      await ui.waitForFunction(
        () =>
          ["ready", "failed"].includes(document.getElementById("render-indicator").dataset.state),
        {},
        { timeout: 180000 },
      );
      assert.equal(await ui.locator("#render-indicator").getAttribute("title"), "Ready");
      const uploads = await ui.evaluate(() => uploadFrames);
      assert(uploads.length > 0, "navigation exercises replacement uploads");
      assert.equal(new Set(uploads).size, uploads.length, "at most one replacement per frame");
      const stats = await ui.evaluate(() => ({
        groups: tileGroups,
        ...document.getElementById("world").dataset,
      }));
      assert(stats.groups.length > 0, "desktop generation uses lookahead groups");
      assert(stats.groups.every((size) => size <= 3));
      assert(Number(stats.maxBatchSize) > 1);
      assert(Number(stats.batchedRuns) > 0);
      assert.deepEqual(errors, []);
      console.log("Desktop GPU batching", view || "map", {
        maxBatchSize: stats.maxBatchSize,
        groups: stats.groups.length,
      });
      await ui.close();
    }
    const directory = path.join(rootDir, "runs/webgpu-batching");
    fs.mkdirSync(directory, { recursive: true });
    fs.writeFileSync(path.join(directory, "contracts.json"), JSON.stringify(result, null, 2));
  } finally {
    await browser.close();
  }
})().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
