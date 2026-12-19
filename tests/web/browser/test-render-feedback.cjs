const { demoRequire } = require("../support/test-support.cjs");
const assert = require("node:assert/strict");
const { chromium } = demoRequire("playwright");
const { browserOptions } = demoRequire("./browser-options.cjs");
const baseUrl = process.env.DEMO_URL || "http://127.0.0.1:4173/src/terrain_higan/demos/web/";

async function checkBundleReload(browser, view, failureLabel) {
  const page = await browser.newPage({ viewport: { width: 320, height: 240 } });
  try {
    let bundle = "invalid";
    const initial = "1111111111111111";
    const duringStartup = "2222222222222222";
    const afterStartup = "3333333333333333";
    await page.route("**/assets/models/manifest.json*", async (route) => {
      const reply = bundle;
      if (bundle === initial) bundle = duringStartup;
      await route.fulfill({ json: { bundle: reply } });
    });
    await page.addInitScript(() => {
      window.workerUrls = [];
      window.Worker = class {
        constructor(url) {
          workerUrls.push(new URL(url, location.href).href);
          window.viewerWorker = this;
        }
        postMessage() {}
        terminate() {}
      };
    });
    await page.goto(baseUrl + view);
    await page.locator('#render-progress[data-state="failed"]').waitFor();
    assert.equal(await page.locator("#render-indicator").getAttribute("aria-label"), failureLabel);
    assert.match(
      await page.locator("#render-progress-label").innerText(),
      /Invalid model manifest/,
    );

    bundle = initial;
    await page.reload();
    const reload = page.getByRole("button", { name: "Reload", exact: true });
    await reload.waitFor();
    assert.deepEqual(await page.evaluate(() => workerUrls), [], "wait for reload before mounting");
    await reload.click();
    const shownBundle = (bundle) =>
      page.waitForFunction(
        (id) => document.getElementById("bundle").textContent === id,
        bundle.slice(0, 8),
      );
    await shownBundle(duringStartup);
    const workerUrl = new URL(await page.evaluate(() => workerUrls[0]));
    assert.equal(workerUrl.searchParams.get("bundle"), duringStartup);
    assert.match(
      await page.locator("#styles").getAttribute("href"),
      new RegExp(`bundle=${duringStartup}$`),
    );

    await page.evaluate(() => (window.navigationSentinel = 1));
    bundle = afterStartup;
    await page.evaluate((globe) => {
      if (globe) document.dispatchEvent(new Event("visibilitychange"));
      else window.dispatchEvent(new Event("focus"));
    }, Boolean(view));
    await reload.waitFor();
    assert.equal(await page.evaluate(() => window.navigationSentinel), 1);
    assert.equal(await page.locator("#render-progress-label").innerText(), "Update available");
    await reload.click();
    await shownBundle(afterStartup);
    await page.evaluate(() => viewerWorker.onmessage({ data: { type: "bundle-changed" } }));
    await reload.waitFor();
  } finally {
    await page.close();
  }
}

(async () => {
  const browser = await chromium.launch(
    browserOptions({
      headless: true,
      args: ["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
    }),
  );
  try {
    for (const globe of [false, true]) {
      const page = await browser.newPage({ viewport: { width: 320, height: 480 } });
      const errors = [];
      page.on("pageerror", (error) => errors.push(error.message));
      await page.addInitScript(() => {
        globalThis.modelRequests = [];
        globalThis.heldTiles = [];
        globalThis.clipboardWrites = [];
        Object.defineProperty(navigator, "clipboard", {
          value: { writeText: async (url) => clipboardWrites.push(url) },
        });
        globalThis.Worker = class {
          postMessage(request) {
            const globe = request.type === "tile";
            if (!globe && request.type !== "generate") return;
            const level = globe ? request.depth + 2 : request.zoom;
            modelRequests.push(level);
            const reply = () => {
              const elevations = new Float32Array(globe ? 68 ** 2 : request.width * request.height);
              const tile = globe
                ? {
                    face: request.face,
                    depth: request.depth,
                    tileX: request.tileX,
                    tileY: request.tileY,
                    level,
                    width: 68,
                    values: elevations.buffer,
                    vertexValues: new Float32Array(67 ** 2).buffer,
                  }
                : {
                    pixels: new Uint8ClampedArray(elevations.length * 4).fill(255).buffer,
                    elevations: elevations.buffer,
                    elevationStats: TerrainHiGAN.summarizeElevations(elevations),
                  };
              this.onmessage({
                data: {
                  id: request.id,
                  key: request.key,
                  ...tile,
                  type: "tile",
                  model: TerrainHiGAN.modelName(level),
                  provider: { name: "wasm", label: "Test" },
                  metrics: { modelRuns: 1 },
                },
              });
            };
            if (level > 14) heldTiles.push(reply);
            else setTimeout(reply, 0);
          }
          terminate() {}
        };
      });
      const view = globe ? "globe.html" : "";
      const camera = globe ? "lat=20&lon=-25&altitude=120" : "z=19&x=44.125&y=-18.75";
      await page.goto(
        `${baseUrl}${view}?backend=wasm#seed=18446744073709551615&${camera}&map=realistic`,
      );
      await page.waitForFunction(() => heldTiles.length > 0);
      assert(!(await page.getByText("Experimental", { exact: true }).isVisible()));
      assert(!(await page.locator(".measurement").isVisible()));
      assert.equal(
        await page.locator("#blur, #seed, #status, #position, #view-mean, #view-stddev").count(),
        0,
      );

      const toggle = page.locator("#toggle-controls");
      assert.equal(await toggle.getAttribute("aria-expanded"), "true");
      assert.equal(await toggle.evaluate((button) => button.closest(".controls") !== null), true);
      const panel = await page.locator(".controls").boundingBox();
      const fullscreen = await page.locator("#toggle-fullscreen").boundingBox();
      if (fullscreen) assert(fullscreen.x + fullscreen.width < panel.x);
      for (const name of ["New world", "Share"]) {
        const button = page.getByRole("button", { name, exact: true });
        assert(await button.isVisible());
        assert.equal(await button.innerText(), "");
        assert.equal(await button.locator("svg").count(), 1);
      }
      await toggle.click();
      assert.equal(await toggle.getAttribute("aria-expanded"), "false");
      assert(!(await page.locator("#terrain-controls").isVisible()));
      assert(await toggle.isVisible());
      assert(await page.locator(".scale").isVisible());
      assert(await page.locator("#render-progress").isVisible());
      await toggle.click();

      const readParams = (url = page.url()) => new URLSearchParams(new URL(url).hash.slice(1));
      await page.waitForFunction(
        (key) => new URLSearchParams(location.hash.slice(1)).has(key),
        globe ? "up" : "maxModel",
      );
      const beforeCap = readParams();
      await page.locator(".advanced summary").click();
      for (const id of ["exaggeration", "max-model"]) {
        const label = await page.locator(`label[for="${id}"]`).boundingBox();
        const select = await page.locator(`#${id}`).boundingBox();
        assert(label.x + label.width < select.x);
        assert(Math.abs(label.y + label.height / 2 - (select.y + select.height / 2)) < 1);
      }
      assert.equal(await page.locator("#shadows").isChecked(), true);
      const exaggerationParam = globe ? "relief" : "exaggeration";
      assert.equal(await page.locator("#exaggeration").inputValue(), "5");
      assert.equal(beforeCap.get(exaggerationParam), "5");
      assert.equal(await page.locator('#exaggeration option[value="1"]').textContent(), "Off (1×)");
      assert.deepEqual(
        await page
          .locator("#exaggeration option")
          .evaluateAll((options) => options.map((option) => Number(option.value))),
        [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
      );
      assert.equal(await page.locator("#max-model").inputValue(), "20");
      assert.equal(
        await page.locator("#max-model option").first().getAttribute("value"),
        globe ? "2" : "0",
      );
      const requestCount = await page.evaluate(() => modelRequests.length);
      await page.locator("#max-model").selectOption("14");
      // The old request may return before the next frame selects the capped view.
      await page.evaluate(() => heldTiles.splice(0).forEach((reply) => reply()));
      await page.waitForFunction(
        () => new URLSearchParams(location.hash.slice(1)).get("maxModel") === "14",
      );
      await page.waitForFunction(
        () => document.getElementById("render-indicator").dataset.state === "ready",
      );
      const levels = await page.evaluate((start) => modelRequests.slice(start), requestCount);
      assert(levels.includes(14), "the cap includes the selected model");
      assert(
        levels.every((level) => level <= 14),
        "subsequent requests respect the cap",
      );
      const afterCap = readParams();
      for (const key of globe ? ["lat", "lon", "altitude"] : ["x", "y", "z"])
        assert(Math.abs(Number(beforeCap.get(key)) - Number(afterCap.get(key))) < 1e-6);
      assert.match(await page.locator("#model").innerText(), /14/);

      await page.locator("#shadows").uncheck();
      await page.locator("#exaggeration").selectOption("7");
      await page.evaluate(() => {
        // Change the camera and copy within one task, before the history timer runs.
        world.dispatchEvent(new KeyboardEvent("keydown", { key: "Home", bubbles: true }));
        document.getElementById("share").click();
      });
      const copied = await page.evaluate(() => clipboardWrites.at(-1));
      assert.notEqual(await page.locator("#share").getAttribute("data-copied"), null);
      assert.equal(await page.locator("#share-status").textContent(), "Link copied");
      const shared = readParams(copied);
      assert.equal(new URL(copied).searchParams.get("backend"), "wasm");
      assert.equal(shared.get("seed"), "18446744073709551615");
      assert.equal(shared.get("map"), "realistic");
      assert.equal(shared.get("shadows"), "0");
      assert.equal(shared.get(exaggerationParam), "7");
      assert.equal(shared.get("maxModel"), "14");
      if (globe) {
        assert(Math.abs(Number(shared.get("altitude")) - 2 * 6371000) < 1e-6);
        assert.equal(shared.get("up").split(",").length, 3);
      } else {
        assert.equal(shared.get("x"), "0");
        assert.equal(shared.get("y"), "0");
        assert.notEqual(shared.get("z"), beforeCap.get("z"));
      }
      await page.goto("about:blank");
      await page.goto(copied);
      await page.waitForFunction(
        () => document.getElementById("render-indicator").dataset.state === "ready",
      );
      assert.equal(await page.locator("#max-model").inputValue(), "14");
      assert.equal(await page.locator("#exaggeration").inputValue(), "7");
      assert.equal(await page.locator("#shadows").isChecked(), false);
      const restored = readParams();
      for (const key of globe ? ["lat", "lon", "altitude"] : ["x", "y", "z"])
        assert(Math.abs(Number(shared.get(key)) - Number(restored.get(key))) < 1e-6);
      const off = new URL(copied);
      shared.set(exaggerationParam, "1");
      off.hash = shared;
      await page.goto("about:blank");
      await page.goto(off.href);
      await page.waitForFunction(
        () => document.getElementById("render-indicator").dataset.state === "ready",
      );
      assert.equal(await page.locator("#exaggeration").inputValue(), "1");
      assert.deepEqual(errors, []);
      await page.close();
    }
    for (const [view, mobile] of [
      ["", false],
      ["globe.html", false],
      ["globe.html", true],
    ]) {
      const page = await browser.newPage(
        mobile
          ? { viewport: { width: 375, height: 812 }, hasTouch: true, deviceScaleFactor: 2 }
          : { viewport: { width: 400, height: 320 } },
      );
      const errors = [];
      page.on("pageerror", (e) => errors.push(e.message));
      if (view) {
        await page.addInitScript(() => {
          const NativeWorker = Worker;
          let released = false;
          globalThis.pendingRefinements = [];
          globalThis.releaseRefinements = () => {
            released = true;
            for (const resume of pendingRefinements.splice(0)) resume();
          };
          globalThis.Worker = class extends NativeWorker {
            postMessage(message, ...transfer) {
              if (message.type === "tile" && message.depth > 0 && !released)
                pendingRefinements.push(() => super.postMessage(message, ...transfer));
              else super.postMessage(message, ...transfer);
            }
          };
        });
      }
      let releaseModel, releaseRuntime;
      const modelGate = new Promise((r) => (releaseModel = r)),
        runtimeGate = new Promise((r) => (releaseRuntime = r));
      await page.route("**/assets/models/z0.onnx*", async (route) => {
        await modelGate;
        await route.continue();
      });
      await page.route("**/assets/runtime/*.wasm", async (route) => {
        await runtimeGate;
        await route.continue();
      });
      const maxModel = view ? "&maxModel=3" : "";
      await page.goto(baseUrl + view + "?backend=wasm#seed=4829347&z=0" + maxModel);
      await page.waitForFunction(
        () => document.querySelector("#render-progress-label").textContent.includes("Download z0"),
        {},
        { timeout: 60000 },
      );
      assert(await page.locator("#render-progress").isVisible());
      assert.equal(
        await page
          .locator("#render-progress-label")
          .evaluate((e) => getComputedStyle(e).whiteSpace),
        "nowrap",
      );
      assert.equal(
        await page.locator("#render-progress-value").getAttribute("value"),
        null,
        "downloads use indeterminate progress",
      );
      releaseModel();
      await page.waitForFunction(
        () => document.querySelector("#render-progress-label").textContent.includes("Load z0"),
        {},
        { timeout: 60000 },
      );
      assert.equal(await page.locator("#render-progress-value").getAttribute("value"), null);
      releaseRuntime();
      if (view) {
        await page.waitForFunction(
          () => document.getElementById("world").dataset.previewReady === "true",
          {},
          { timeout: 120000 },
        );
        assert.equal(await page.locator("#world").getAttribute("data-loading-planet"), "false");
        assert.equal(await page.locator("#world").getAttribute("data-ready"), "false");
        assert.equal(await page.locator("#world").getAttribute("data-render-stage"), "refining");
        assert.equal(await page.locator("#world").getAttribute("data-max-model-level"), "2");
        assert(await page.locator("#render-progress").isVisible());
        assert.match(await page.locator("#render-progress-label").innerText(), /Refining/);
        assert.equal(await page.locator("#render-indicator").getAttribute("title"), "Loading");
        assert.equal(await page.evaluate(() => pendingRefinements.length), 1);
        // A held refinement cannot erase the preview or prematurely report Ready.
        await page.evaluate(
          () =>
            new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve))),
        );
        assert.equal(await page.locator("#world").getAttribute("data-loading-planet"), "false");
        await page.evaluate(() => releaseRefinements());
      }
      await page.waitForFunction(
        () => document.querySelector("#render-indicator").title === "Ready",
        {},
        { timeout: 180000 },
      );
      assert(
        !(await page.locator("#render-progress").isVisible()),
        "finished render removes progress",
      );
      const widths = await page.evaluate(() => ({
        bar: document.querySelector(".scale i").getBoundingClientRect().width,
        panel: document.querySelector(".scale").getBoundingClientRect().width,
        metric: TerrainHiGAN.scalePixels,
      }));
      assert.equal(widths.bar, widths.panel - 20, "ruler fills panel content width");
      assert.equal(widths.metric, widths.bar, "distance label uses actual ruler width");
      await page.evaluate(() => {
        TerrainHiGAN.setRenderProgress(0, 5);
        TerrainHiGAN.setRenderPhase("Generating terrain");
      });
      assert(await page.locator("#render-progress").isVisible(), "new work restores progress");
      assert.equal(
        await page.locator("#render-progress-label").innerText(),
        "Generating terrain · 0% · 0/5 tiles",
      );
      await page.evaluate(() => TerrainHiGAN.setRenderProgress(3, 5));
      assert.equal(
        await page.locator("#render-progress-label").innerText(),
        "Generating terrain · 60% · 3/5 tiles",
      );
      await page.evaluate(() => TerrainHiGAN.setRenderProgress(5, 5, { preparing: true }));
      assert(await page.locator("#render-progress").isVisible());
      assert.match(await page.locator("#render-progress-label").innerText(), /100% · 5\/5 tiles$/);
      await page.evaluate(() => TerrainHiGAN.setRenderProgress(5, 5));
      assert(!(await page.locator("#render-progress").isVisible()));
      assert.deepEqual(errors, []);
      await page.close();
    }
    for (const view of ["", "globe.html"]) {
      const page = await browser.newPage({ viewport: { width: 375, height: 812 }, hasTouch: true });
      const message = "WASM initialization failed: allocation error (test failure)";
      await page.addInitScript((message) => {
        window.Worker = class {
          postMessage(request) {
            if (!["tile", "generate"].includes(request.type)) return;
            setTimeout(
              () =>
                this.onmessage?.({
                  data: { type: "error", id: request.id, key: request.key, message },
                }),
              0,
            );
          }
          terminate() {}
        };
      }, message);
      await page.goto(baseUrl + view + "#seed=4829347&z=0");
      await page.waitForFunction(
        () => document.getElementById("render-progress").dataset.state === "failed",
      );
      assert(!(await page.locator("#terrain-controls").isVisible()));
      assert.equal(await page.locator("#render-progress-label").innerText(), "Out of memory");
      assert.equal(await page.locator("#render-progress").getAttribute("title"), message);
      assert.equal(await page.locator("#reload-viewer").innerText(), "Retry");
      assert(await page.locator("#reload-viewer").isVisible());
      let navigations = 0;
      page.on("request", (request) => {
        if (request.isNavigationRequest() && request.frame() === page.mainFrame()) navigations++;
      });
      await Promise.all([page.waitForEvent("load"), page.locator("#reload-viewer").click()]);
      await page.waitForFunction(
        () => document.getElementById("render-progress").dataset.state === "failed",
      );
      assert.equal(navigations, 1, "retry restarts the viewer only on user request");
      assert.equal(new URLSearchParams(new URL(page.url()).hash.slice(1)).get("seed"), "4829347");
      await page.close();
    }
    await checkBundleReload(browser, "", "Terrain failed");
    await checkBundleReload(browser, "globe.html", "Globe failed");
    console.log(
      "Render feedback: download/runtime phases, coarse globe preview before fine tiles on desktop/mobile, tile counts, model cap/cancellation, live share round trips, panel collapse, mobile errors, retry and bundle reload",
    );
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
