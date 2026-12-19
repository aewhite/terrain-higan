const { loadModules, near, demoDir, demoRequire } = require("../support/test-support.cjs");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { createHash } = require("node:crypto");
const ort = demoRequire("onnxruntime-node");

async function checkBundleAndProviderRouting() {
  const { api, context } = loadModules();
  const nodeOrt = { env: { wasm: { numThreads: 1 } }, InferenceSession: {} };
  const options = new URLSearchParams();
  const messages = [];
  const modelRuntime = new api.ModelRuntime(nodeOrt, options, (message) => messages.push(message));
  const bundle = "1234567890abcdef";
  const bytes = Uint8Array.from([1, 2, 3, 4]);
  const hash = createHash("sha256").update(bytes).digest("hex");
  options.set("bundle", bundle);
  context.fetch = async (url) =>
    url.endsWith("manifest.json")
      ? { ok: true, json: async () => ({ bundle, models: { z10: hash } }) }
      : { ok: true, arrayBuffer: async () => bytes.buffer };
  assert.deepEqual(Array.from(await modelRuntime.verifiedModelBytes(10)), Array.from(bytes));
  context.fetch = async (url) =>
    url.endsWith("manifest.json")
      ? { ok: true, json: async () => ({ bundle, models: { z10: hash } }) }
      : { ok: true, arrayBuffer: async () => Uint8Array.from([1, 2, 3, 5]).buffer };
  await assert.rejects(modelRuntime.verifiedModelBytes(10), /does not match model bundle/);
  assert.equal(messages[messages.length - 1].type, "bundle-changed");

  const providers = [];
  nodeOrt.InferenceSession.create = async (_model, settings) => {
    providers.push(settings.executionProviders[0]);
    return {};
  };
  context.navigator.gpu = {};
  options.delete("bundle");
  options.set("backend", "webgpu");
  modelRuntime.sessions.clear();
  await modelRuntime.sessionFor(8);
  const gpu = await modelRuntime.sessionFor(9);
  assert.deepEqual(providers, ["webgpu", "webgpu"]);
  assert.equal(gpu.provider.name, "webgpu");
  options.set("backend", "wasm");
  modelRuntime.sessions.clear();
  await modelRuntime.sessionFor(9);
  assert.equal(providers[2], "wasm");
  console.log("Bundle integrity and provider routing passed");
}

async function checkCoastlineTiles(api, runtime) {
  const generator = new api.TerrainGenerator(runtime);
  let reply;
  const receive = api.createWorkerHandler(runtime, generator, (message) => {
    reply = message;
  });
  let id = 0;
  const tile = async (overrides = {}) => {
    reply = undefined;
    await receive({
      data: {
        type: "generate",
        id: ++id,
        key: String(id),
        seed: "4829347",
        zoom: 10,
        x: 1576960,
        y: 1064960,
        width: 256,
        height: 512,
        map: "realistic",
        ...overrides,
      },
    });
    assert.equal(reply?.type, "tile", reply?.message);
    return { values: new Float32Array(reply.elevations), runs: reply.metrics.tileModelRuns };
  };

  // Compare both sides of the reported coastline break with one continuous request.
  const continuous = await tile();
  const upper = await tile({ height: 256 });
  const lower = await tile({ y: 1065216, height: 256 });
  near(upper.values, continuous.values.subarray(0, upper.values.length), 0.001);
  near(lower.values, continuous.values.subarray(upper.values.length), 0.001);
  assert.equal(upper.runs + lower.runs, 0, "cropped tiles reuse complete blocks");

  const contour = await tile({ height: 256, map: "contour" });
  assert.deepEqual(contour.values, upper.values, "colormaps preserve elevations");
  assert.equal(contour.runs, 0, "recoloring reuses cached elevations");

  generator.cache.clear();
  const cold = await tile();
  assert.deepEqual(cold.values, continuous.values, "a fresh cache preserves the coastline");
  assert.equal(cold.runs, continuous.runs, "cold requests produce the same blocks");
  const otherSeed = { seed: "4829348" };
  const warm = await tile(otherSeed);
  assert(warm.values.some((value, index) => value !== continuous.values[index]));
  generator.cache.clear();
  const fresh = await tile(otherSeed);
  assert.deepEqual(
    warm.values,
    fresh.values,
    "warming a cache with another seed preserves terrain",
  );
  console.log("Coastline seams, crop and palette reuse, and warm/cold seed invariance passed");
}

(async () => {
  await checkBundleAndProviderRouting();
  const { api, context, load } = loadModules();
  const options = new URLSearchParams("backend=wasm");
  const nodeOrt = {
    env: { wasm: { numThreads: 1 } },
    Tensor: ort.Tensor,
    InferenceSession: {
      create: (file) =>
        ort.InferenceSession.create(path.join(demoDir, file), {
          intraOpNumThreads: 1,
          interOpNumThreads: 1,
        }),
    },
  };
  context.ort = nodeOrt;
  load("model-worker.js");
  const manifest = JSON.parse(
    fs.readFileSync(path.join(demoDir, "assets/models/manifest.json"), "utf8"),
  );
  const { mean, std } = manifest.normalization.z0;
  context.fetch = async () => ({
    ok: true,
    json: async () => manifest,
  });
  const runtime = new api.InferenceRuntime(options, () => {}, nodeOrt);
  const generator = new api.TerrainGenerator(runtime);
  const request = { seed: 4829347n, assertCurrent() {} };
  const generate = (zoom, x, y, width, height) => {
    const region = { zoom, x, y, width, height };
    api.validateRegion(region);
    return generator.generate(region, request);
  };

  const base = await generate(0, -64, -64, 128, 128);
  const before = runtime.metrics.modelRuns;
  await generate(1, -32, -32, 64, 64);
  assert.equal(
    runtime.metrics.modelRuns - before,
    4,
    "four canonical z1 blocks reuse the cached z0 parents",
  );
  const repeat = runtime.metrics.modelRuns;
  await generate(1, -32, -32, 64, 64);
  assert.equal(runtime.metrics.modelRuns, repeat, "cached blocks run no models");
  const beforeOverlap = runtime.metrics.modelRuns;
  await generate(0, 48, -24, 32, 48);
  assert.equal(runtime.metrics.modelRuns - beforeOverlap, 2);
  const independent = await generator.generateUncached(
    { zoom: 0, x: 64, y: 0, width: 64, height: 64 },
    request,
  );
  assert.deepEqual(
    Array.from(
      generator.cache.get(
        generator.cache.key(request.seed, { zoom: 0, x: 64, y: 0, width: 64, height: 64 }),
      ).values,
    ),
    Array.from(independent.values),
  );
  const cropped = await generate(0, -16, -16, 32, 32);
  for (let row = 0; row < 32; row++)
    assert.deepEqual(
      cropped.values.subarray(row * 32, row * 32 + 32),
      base.values.subarray((row + 48) * 128 + 48, (row + 48) * 128 + 80),
    );
  const deep = await generate(20, -7, -3, 16, 16);
  assert([...deep.values].every(Number.isFinite));
  generator.cache.clear();
  const freshDeep = await generate(20, -7, -3, 16, 16);
  assert.deepEqual(
    Array.from(deep.values),
    Array.from(freshDeep.values),
    "z20 is history-invariant",
  );
  assert.notEqual(await runtime.sessionFor(19), await runtime.sessionFor(20));
  assert.equal(deep.model, "z20s");
  console.log("Canonical blocks, cropped cache reuse, and z20 history invariance passed");

  // Compare canonical worker blocks with independent ONNX sessions using the
  // public input/output contract, so export internals can change.
  for (let zoom = 1; zoom <= api.MAX_ZOOM; zoom++) {
    const region = { zoom, x: -64, y: -64, width: 64, height: 64 };
    const parent = api.parentRegion(region);
    const { values } = await generator.generate(parent, request);
    const noise = await api.upscalerNoise(
      request.seed,
      zoom,
      parent.x,
      parent.y,
      parent.width,
      parent.height,
    );
    const name = api.modelName(zoom);
    const session = await ort.InferenceSession.create(
      path.join(demoDir, "assets/models", name + ".onnx"),
      { intraOpNumThreads: 1, interOpNumThreads: 1 },
    );
    try {
      assert.deepEqual(session.inputNames, ["input_map", "noise"]);
      assert.deepEqual(session.outputNames, ["elevation_normalized"]);
      const feeds = {
        input_map: new ort.Tensor(
          "float32",
          Float32Array.from(values, (meters) => (meters - mean) / std),
          [1, 1, parent.height, parent.width],
        ),
        noise: new ort.Tensor("float32", noise, [1, 4, parent.height, parent.width]),
      };
      const { elevation_normalized: output } = await session.run(feeds);
      assert.deepEqual(Array.from(output.dims), [
        1,
        1,
        2 * parent.height - 16,
        2 * parent.width - 16,
      ]);
      const left = region.x - (2 * parent.x + api.HALO);
      const top = region.y - (2 * parent.y + api.HALO);
      const expected = Float32Array.from(
        api.crop(output.data, output.dims[3], left, top, region.width, region.height),
        (value) => value * std + mean,
      );
      const actual = await generate(zoom, region.x, region.y, region.width, region.height);
      assert.equal(actual.model, name);
      near(actual.values, expected, 2e-5 * std);
    } finally {
      await session.release();
    }
  }
  console.log("z1–z20 canonical worker blocks match direct ONNX inference");

  // Compare four blocks with one inference over the same area. Checking a
  // canonical block against its own model input cannot detect padding seams.
  const seamRequest = { ...request, seed: 8489813483597520218n };
  const seamRegion = { zoom: 20, x: -8620672, y: 1242368, width: 128, height: 128 };
  const tiled = await generator.generate(seamRegion, seamRequest);
  const continuous = await generator.generateUncached(seamRegion, seamRequest);
  near(tiled.values, continuous.values, 0.001);
  console.log("z20 tiled and continuous inference agree across both block boundaries");
  await checkCoastlineTiles(api, runtime);
})().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
