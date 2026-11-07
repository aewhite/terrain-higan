const { loadModules, near, demoDir, demoRequire } = require("../support/test-support.cjs");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { createHash } = require("node:crypto");
const ort = demoRequire("onnxruntime-node");

(async () => {
  const messages = [];
  const { api, context } = loadModules();
  const options = new URLSearchParams("backend=wasm");
  const nodeOrt = {
    env: { wasm: { numThreads: 1 } },
    Tensor: ort.Tensor,
    InferenceSession: { create: (file) => ort.InferenceSession.create(path.join(demoDir, file)) },
  };
  context.fetch = async () => ({
    ok: true,
    json: async () =>
      JSON.parse(fs.readFileSync(path.join(demoDir, "assets/models/manifest.json"), "utf8")),
  });
  const runtime = new api.InferenceRuntime(options, (message) => messages.push(message), nodeOrt);
  const modelRuntime = runtime.runtime;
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
  const overlap = await generate(0, 48, -24, 32, 48);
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
  const deep = await generate(10, -7, -3, 16, 16);
  assert([...deep.values].every(Number.isFinite));
  generator.cache.clear();
  const freshDeep = await generate(10, -7, -3, 16, 16);
  assert.deepEqual(
    Array.from(deep.values),
    Array.from(freshDeep.values),
    "z10 is history-invariant",
  );
  assert.notEqual(await runtime.sessionFor(9), await runtime.sessionFor(10));
  assert.equal(deep.model, "z10");
  console.log("Canonical blocks, cropped cache reuse, and z10 history invariance passed");

  const schema = path.resolve(
    path.dirname(demoRequire.resolve("onnxruntime-web")),
    "../lib/onnxjs/ort-schema/protobuf/onnx.js",
  );
  const { onnx } = require(schema);
  const noise = await api.upscalerNoise(4829347n, 10, 0, 0, 24, 24);
  const manifest = JSON.parse(
    fs.readFileSync(path.join(demoDir, "assets/models/manifest.json"), "utf8"),
  );
  for (let zoom = 1; zoom <= 10; zoom++) {
    const name = api.modelName(zoom);
    const calibration = manifest.normalization[name];
    const scale = calibration.stats.residual_divisor;
    const [minimum, maximum] = calibration.globalBounds;
    const model = onnx.ModelProto.decode(
      fs.readFileSync(path.join(demoDir, `assets/models/${name}.onnx`)),
    );
    assert.deepEqual(
      model.graph.input.map((input) => input.name),
      ["input_map", "noise"],
    );
    const resizeModes = model.graph.node
      .filter((node) => node.opType === "Resize")
      .map((node) =>
        Buffer.from(node.attribute.find((attribute) => attribute.name === "mode").s).toString(),
      )
      .sort();
    assert.deepEqual(resizeModes, ["nearest"]);
    const sinh = model.graph.node.find((node) => node.opType === "Sinh");
    const multiply = model.graph.node.find(
      (node) => node.opType === "Mul" && node.input.includes(sinh.output[0]),
    );
    const scaleTensor = model.graph.initializer.find(
      (tensor) => tensor.name === multiply.input.find((input) => input !== sinh.output[0]),
    );
    assert.equal(
      Buffer.from(scaleTensor.rawData).readFloatLE(),
      Math.fround(scale),
      `${name} embeds its measured residual scale`,
    );
    model.graph.output.push(
      onnx.ValueInfoProto.create({ name: sinh.output[0], type: model.graph.output[0].type }),
    );
    const session = await ort.InferenceSession.create(onnx.ModelProto.encode(model).finish());
    const parents = [0, -3.5, 4.42].map((elevation) => new Float32Array(24 * 24).fill(elevation));
    parents.push(Float32Array.from({ length: 24 * 24 }, (_, pixel) => Math.sin(pixel * 0.7)));
    for (const previousParent of parents) {
      const parent = previousParent;
      const inputs = {
        input_map: new ort.Tensor("float32", previousParent, [1, 1, 24, 24]),
        noise: new ort.Tensor("float32", noise, [1, 4, 24, 24]),
      };
      const output = await session.run(inputs);
      const outputWidth = output.elevation_normalized.dims[3];
      const expected = Float32Array.from(output[sinh.output[0]].data, (value, pixel) => {
        const row = Math.floor(pixel / outputWidth) + 8;
        const column = (pixel % outputWidth) + 8;
        const parentRow = Math.floor(row / 2);
        const parentColumn = Math.floor(column / 2);
        const referenceElevation = parent[parentRow * 24 + parentColumn];
        const gx = Math.fround(
          Math.fround(
            parent[parentRow * 24 + parentColumn + 1] - parent[parentRow * 24 + parentColumn - 1],
          ) * 0.5,
        );
        const gy = Math.fround(
          Math.fround(
            parent[(parentRow + 1) * 24 + parentColumn] -
              parent[(parentRow - 1) * 24 + parentColumn],
          ) * 0.5,
        );
        const horizontal = Math.fround(referenceElevation + (column % 2 ? 1 : -1) * gx * 0.25);
        const elevation = Math.fround(horizontal + (row % 2 ? 1 : -1) * gy * 0.25);
        const interpolationDelta = Math.fround(elevation - referenceElevation);
        const totalResidual = Math.fround(
          Math.fround(value * Math.fround(scale)) + interpolationDelta,
        );
        const elevationValue = Math.fround(referenceElevation + totalResidual);
        const tailScale = Math.max(Math.fround(0.01 * (maximum - minimum)), 2 ** -23);
        if (elevationValue < minimum)
          return minimum - tailScale * Math.log1p((minimum - elevationValue) / tailScale);
        if (elevationValue > maximum)
          return maximum + tailScale * Math.log1p((elevationValue - maximum) / tailScale);
        return elevationValue;
      });
      near(output.elevation_normalized.data, expected, 1e-5);
    }
    await session.release();
  }
  console.log("z1-z10 residual formula passed");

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
  console.log("Bundle integrity and actual provider routing passed");
})().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
