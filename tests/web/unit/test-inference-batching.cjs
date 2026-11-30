const assert = require("node:assert/strict");
const { loadModules } = require("../support/test-support.cjs");

(async () => {
  let active = 0,
    maximum = 0,
    fail = false;
  const physical = [];
  const ort = {
    env: { wasm: {} },
    Tensor: class {
      constructor(_type, data, dims) {
        Object.assign(this, { data, dims });
      }
    },
    InferenceSession: {
      async create(_file, options) {
        return {
          async run(inputs) {
            active++;
            maximum = Math.max(maximum, active);
            physical.push({ provider: options.executionProviders[0], inputs });
            await Promise.resolve();
            active--;
            if (fail) throw new Error("test GPU failure");
            const input = inputs.noise;
            return {
              elevation_normalized: {
                data: Float32Array.from(input.data, (value) => value * 2),
                dims: input.dims,
              },
            };
          },
          async release() {
            assert.equal(active, 0);
          },
        };
      },
    },
  };
  const { api, load } = loadModules({ navigator: { gpu: {} }, ort });
  const make = (query) => new api.InferenceRuntime(new URLSearchParams(query), () => {}, ort);
  api.ModelRuntime.prototype.elevationNormalization = async () => ({ mean: 0, std: 1 });
  const gpu = make("batch=4");
  const model = await gpu.sessionFor(0);
  const inputs = (value, rows = 2) => ({
    noise: gpu.tensor(new Float32Array(rows * 2).fill(value), [1, 1, rows, 2]),
  });
  const output = await Promise.all(
    Array.from({ length: 8 }, (_, index) => gpu.run(model, inputs(index))),
  );
  assert.equal(physical.length, 2, "eight independent inputs use two ONNX calls");
  assert.equal(maximum, 1, "batching never overlaps ONNX sessions");
  for (let index = 0; index < output.length; index++) {
    assert.deepEqual(Array.from(output[index].elevation_normalized.data), [
      index * 2,
      index * 2,
      index * 2,
      index * 2,
    ]);
    assert.deepEqual(Array.from(output[index].elevation_normalized.dims), [1, 1, 2, 2]);
  }
  output[0].elevation_normalized.data.fill(999);
  assert.equal(output[1].elevation_normalized.data[0], 2, "each result owns its split output");
  assert.equal(gpu.metrics.inferenceBlocks, 8);
  assert.equal(gpu.metrics.batchedRuns, 2);
  assert.equal(gpu.metrics.maxBatchSize, 4);
  const before = physical.length;
  await Promise.all([
    gpu.run(model, inputs(1)),
    gpu.run(model, inputs(2, 3)),
    gpu.run(model, inputs(3)),
  ]);
  assert.equal(physical.length - before, 2, "different tensor shapes cannot share a batch");
  const cancelled = assert.rejects(
    gpu.run(model, inputs(10), () => {
      throw new Error("obsolete");
    }),
    /obsolete/,
  );
  const valid = gpu.run(model, inputs(11));
  await cancelled;
  assert.equal((await valid).elevation_normalized.data[0], 22);
  fail = true;
  const failed = await Promise.allSettled(
    Array.from({ length: 4 }, () => gpu.run(model, inputs(1))),
  );
  assert(failed.every((result) => result.status === "rejected"));
  fail = false;
  assert.equal(
    (await gpu.run(model, inputs(12))).elevation_normalized.data[0],
    24,
    "a failed batch cannot wedge the queue",
  );
  for (const query of ["mobile=1&batch=8", "backend=wasm&batch=8"]) {
    const runtime = make(query);
    const start = physical.length;
    await Promise.all(Array.from({ length: 4 }, () => runtime.run(model, inputs(2))));
    assert.equal(physical.length - start, 4, "mobile and explicit WASM retain single-input runs");
    assert.equal(runtime.metrics.maxBatchSize, 1);
  }
  const fallback = make("batch=8");
  fallback.runtime.sessionFor = async () => ({
    name: model.name,
    provider: { name: "wasm" },
    session: { run: (feeds) => ({ elevation_normalized: feeds.noise }) },
  });
  await Promise.all(Array.from({ length: 4 }, () => fallback.run(model, inputs(2))));
  assert.equal(fallback.size, 1, "automatic WASM fallback reduces dependency preparation");
  assert.equal(fallback.metrics.maxBatchSize, 1, "automatic fallback cannot execute GPU batches");

  const sent = [];
  const controller = new api.TileController({
    send: (request) => sent.push(request),
    onTile: (_data, tile) => tile,
    onStatus() {},
    onError: assert.fail,
  });
  controller.pipelineSize = 3;
  const identity = { seed: "1", zoom: 0, map: "elevation" };
  controller.setView(
    ["a", "b", "c", "d"].map((key) => ({ key })),
    identity,
  );
  const first = sent[0];
  assert.equal(first.ahead.length, 2);
  for (const key of ["a", "b", "c"])
    controller.receive({ id: first.id, key, type: "tile", provider: { label: "GPU" } }, false);
  assert.equal(controller.active, null);
  assert.equal(
    controller.tiles.size,
    3,
    "ordered replies fill the lookahead cache without another request",
  );
  controller.dispatch();
  assert.equal(controller.active.key, "d");
  assert(controller.active.id > first.id);
  controller.receive({ ...controller.active, type: "tile", provider: { label: "GPU" } }, false);
  controller.setView(
    ["e", "f", "g"].map((key) => ({ key })),
    identity,
  );
  const group = controller.active.id;
  controller.setView([{ key: "e" }, { key: "new" }], identity);
  assert.equal(sent.at(-1).type, "cancel", "an obsolete queued member cancels the group");
  for (const key of ["e", "f", "g"])
    controller.receive({ id: group, key, type: "cancelled" }, false);
  controller.dispatch();
  assert.equal(controller.active.key, "e");
  assert.deepEqual(
    controller.queued.map((job) => job.key),
    ["new"],
  );

  load("globe-topology.js");
  load("globe-tile-controller.js");
  const globe = new api.globe.GlobeTileController(
    {},
    (request) => sent.push(request),
    () => {},
  );
  globe.pipelineSize = 3;
  globe.seed = "1";
  globe.sequence = [0, 1, 2, 3].map((face) => ({
    key: `${face}:0:0:0`,
    face,
    depth: 0,
    tileX: 0,
    tileY: 0,
  }));
  globe.dispatch();
  const request = sent.at(-1);
  assert.equal(request.ahead.length, 2);
  for (const node of [request, ...request.ahead])
    globe.receive(
      {
        id: request.id,
        key: node.key,
        type: "tile",
        values: new Float32Array(1).buffer,
        vertexValues: new Float32Array(1).buffer,
      },
      false,
    );
  assert.equal(globe.tiles.size, 3);
  assert.equal(globe.active, null);
  globe.dispatch();
  assert.equal(globe.active.face, 3);

  load("model-worker.js");
  const replies = [];
  let handler;
  handler = api.createWorkerHandler(
    { metrics: { modelRuns: 0 } },
    {
      cache: { hits: 0, bytes: 0 },
      async generate(region, request) {
        request.assertCurrent();
        return {
          ...region,
          values: new Float32Array(region.width * region.height),
          model: "z0",
          provider: { name: "webgpu" },
        };
      },
    },
    (reply) => {
      replies.push(reply);
      if (reply.type === "tile" && reply.key === "a") handler({ data: { type: "cancel", id: 2 } });
    },
  );
  await handler({
    data: {
      ...identity,
      type: "generate",
      id: 1,
      key: "a",
      x: 0,
      y: 0,
      width: 1,
      height: 1,
      ahead: [
        { key: "b", x: 2 },
        { key: "c", x: 3 },
        { key: "ignored", x: 4 },
      ],
    },
  });
  assert.deepEqual(
    replies.filter((reply) => reply.type !== "status").map((reply) => [reply.key, reply.type]),
    [
      ["a", "tile"],
      ["b", "cancelled"],
      ["c", "cancelled"],
    ],
  );
  fail = false;
  const metricRuntime = make("backend=wasm");
  metricRuntime.runtime.elevationNormalization = async () => ({ mean: 100, std: 10 });
  const parentMeters = new Float32Array(4).fill(120);
  const metricOutput = await metricRuntime.run(await metricRuntime.sessionFor(1), {
    input_map: metricRuntime.tensor(parentMeters, [1, 1, 2, 2]),
    noise: metricRuntime.tensor(new Float32Array(4).fill(2), [1, 1, 2, 2]),
  });
  assert.deepEqual(Array.from(physical.at(-1).inputs.input_map.data), [2, 2, 2, 2]);
  assert.deepEqual(
    Array.from(parentMeters),
    [120, 120, 120, 120],
    "cached meters remain unchanged",
  );
  assert.deepEqual(Array.from(metricOutput.elevation_normalized.data), [140, 140, 140, 140]);
  console.log(
    "GPU microbatches, shape/ownership/cancellation, fallback isolation, ordered lookahead and group cancellation passed",
  );
})().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
