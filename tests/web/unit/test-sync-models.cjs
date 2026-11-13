const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const { spawnSync } = require("node:child_process");
const { demoDir, demoRequire, loadModules } = require("../support/test-support.cjs");

(async () => {
  const { api } = loadModules();
  assert.equal(api.MAX_ZOOM, 20);
  for (let zoom = 0; zoom <= 20; zoom++)
    api.validateRegion({ zoom, x: 0, y: 0, width: 1, height: 1 });
  assert.throws(() => api.validateRegion({ zoom: 21, x: 0, y: 0, width: 1, height: 1 }), /0..20/);
  const runtime = new api.ModelRuntime({}, new URLSearchParams(), () => {});
  await assert.rejects(runtime.sessionFor(21), /0..20/);

  const schema = path.resolve(
    path.dirname(demoRequire.resolve("onnxruntime-web")),
    "../lib/onnxjs/ort-schema/protobuf/onnx.js",
  );
  const { onnx } = require(schema);
  const temporary = fs.mkdtempSync(path.join(os.tmpdir(), "terrain-z20-sync-"));
  try {
    const demo = path.join(temporary, "demo"),
      weights = path.join(temporary, "weights");
    fs.mkdirSync(path.join(demo, "assets/models"), { recursive: true });
    fs.symlinkSync(path.join(demoDir, "node_modules"), path.join(demo, "node_modules"), "dir");
    for (const file of [
      "sync-models.cjs",
      "project-paths.cjs",
      "package-lock.json",
      "prepare-runtime.cjs",
    ])
      fs.copyFileSync(path.join(demoDir, file), path.join(demo, file));
    for (let z = 0; z <= 20; z++) {
      const directory = path.join(
        weights,
        z === 0 ? "z0_generator/latest" : `zn_map_upscaler/${api.modelName(z)}/latest`,
      );
      fs.mkdirSync(directory, { recursive: true });
      const model = onnx.ModelProto.create({
        graph: {
          input: (z === 0 ? ["noise"] : ["input_map", "noise"]).map((name) => ({ name })),
          output: [{ name: "elevation_normalized" }],
        },
      });
      fs.writeFileSync(
        path.join(directory, z === 0 ? "generator.onnx" : "upscaler.onnx"),
        onnx.ModelProto.encode(model).finish(),
      );
      const stats = { elevation_mean_m: -2000 + z * 10, elevation_std_m: 2400 + z * 20 };
      fs.writeFileSync(
        path.join(directory, z === 0 ? "metadata.json" : "dataset_stats.json"),
        JSON.stringify(
          z === 0
            ? { dataset_stats: stats, elevation_normalization: { mean_m: -2000, std_m: 2400 } }
            : { stats, normalization: { mean_m: -2000, std_m: 2400 } },
        ),
      );
    }
    const stale = path.join(demo, "assets/models/z21s.onnx");
    fs.writeFileSync(stale, "old synthetic model");
    const result = spawnSync(
      process.execPath,
      [path.join(demo, "sync-models.cjs"), "--weights-dir", weights],
      { encoding: "utf8" },
    );
    assert.equal(result.status, 0, result.stderr);
    const manifest = JSON.parse(
      fs.readFileSync(path.join(demo, "assets/models/manifest.json"), "utf8"),
    );
    assert.deepEqual(
      Object.keys(manifest.models),
      Array.from({ length: 21 }, (_, z) => api.modelName(z)),
    );
    assert.deepEqual(Object.keys(manifest.normalization), Object.keys(manifest.models));
    assert.equal(manifest.normalization.z10.mean, manifest.normalization.z0.mean);
    assert.equal(manifest.normalization.z10.std, manifest.normalization.z0.std);
    assert.notEqual(
      manifest.normalization.z10.stats.elevation_mean_m,
      manifest.normalization.z0.stats.elevation_mean_m,
    );
    assert(fs.existsSync(path.join(demo, "assets/models/z20s.onnx")));
    assert(!fs.existsSync(stale), "sync removes exports above z20");
    const inconsistent = path.join(weights, "zn_map_upscaler/z5/latest/dataset_stats.json");
    const document = JSON.parse(fs.readFileSync(inconsistent, "utf8"));
    document.normalization.mean_m += 1;
    fs.writeFileSync(inconsistent, JSON.stringify(document));
    const rejected = spawnSync(
      process.execPath,
      [path.join(demo, "sync-models.cjs"), "--weights-dir", weights],
      { encoding: "utf8" },
    );
    assert.notEqual(rejected.status, 0);
    assert.match(rejected.stderr, /must use the exported z0 normalization/);
    console.log(
      "Web sync includes z11s through z20s, removes higher exports, and rejects unsupported inference",
    );
  } finally {
    fs.rmSync(temporary, { recursive: true, force: true });
  }
})().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
