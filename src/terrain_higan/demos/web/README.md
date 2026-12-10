# Terrain HiGAN Web Demo

The web demo supports z0–z20, including z11s through z20s. Weight syncing
reads all 21 models from their `latest` directories. The map, globe, and walking
views can reach z20; walking keeps distant terrain progressively coarser.

## GitHub Pages

The workflow in [deploy-pages.yml](../../../../.github/workflows/deploy-pages.yml)
publishes the map at `https://aewhite.github.io/terrain-higan/` and the globe at
`https://aewhite.github.io/terrain-higan/globe.html`.
In the repository's **Settings → Pages**, select **GitHub Actions** as the source.
Push demo changes to `main`, or run **Deploy web demo to GitHub Pages** manually
from the Actions tab on `main`.

The build downloads the `onnx-weights-v3.tar.gz` release asset from the
`onnx-weights-v3` tag, verifies its SHA-256, installs the pinned browser runtime,
synchronizes all 21 ONNX models, and runs the web unit tests. It uploads only
HTML, JavaScript, CSS, and the generated model/runtime assets. The weights,
dependencies, and staged site remain generated artifacts outside Git.

To publish new weights, create another release archive with the same directory
layout, then update `ONNX_WEIGHTS_TAG` and `ONNX_WEIGHTS_SHA256` in the workflow.
The archive needs `z0_generator/latest/generator.onnx` and its `metadata.json`,
plus `zn_map_upscaler/z1/latest/upscaler.onnx` through `z10`,
`zn_map_upscaler/z11s/latest/upscaler.onnx` through `z20s/latest/upscaler.onnx`, and each level's `dataset_stats.json`.

## 2D map relief

The map starts in **Elevation**, with green lowlands, brown highlands, pale
peaks, and blue depth tints. **Terrain** uses muted land and ocean colors.
Both palettes default to unblurred lighting at the model's true slope (1×).
Enable **Blur** to blend broad and fine hillshade and smooth fractional zooms.
The **Vertical exaggeration** menu strengthens lighting on shallow slopes.
Both settings are saved in shared view URLs. Elevation follows the
[Terrain Diffusion relief renderer](https://github.com/xandergos/terrain-diffusion/blob/master/terrain_diffusion/inference/relief_map.py)
and the published figure's row orientation. The Elevation palette uses a fixed
range from sea level to 9,000 m on land and a fixed depth scale at sea.
Elevation readouts use the original heights.

## Globe viewer

Open `/src/terrain_higan/demos/web/globe.html` on the same server for the 3D
viewer, or follow **3D globe** from the map. Both pages share the panel
design, palettes, seed controls, local ONNX exports, and worker runtime. The globe
generates an Earth-sized planet with its own seed identity; it does not reproduce
the infinite map's locations or real Earth's continents.

Run `npm ci` and `npm run sync-models` in this directory after updating. Installation
also copies pinned Three.js browser assets and their licenses into the
ignored runtime directory. Rendering requires WebGL2. Inference uses the
WebGPU-first provider policy at every level, with WASM as the fallback.
The globe supports the complete z0–z20 hierarchy.

- Pinch with two fingers to zoom and pan on touch screens. Lifting one finger
  resumes rotation; pinching does not place distance measurements.
- A blank shaded planet appears while the first coarse tiles load. Once those
  six coarse faces are ready, the planet shows generated terrain immediately
  and refines it in place. The progress bar stays visible until full detail is ready.
- Drag to carry the grabbed surface location with the pointer. Movement naturally
  slows as ground resolution increases. Wheel zoom follows the pointer; `+` and
  `-` zoom at the center. Terrain detail reaches z20, with camera clearance
  above the displayed terrain, water, or seabed. The minimum clearance depends on
  physical viewport resolution and local S2 sample spacing; the maximum
  altitude is five Earth radii.
- Click two surface points for a great-circle distance. Dragging does not place
  points. A third click starts again; Clear or `Escape` removes the measurement.
  Measurement arcs add segments as you zoom in so their chords stay above the surface.
- Terrain mode places water at sea level and colors it using generated bathymetry.
  Oceans use rich blue offshore and brighter coastal blues in shallow water.
  Elevation and Contours expose the seabed. Pointer elevation always reports the
  generated terrain height, including negative values below water.
- Stars fade into the background at orbital distances and disappear when zooming
  toward the surface.
- Advanced offers true-scale relief (default), 5× or 10× exaggeration. Seed,
  palette, camera position/up direction, and exaggeration survive URL reloads.
  Links between pages carry the seed and palette while each viewer keeps its own
  camera representation.
  Saved camera positions support the full latitude range from −90° to +90°.
- `Home` restores the orbital view, `R` randomizes, `F` hides the panel, and `?`
  opens help. The scale represents the center of the view. Statistics use a
  28×18 grid of visible reference-sphere rays, excluding sky, and sample the
  displayed terrain at those directions. They are sampled screen-view statistics,
  rather than exact global or area-weighted statistics.

The globe uses S2’s six quadratic cube faces with `16 * 2^level` samples per side
(S2 cell level `level + 4`). Nominal z0 sample spacing is about 576 km, compared
with the planar model’s 524 km. S2 cells vary in area and local sample spacing.
The projection follows [Google S2’s coordinate transforms](https://github.com/google/s2geometry/blob/master/src/s2/s2coords.h),
with the axes rotated to the renderer’s Y-up convention.

Globe lighting uses a local sun 45° above the tangent plane. In orbit,
**Elevation** uses upper-right light and shades the terrain slopes at 6× their
true scale. It shares the 2D map's fixed elevation palette. The relief control
sets the geometry scale separately. Other palettes use
upper-left light, and walking shades the terrain at its displayed scale.

Model levels are independent of mesh subdivision. Canonical center samples have
cross-face halos, globe-specific Philox noise, and a fixed four-sample overlap
collar that blends model predictions in neighboring chart frames. Children use
the finalized parent values. Three-way corner continuation projects the extended cube chart onto its dominant
face. Boundary ownership is deterministic. S2 changes generated worlds for a
given seed; the versioned cache identity prevents reuse of old blocks.

Blending can smooth chart boundaries and change learned residual statistics;
it does not make the models spherical or guarantee geophysical realism. All
terrain comes from the existing models. The 128 MiB inference cache stores raw
and finalized blocks separately. Display capacity follows the tiles required by
the current physical viewport, with a minimum of 512 tiles and 128 spare entries;
eviction disposes GPU resources. Selection culls the S2 quadtree against the
viewport and horizon before requesting fine tiles. All six z2 root tiles stay
cached, including when offscreen. Offscreen regions remain coarse spatial patches
in every committed mesh set, so rotating the camera reveals terrain immediately
while detailed meshes catch up. Offscreen fine tiles do not trigger inference.
The geometry-node LRU retains at most 4,096 nodes or four times the
current selection size, whichever is larger; eviction also releases child references.
Cached child bounds and projection samples keep camera updates separate
from inference. Geometry refines to the camera's selected spatial patches immediately,
even when only a coarse model tile is available. Each patch reprojects its nearest
available ancestor's elevations and shares that ancestor's native texture. Zooming
therefore concentrates polygons near the camera without waiting for neural inference
or displaying giant flat parent triangles. Individual completed tiles replace their
own patches without a four-sibling loading barrier.
Orbit mesh updates use a 4 ms work budget per frame, yielding during stitching and
vertex construction. The existing mesh set stays visible until its replacements
can be swapped together, preserving shared edges. Only one replacement set is
prepared at a time; camera changes cancel obsolete work and release its meshes.
Progress remains active until both inference and mesh preparation finish.
Hidden replacement meshes upload one at a time into a 1px render target before
the visible swap, spreading geometry/texture uploads over animation frames.
The existing globe remains visible and interactive throughout preparation.
Only coarse roots and final visible model tiles are requested for display, center-first;
intermediate model dependencies remain the generator's responsibility. Offscreen
display requests release the queue immediately. Obsolete dependency chains stop
before launching more inference, and queued obsolete jobs are skipped. Running
inference can finish and cache its block; current consumers retry cancelled shared
claims while reusing completed blocks. Hidden cached
model tiles do not allocate meshes, and unchanged frames do not render again.
Preview patches choose 4–64 subdivisions using camera distance, spherical curvature,
source-height curvature, and actual S2 chart interpolation error, targeting a
quarter-physical-pixel geometric error. Native patches use at least 16 subdivisions
through z8 and 32 for z9 and above; nonlinear chart regions can refine
above those minima. Subdivisions always cover the camera-refined spatial footprint rather than
the coarse source's original area. Mesh construction caches halo points and shares static
UV/index layouts. Height lookups use face/depth indexes rather than sorting
the tile cache, and pointer readouts are coalesced to animation frames.
Shared edge polylines and canonical corner constraints align neighboring meshes
across face boundaries, subdivision counts, and model LODs. Finer boundary vertices
follow the coarser edge in 3D rather than independently projecting onto the sphere;
skirts provide secondary coverage. Metric-correct normals avoid artificial shading
seams on flat terrain. Refinement is screen-driven and limited to
z20. Refinement measures projected model-sample spacing in physical screen pixels,
including device pixel ratio, and refines when samples exceed 1.5 pixels on desktop
or two pixels on mobile. The mobile camera clearance follows that spacing so z20
remains reachable.
This tolerates near-pixel detail instead of forcing another model level when a
sample is just over one pixel, which would halve its spacing again.
The former 48-branch refinement cap is removed. Native center samples feed color
textures without the old half-pixel averaging; separate vertex samples preserve
shared mesh boundaries. Camera clipping adapts to surface clearance, and local
mesh coordinates preserve precision at the finest levels. Camera clearance also
accounts for the vertex-interpolated surface used by coarse previews. Interior
vertex samples reuse the native texture halo instead of gathering those model
samples a second time; canonical cross-face vertices retain their original path.

The initial coarse model dependencies and worker sessions can take time to load.
The State row uses short, stable `Loading`, `Ready`, and `Error` labels. Ready is
debounced; model passes do not rewrite the status. Hover Error for its full cause.
The page remains navigable, and failures do not display substitute terrain. Globe
source and locally copied renderer assets participate in the existing model/code
bundle hash and reload policy.

### Globe checks

With models installed:

```sh
npm test
npm run test:integration
npm run test:models
npm run test:browser
npm run test:all
```

The browser runner starts a temporary server. `DEMO_URL` selects an existing server.
Install the default browser with `npx playwright install chromium` after `npm ci`.
`CHROME_PATH` selects an installed browser instead. The default headless run explicitly
uses SwiftShader WebGL2; use `HEADED=1` to check actual desktop GPU rendering.
Numerical checks cover all face boundaries and corners, noise aliases, actual
z0–z20 inference, native sample preservation, seed differences, and regeneration
after cache clearing. Navigation tests cover pixel-based LOD, Retina selection,
pole precision, grab direction, altitude sensitivity, and terrain clearance. Browser
checks cover navigation, capped z20 detail, pixel resolution, stable status, palettes, distance measurement, URL
reloads, Retina/polar views, and explicit inference failures. Reports and screenshots
go under `runs/globe-viewer/`. Software-rendered timing is not a desktop GPU frame
rate measurement.

LOD regression checks intentionally withhold all fine-model replies: they verify
deep-zoom spherical ray hits, camera-local polygon refinement, shared-texture
ownership, idle-frame suppression, and clearance above exaggerated coarse previews.
Lifecycle checks cancel active and queued inference, then verify that current
consumers recover shared work and reuse completed blocks. Navigation checks also
exercise bounded node retention and exact-pole camera restoration.
Seam regressions cover reversed face edges, mixed spatial/model LODs, three-way
corners, polar chart interpolation error, and radial normals on constant-height terrain.

The performance check isolates viewport selection, tile construction, and height
sampling from ONNX and WebGL. It reports CPU timings at 1280×900 and asserts cached
selection, viewport culling, mesh/normal agreement, and geometry picking.
Timings are diagnostic, not machine-dependent pass/fail thresholds.

Source boundaries: `globe-topology.js` defines coordinates/units/geodesics;
`globe-mesh.js` reconciles shared mesh edges and corners;
`globe-terrain.js` owns spherical model blocks and reconciliation;
`globe-worker.js` coordinates generation and one serialized ONNX runtime;
`globe-tile-controller.js` schedules adaptive tiles and their display cache;
`globe-renderer.js` owns Three.js meshes, picking, lighting, and overlays;
`globe-app.js` owns DOM, input, URLs, and readouts.

## 2D viewer

`index.html` is a static terrain explorer. Serve the repository root and visit
`/src/terrain_higan/demos/web/`; worker-based ONNX inference requires HTTP(S), not `file://`.

The viewer is intentionally viewport-first: it schedules only the `256 x 256` model
tiles intersecting the screen, at one model sample per physical screen pixel
(the canvas includes the display's device pixel ratio). Tiles are
requested center-first and drawn immediately as they arrive. A coordinator worker
owns a shared 128 MiB LRU of complete, grid-aligned `64 x 64` meter-space elevation
blocks at every generated level. Each missing block has one pending promise;
overlapping requests await that producer instead of duplicating inference.
Blocks are published only after inference completes and are never mutated.
Arbitrary requests, parent inputs, and rendering halos are assembled from those
canonical blocks, so request shape and colormap cannot change stored elevations.
Seed, camera
position, zoom, and colormap are retained in the URL hash. Its noise field is the
same coordinate-addressed Philox algorithm used by `terrain_higan.inference`. Matching
seeds alone do not promise identical neural terrain across providers or other
inference implementations; small rounding differences can grow through repeated upscaling.

Both viewers use one terrain worker with one ONNX Runtime instance and one serial
inference queue. WebGPU is preferred for every model, including z0 and mobile.
There are no nested inference workers or separate runtimes competing for the GPU,
and model inputs/results stay in the terrain worker instead of being copied or
transferred between workers. ONNX WASM threading stays at one; the legacy
`workers` and `threads` query parameters are ignored.

Desktop WebGPU combines up to four ready canonical blocks with matching models
and input shapes into one ONNX batch. Calls remain serialized in the terrain
worker; noise coordinates, block boundaries, and cache ownership stay unchanged.
The viewers send up to three ordered tile requests at a time, allowing generation
to continue between display frames while presentation still installs at most one
replacement per animation frame. Navigation cancels obsolete groups.
Mobile and WASM keep single-input inference and one tile request at a time.
Use `?batch=1` to disable desktop batching and lookahead for comparison, or
`?batch=2`, `?batch=4`, or `?batch=8` to select the desktop WebGPU batch limit.
The canvas dataset exposes `maxBatchSize`, `batchedRuns`, and `inferenceBlocks`
alongside the existing inference metrics.

Mobile retains 128px map display tiles, a 16 MiB terrain cache, at most four model
sessions, and bounded dependency preparation. WebGPU runs whole inference blocks.
The mobile WASM fallback disables CPU memory arenas and splits large outputs
into 32px z0 or 28px upscaler patches. The smaller upscaler patches leave room
for cardinal neighbors within the 24px parent input window. These windows
preserve the model's pixel-shuffle phase.
Generated mobile loaders cap the shared-memory reservation at 256 MiB for both
the CPU and WebGPU/JSEP builds, replacing the upstream 4 GiB maximum. The loader
transformation is checked against the pinned ONNX Runtime package.

The worker loads the WebGPU ONNX bundle when that API is available, otherwise the
smaller CPU bundle. ONNX’s WebGPU build also loads a WASM support module for
runtime bookkeeping. See the [ONNX Runtime WebGPU guide](https://onnxruntime.ai/docs/tutorials/web/ep-webgpu.html). Models come from `assets/models/`: z0 through z20. A model that cannot initialize on WebGPU falls back to WASM. The
Compute tooltip reports the actual provider or fallback reason. Switching from
WASM parents to WebGPU can change the generated world for an existing seed;
results are reproducible within the chosen backend, not identical across providers.

Z11 through z20 use their corresponding z11s through z20s checkpoints.
Super-level training references come from the frozen main patch refiner applied
to selected 5×5 predecessor-map crops. The refiner matches the target zoom
through z14, and z15–z20 reuse z14.
Each export embeds its
own measured residual scale and stats-derived fixed bounds, initialized from the level's
`data/stats/zN/stats.json`. ONNX receives `input_map` and `noise` in the model's
declared units; the worker converts its z0-normalized output into meters
before caching, rendering, or walking.
Super-level residual statistics compare each generated reference with its
nearest-upscaled 5x5 parent. New z1 through z20 exports use bilinear parent
upsampling and add the learned residual directly. Responsive clipping applies
fixed dataset-derived residual and pixel bounds.

Zoom changes reuse cached model tiles, with one filtered draw at fractional
scales when **Blur** is enabled.
Small pans crop the existing native-pixel mosaic instead of rebuilding it, and
elevation statistics wait until interaction pauses. Mobile display density is
bounded to reduce canvas and geometry work during gestures. The 2D viewer keeps
the committed mosaic interactive while a spare canvas prepares a new zoom or
extent. Preparation uses the same adaptive frame budget as the globe and uploads
at most one tile per animation frame. Native tile arrivals patch only their own
rectangle; they do not rebuild the entire cached image. Tile image creation is
deferred out of worker-message callbacks, and progress includes pending display
work. URL updates wait for input to settle, avoiding per-frame history writes
and Safari's history rate limit. Incoming
tiles replace the preview at native resolution. A separate bounded display cache
retains prior zoom levels; a new seed or colormap never displays another world's
preview. Obsolete display requests release immediately; shared block producers
already in progress can finish.

Rendering progress appears above the distance scale while work is pending. It
uses short single-line labels (Runtime, Download, Check, Load, Generate), then
disappears when the view is ready. Full failure details remain in the panel title
and the sidebar State readout; an allocation failure is labeled Out of memory. The ruler fills the
scale panel; its label uses that full width.

The ⛶ button at the top left enters fullscreen on supported browsers and is
hidden when unavailable. On iPhone, Safari’s Share → Add to Home Screen can open
the viewer as a standalone app (enable Open as Web App if shown).

On phones and tablets, controls start collapsed. Use the top-right menu button
to expand or collapse them. Keyboard shortcuts and the experimental walking
controls are hidden on mobile in both portrait and landscape.

Press `F` to enter map-only focus mode, keeping the distance scale in the map's
bottom-right corner. Press `F` again or `Escape` to restore the controls. Use the
keyboard icon or `?` to toggle the shortcuts dialog; `Escape` also dismisses it.
Zoom with the mouse wheel, a two-finger pinch, or `+` / `-` keys. Drag with one
finger to pan; two fingers can pan while pinching. The 2D camera zooms continuously;
wheel and keyboard zoom ease between scales. Inference uses the next native model
level, with cached terrain scaled while new detail loads. Shared URLs retain fractional zoom.

New 2D views and `Home` choose the nearest zoom level whose viewport covers
Earth’s surface area (about 510 million km²), accounting for screen size and
pixel density. A zoom level in a shared URL takes precedence.

Click or tap two map points to measure their
straight horizontal distance. The dashed line previews the distance before the
second point is placed; a third click starts another measurement. Distances use
the terrain's world-meter coordinates and display meters or kilometers, ignoring
elevation. Endpoints stay anchored while panning, zooming, or changing colormaps.
Clicking and dragging pans without placing a measurement point. The clear button
or `Escape` removes the measurement (after exiting focus mode, if active).
Changing the seed also clears it.

The `Contours` colormap draws minor and major elevation lines over a land-and-water
base. Lines are detected directly from the unblurred elevation field.
Its interval adapts from 1,000 m at continental levels
down to 10 m at the deepest model levels.

The controls show the model elevation at the pointer in real time. They also show
the exact minimum, maximum, mean, and standard deviation across the current
viewport once its visible tiles are ready.

The runtime assets are intentionally separate rather than embedded in one HTML
file. `npm ci` copies the pinned ONNX Runtime browser files into `assets/runtime/`.
The ONNX checkpoints under `assets/models/` are generated local artifacts and are
ignored by Git. `scripts/sync_latest_weights.sh` updates `.local/weights/` and
automatically installs z0 through z20 into the demo,
refreshing its bundle manifest. An optional weights destination is also used as
the source for the demo update. The Node dependencies must be installed first
with `npm ci` here. To refresh the demo independently, run `npm run sync-models`;
pass `--weights-dir /path/to/weights` to syncing, serving, and test commands when
using a weights directory other than `.local/weights/`.
Run it again after changing application HTML, JavaScript, CSS, or the pinned
runtime dependencies to refresh the code hash in the bundle manifest.
The server and tests compare all installed model hashes with the current exports
and refuse missing or stale files. `npm run check-models` runs that check alone.
The sync writes a bundle ID for the models and demo code after atomically replacing
changed ONNX files. The viewer shows its short ID and reloads when that ID changes, clearing model
sessions and elevation caches held by an older browser tab. The worker also
checks each ONNX file against the active bundle before opening a session.
Downloaded model files are retained in browser Cache Storage, independently of
loaded ONNX sessions. All downloaded levels remain cached; mobile session eviction
does not evict their files. Keys use model SHA-256 hashes, allowing 2D/globe workers,
page reloads, and UI-only bundle updates to reuse unchanged weights. Both downloaded
and cached bytes are verified before opening a session; damaged cache entries are
replaced. The progress label says `Read zX` for a disk-cache hit and `Download zX`
for a cache miss. Files are downloaded as needed, without preloading unused levels
or retaining every model in RAM. Cache Storage requires HTTPS or localhost and is
subject to browser storage quotas/eviction; when unavailable the worker uses the
HTTP cache with hash-versioned URLs. The manifest is still checked without caching
to detect model updates. The page shell remains responsive during model loading.

Only model output is rendered. If WebGPU initialization fails, the worker retries
with the WASM CPU backend. If inference still fails, the actual error remains
visible and no procedural terrain is substituted.

The main metrics show render state, visible tile progress, and elevation statistics.
The title's indicator is yellow while rendering and green when the view is ready;
failures turn it red and show the error in the State row. Both viewers show the
world seed in the main panel. Without a seed in the URL, the current timestamp in
milliseconds becomes the seed; clearing the seed field also selects a new timestamp.
The selected seed is saved in the URL for reproducible links and reloads.
Advanced contains the Compute provider, execution readout, current Model, and
weights bundle. Generation, noise, caching, and ONNX execution stay off the main
UI thread. The inference queue serializes session loading, execution, and mobile
session eviction. Cancellation skips obsolete queued work; an active model call
can finish and populate reusable cache blocks. The CPU fallback yields between
model calls so cancellation messages can be handled without another worker.
Both viewers monitor frame timing while rendering or interacting. Slow frames
increase the gap between model calls up to 32ms; smooth frames restore throughput.
Mobile gestures retain continuous inference with at least a 4ms gap between calls.
Healthy desktop gestures have no fixed gap; slow frames still activate pacing.
Gestures reduce globe mesh preparation to a 1.5ms cooperative budget per frame. Individual model
calls and uploads cannot be preempted. Monitoring stops when the viewer is idle.
For diagnosis, `?backend=wasm` forces CPU inference at every level.

Start the local server from the repository root:

```sh
node src/terrain_higan/demos/web/serve.cjs
```

Open http://127.0.0.1:4173/src/terrain_higan/demos/web/ locally.
The server binds loopback by default; set `HOST=0.0.0.0` for access from another device.
Pass another port as an argument if needed, for example
`node src/terrain_higan/demos/web/serve.cjs 4174`. This server supplies JavaScript MIME types for
both `.js` and `.mjs`, which the ONNX WASM module requires.
It also supplies `Cross-Origin-Opener-Policy: same-origin` and
`Cross-Origin-Embedder-Policy: require-corp`. Other static hosts must send these
headers for cross-origin isolation. The terrain worker uses one CPU thread for WASM fallback.

### HTTPS on the LAN

WebGPU requires HTTPS (or localhost). The server accepts `TLS_CERT` and `TLS_KEY`
environment variables pointing to PEM files; keep private keys outside the repository,
since the HTTP server serves the repository root.
The server blocks dotfiles and the private `src/overrides.py` configuration.

```sh
HOST=0.0.0.0 TLS_CERT="/path/to/server.pem" TLS_KEY="/path/to/server-key.pem" \
  node src/terrain_higan/demos/web/serve.cjs 4177
```

Open the HTTPS URL using your machine's LAN hostname or address. The certificate
must cover that hostname/address, and each client must trust its issuing CA.
Transfer only the public CA certificate to clients; keep CA/server private keys
outside the checkout. See [environment setup](../../../../docs/environment.md)
for configuration.

Use a WebGPU-capable browser such as current Chrome. Certificate warnings must be
resolved rather than bypassed for normal use.

Developer checks (Node 22+; dependencies are only for development):

```sh
cd src/terrain_higan/demos/web
npm ci
npm test
npm run sync-models
npm run test:models
npm run test:browser
SEAM_ONLY=1 npm run test:browser -- test-browser.cjs
npm run format:check
```

Tests live under [`tests/web/`](../../../../tests/web/) and are documented in the
[testing guide](../../../../tests/README.md). The runner starts and stops the browser
test server automatically unless `DEMO_URL` is set. Browser tests check native Retina
dimensions, one serialized ONNX runtime, visible terrain during zoom,
cached zoom-out, and consistency between neighboring coastline tiles and a
continuous request. `SEAM_ONLY=1` checks cache-history and halo/colormap
invariance, cached crops, cancellation, and the coastline regression. Large Retina views can take longer to
generate than small views.
The measurement check verifies mouse and touch
distances at device pixel ratios 1 and 2, meter/kilometer units, anchored endpoints,
navigation, clearing, and seed changes. Its screenshots go under `runs/demo-measurement/`.
Set `CHROME_PATH` or `DEMO_URL` to override the local Chrome path or server URL.
The worker test checks canonical block reuse, history-independent output, and the
z1–z20 residual formulas and each level's measured scale and stats-derived fixed bounds using the bundled ONNX models, plus z20 routing.
On a WebGPU-capable Mac, `MAX_ZOOM=20 node diagnose-backends.cjs` compares raw
elevations from headed Chrome's WebGPU and WASM workers at each zoom level.
`MODE=warm WARM_ZOOM=0 WARM_SIZE=32 WORLD_X=-293988345 WORLD_Y=31759354 node diagnose-backends.cjs`
checks that a z10 tile is identical after warming the cache in a separate worker.

## Source Boundaries

- `index.html` bootstraps bundle-versioned scripts; `styles.css` contains presentation.
- `app.js` owns DOM/camera/URL wiring, drawing, and readouts.
- `tile-controller.js` owns the display cache, visible tile queue, and active
  request group. IDs identify groups and keys identify their ordered replies,
  even when navigation returns to the same tile key.
- `model-worker.js` coordinates the shared cache, validates tagged requests, and
  composes generation/rendering. Cancellation releases the display request while
  bounded shared block production finishes. Obsolete replies cannot
  release a newer request or become current display tiles.
- `inference-runtime.js` initializes ONNX inside the terrain worker, batches
  compatible desktop WebGPU inputs, and serializes model calls without nested
  workers or input/output transfer copies between workers.
- `model-runtime.js` owns model verification, sessions, provider selection, and
  timing inside the terrain worker. Each tile carries its resolved model and provider.
- `terrain.js` owns block recursion, pending claims, canonical region assembly,
  and the shared block LRU. Stored buffers are owned copies; messages transfer
  separate assembled or cropped buffers.
- `noise.js`, `rendering.js`, and `terrain-common.js` contain the numerical
  functions, palette/shading code, and shared region/unit/statistics helpers.

These are scoped classic scripts with explicit APIs on `TerrainHiGAN`, loaded in
entry-point order. The worker remains a classic worker because the pinned ORT
integration uses `importScripts`. There is no bundler or server inference.
The Node server serves files only; no cache is shared between browser tabs.

Browser requests use safe integer pixel coordinates within +/-2^50 (with room
for their extents and halos). URL camera coordinates are meters. Realistic and
elevation rendering and contours use one-pixel halos. These are assembled from
the same canonical blocks and do not change raw terrain. Cache identity includes
seed, zoom, and block coordinates; the bundle is fixed for the coordinator's lifetime.

`npm test` checks pure functions, cache ownership, request lifecycles, and
bundle source coverage without model files. `npm run test:functional` adds
walking integration checks and CPU ONNX model checks. Use `npm run test:browser`
for browser workflows, `npm run test:performance` for repeated globe renderer
measurements, and `npm run test:all` to run every group. The Playwright
suite checks the real WASM worker, previews, errors, cancellation/navigation,
desktop/mobile canvases, and bundle reloads. Screenshots go under
`runs/demo-inference-refactor/`. The headed diagnostic checks actual WebGPU
availability and reports the provider that produced each result.
`test-webgpu-batching.cjs` compares batch sizes 1, 4, and 8 through z20, including
spherical corner/edge collars and vertex samples. It requires identical raw
values, checks cache-history independence and bounded desktop lookahead, and
exercises navigation with one display upload per frame. Set `WEBGPU_REQUIRED=1`
to fail instead of skipping its numerical checks when no GPU adapter is available.

Code/model bundle updates show a Reload notice instead of automatically resetting
the viewer. Reload when convenient to use the new bundle.

Model syncing verifies that every export uses the same z0 elevation calibration
and includes it in the bundle manifest. All ONNX input and output elevations use
shared z0-normalized units. At the worker boundary, cached meters are normalized
with that one mean/std before inference and outputs are converted back to meters.
Terrain caches, worker replies, renderers, and walking physics use meters.
Regenerate stats, retrain, re-export, and sync after changing z0 calibration.
