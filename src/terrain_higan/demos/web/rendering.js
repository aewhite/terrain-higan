"use strict";
globalThis.TerrainHiGAN ||= {};
(() => {
  const { clamp, crop, elevationMeters, metersPerPixel } = TerrainHiGAN;
  const RELIEF_VERTICAL_EXAGGERATION = 6; // Globe hillshade
  const relief = {
    landGamma: 0.7,
    terrainStart: 0.25,
    landMaxElevation: 9000,
    hillshadeGamma: 0.85,
    ambientLight: 0.35,
    directionalLight: 0.65,
    azimuthDegrees: 315,
    altitudeDegrees: 45,
    oceanReferenceDepth: 10000,
    coastColor: [0.68, 0.88, 1],
    deepOceanColor: [0, 0.1, 0.45],
  };
  // Control points of Matplotlib's terrain colormap.
  const terrainStops = [
    [0, 0.2, 0.2, 0.6],
    [0.15, 0, 0.6, 1],
    [0.25, 0, 0.8, 0.4],
    [0.5, 1, 1, 0.6],
    [0.75, 0.5, 0.36, 0.33],
    [1, 1, 1, 1],
  ];
  const realisticOceanStops = [
    [-11000, 29, 56, 129],
    [-4000, 42, 81, 164],
    [-1000, 47, 93, 177],
    [-200, 51, 106, 187],
    [-50, 57, 126, 194],
    [-10, 69, 151, 202],
    [-0.001, 89, 172, 207],
  ];
  const realisticLandStops = [
    [0, 201, 189, 123],
    [100, 108, 152, 80],
    [700, 84, 117, 72],
    [1400, 149, 128, 100],
    [2000, 133, 133, 128],
    [3000, 158, 146, 127],
    [4000, 183, 173, 159],
    [4850, 211, 209, 204],
    [5000, 244, 246, 247],
    [9000, 244, 246, 247],
  ];

  function interpolate(low, high, fraction) {
    return low + (high - low) * fraction;
  }
  function contourInterval(zoom) {
    if (zoom <= 10) return 1000;
    if (zoom <= 14) return 250;
    if (zoom <= 18) return 50;
    return 10;
  }

  // Terrain Diffusion's relief map blends hillshade at two spatial scales.
  const broadKernel = gaussianKernel(6);
  const detailKernel = gaussianKernel(1.2);

  function gaussianKernel(sigma) {
    const radius = Math.round(4 * sigma);
    const kernel = Array.from({ length: 2 * radius + 1 }, (_, index) =>
      Math.exp(-0.5 * ((index - radius) / sigma) ** 2),
    );
    const sum = kernel.reduce((total, weight) => total + weight, 0);
    return kernel.map((weight) => weight / sum);
  }

  function blurElevation(elevation, width, height, kernel) {
    const radius = (kernel.length - 1) / 2;
    const horizontal = new Float32Array(elevation.length);
    const blurred = new Float32Array(elevation.length);
    for (let y = 0; y < height; y++)
      for (let x = 0; x < width; x++) {
        let value = 0;
        for (let offset = -radius; offset <= radius; offset++)
          value += kernel[offset + radius] * elevation[y * width + clamp(x + offset, 0, width - 1)];
        horizontal[y * width + x] = value;
      }
    for (let y = 0; y < height; y++)
      for (let x = 0; x < width; x++) {
        let value = 0;
        for (let offset = -radius; offset <= radius; offset++)
          value +=
            kernel[offset + radius] * horizontal[clamp(y + offset, 0, height - 1) * width + x];
        blurred[y * width + x] = value;
      }
    return blurred;
  }

  function singleScaleHillshade(elevation, width, height, gradientScale, map) {
    const shade = new Float32Array(elevation.length);
    const azimuth = (relief.azimuthDegrees * Math.PI) / 180,
      altitude = (relief.altitudeDegrees * Math.PI) / 180;
    // Terrain Diffusion's published figure flips the source rows before display.
    const lightX =
      (map === "elevation" ? Math.cos(azimuth) : Math.sin(azimuth)) * Math.cos(altitude);
    const lightY =
        (map === "elevation" ? Math.sin(azimuth) : -Math.cos(azimuth)) * Math.cos(altitude),
      lightZ = Math.sin(altitude);
    for (let y = 0; y < height; y++)
      for (let x = 0; x < width; x++) {
        const index = y * width + x;
        const left = elevation[y * width + Math.max(0, x - 1)],
          right = elevation[y * width + Math.min(width - 1, x + 1)];
        const above = elevation[Math.max(0, y - 1) * width + x],
          below = elevation[Math.min(height - 1, y + 1) * width + x];
        const gradientX = (right - left) * gradientScale,
          gradientY = (below - above) * gradientScale;
        const illumination =
          (-gradientX * lightX - gradientY * lightY + lightZ) / Math.hypot(gradientX, gradientY, 1);
        shade[index] = Math.max(0, illumination);
      }
    return shade;
  }

  function computeHillshade(
    elevation,
    width,
    height,
    sampleSpacingMeters,
    map,
    { blur = false, exaggeration = 1 } = {},
  ) {
    const gradientScale = exaggeration / (2 * sampleSpacingMeters);
    const shade = singleScaleHillshade(
      blur ? blurElevation(elevation, width, height, broadKernel) : elevation,
      width,
      height,
      gradientScale,
      map,
    );
    const detail = blur
      ? singleScaleHillshade(
          blurElevation(elevation, width, height, detailKernel),
          width,
          height,
          gradientScale,
          map,
        )
      : null;
    for (let index = 0; index < shade.length; index++) {
      const light = detail ? 0.75 * shade[index] + 0.25 * detail[index] : shade[index];
      shade[index] = light ** relief.hillshadeGamma;
    }
    return shade;
  }

  function terrainColor(position, pixels, index, intensity = 1) {
    let right = terrainStops.length - 1;
    for (let stop = 1; stop < terrainStops.length; stop++)
      if (position <= terrainStops[stop][0]) {
        right = stop;
        break;
      }
    const low = terrainStops[right - 1],
      high = terrainStops[right];
    const fraction = clamp((position - low[0]) / (high[0] - low[0]), 0, 1);
    const scale = intensity * 255;
    pixels[index] = interpolate(low[1], high[1], fraction) * scale;
    pixels[index + 1] = interpolate(low[2], high[2], fraction) * scale;
    pixels[index + 2] = interpolate(low[3], high[3], fraction) * scale;
  }

  function oceanColor(elevation, pixels, index) {
    const fraction = clamp(-elevation / relief.oceanReferenceDepth, 0, 1) ** relief.landGamma;
    pixels[index] = interpolate(relief.coastColor[0], relief.deepOceanColor[0], fraction) * 255;
    pixels[index + 1] = interpolate(relief.coastColor[1], relief.deepOceanColor[1], fraction) * 255;
    pixels[index + 2] = interpolate(relief.coastColor[2], relief.deepOceanColor[2], fraction) * 255;
  }

  function reliefLighting({ values, width, height, zoom }, map, padding, options) {
    const elevations = new Float32Array(values.length);
    for (let index = 0; index < values.length; index++) {
      const elevation = elevationMeters(values[index]);
      elevations[index] = Number.isFinite(elevation) ? elevation : 0;
    }
    const hillshade = computeHillshade(
      elevations,
      width,
      height,
      metersPerPixel(zoom),
      map,
      options,
    );
    return crop(hillshade, width, padding, padding, width - 2 * padding, height - 2 * padding);
  }

  function colorizeRelief(elevations, hillshade, map) {
    const pixels = new Uint8ClampedArray(elevations.length * 4);
    for (let index = 0; index < elevations.length; index++) {
      const pixel = index * 4;
      const elevation = elevationMeters(elevations[index]);
      pixels[pixel + 3] = 255;
      if (!Number.isFinite(elevation)) continue;
      const intensity = hillshade
        ? relief.ambientLight + relief.directionalLight * hillshade[index]
        : 1;
      if (map === "realistic") {
        writeRealisticColor(elevation, pixels, pixel);
        if (elevation >= 0) {
          pixels[pixel] *= intensity;
          pixels[pixel + 1] *= intensity;
          pixels[pixel + 2] *= intensity;
        }
      } else if (elevation < 0) {
        oceanColor(elevation, pixels, pixel);
      } else {
        const fraction = clamp(elevation / relief.landMaxElevation, 0, 1) ** relief.landGamma;
        const position = relief.terrainStart + (1 - relief.terrainStart) * fraction;
        // Matplotlib's terrain colormap uses a 256-entry lookup table.
        terrainColor(Math.min(255, Math.floor(256 * position)) / 255, pixels, pixel, intensity);
      }
    }
    return pixels;
  }

  function writeRealisticColor(elevation, pixels, index) {
    const stops = elevation < 0 ? realisticOceanStops : realisticLandStops;
    let right = stops.findIndex(([height]) => elevation <= height);
    if (right < 0) right = stops.length - 1;
    if (right === 0) {
      pixels[index] = stops[0][1];
      pixels[index + 1] = stops[0][2];
      pixels[index + 2] = stops[0][3];
      return;
    }
    const low = stops[right - 1],
      high = stops[right],
      fraction = clamp((elevation - low[0]) / (high[0] - low[0]), 0, 1);
    pixels[index] = interpolate(low[1], high[1], fraction) | 0;
    pixels[index + 1] = interpolate(low[2], high[2], fraction) | 0;
    pixels[index + 2] = interpolate(low[3], high[3], fraction) | 0;
  }

  function contourBaseColor(elevation) {
    if (elevation < 0) return [202, 226, 232];
    const shade = clamp(elevation / 9000, 0, 1);
    return [(239 - shade * 20) | 0, (232 - shade * 18) | 0, (211 - shade * 14) | 0];
  }

  function renderContours(values, width, height, padding, zoom) {
    const interval = contourInterval(zoom),
      majorInterval = interval * 5;
    const outputWidth = width - padding * 2,
      outputHeight = height - padding * 2;
    const pixels = new Uint8ClampedArray(outputWidth * outputHeight * 4);
    const contourLevel = (elevation, step) => Math.floor(elevation / step);
    for (let y = padding; y < height - padding; y++)
      for (let x = padding; x < width - padding; x++) {
        const index = y * width + x,
          elevation = elevationMeters(values[index]);
        const right = elevationMeters(values[index + 1]),
          below = elevationMeters(values[index + width]);
        const crosses = (step) =>
          contourLevel(elevation, step) !== contourLevel(right, step) ||
          contourLevel(elevation, step) !== contourLevel(below, step);
        const rgb = crosses(majorInterval)
          ? [113, 78, 45]
          : crosses(interval)
            ? elevation < 0
              ? [47, 100, 128]
              : [165, 126, 84]
            : contourBaseColor(elevation);
        const pixel = ((y - padding) * outputWidth + x - padding) * 4;
        pixels[pixel] = rgb[0];
        pixels[pixel + 1] = rgb[1];
        pixels[pixel + 2] = rgb[2];
        pixels[pixel + 3] = 255;
      }
    return pixels;
  }

  function renderRegion(region, map, padding, options) {
    const { values, width, height, zoom } = region;
    if (map === "contour") return renderContours(values, width, height, padding, zoom);
    if (map !== "elevation" && map !== "realistic")
      throw new RangeError("Unknown colormap: " + map);
    const hillshade = reliefLighting(region, map, padding, options);
    const elevations = crop(
      values,
      width,
      padding,
      padding,
      width - 2 * padding,
      height - 2 * padding,
    );
    return colorizeRelief(elevations, hillshade, map);
  }
  function renderingPadding(map, blur = false) {
    // Gaussian radius plus one sample for the centered gradient across a tile edge.
    return map === "contour" || !blur ? 1 : (broadKernel.length + 1) / 2;
  }

  Object.assign(TerrainHiGAN, {
    RELIEF_VERTICAL_EXAGGERATION,
    renderRegion,
    renderingPadding,
    writeRealisticColor,
    colorizeRelief,
    computeHillshade,
    contourInterval,
    contourBaseColor,
    renderContours,
    terrainColor,
    oceanColor,
  });
})();
