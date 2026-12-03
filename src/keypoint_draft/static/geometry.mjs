// SVG user space uses pixel centers as integer coordinates. The source image
// spans from -0.5 to width - 0.5 (and the equivalent interval vertically).
export function pixelPoint(svgX, svgY, width, height) {
  const clamp = (number, max) => Math.min(max - 1, Math.max(0, number));
  return {x: clamp(svgX, width), y: clamp(svgY, height)};
}

export function fittedScale(width, height, viewportWidth, viewportHeight, zoom) {
  return Math.min(Math.max(1, viewportWidth - 26) / width,
                  Math.max(1, viewportHeight - 26) / height) * zoom;
}

export function parseLandmarks(input) {
  const seen = new Set();
  return input.split(/\r?\n/).map(line => line.trim()).filter(Boolean).map(line => {
    const split = line.indexOf(':');
    const name = (split === -1 ? line : line.slice(0, split)).trim();
    if (!name || seen.has(name)) throw new Error('Landmark names must be unique and nonempty.');
    seen.add(name);
    return {name, definition: split === -1 ? '' : line.slice(split + 1).trim()};
  });
}
