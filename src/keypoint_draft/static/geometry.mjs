// SVG user space uses pixel centers as integer coordinates. The source image
// spans from -0.5 to width - 0.5 (and the equivalent interval vertically).
export function pixelPoint(svgX, svgY, width, height) {
  const clamp = (number, max) => Math.min(max - 1, Math.max(0, number));
  return {x: clamp(svgX, width), y: clamp(svgY, height)};
}

export function fittedScale(width, height, viewportWidth, viewportHeight, zoom) {
  const inset = viewportWidth <= 480 ? 8 : 26;
  return Math.min(Math.max(1, viewportWidth - inset) / width,
                  Math.max(1, viewportHeight - inset) / height) * zoom;
}

// Keep the anchor at the same screen position as the image scale changes.
export function zoomCenter(center, anchor, oldZoom, newZoom, width, height) {
  const ratio = oldZoom / newZoom;
  return pixelPoint(anchor.x + (center.x - anchor.x) * ratio,
                    anchor.y + (center.y - anchor.y) * ratio, width, height);
}

export function parseLandmarks(input) {
  const seen = new Set();
  return input.split(/\r?\n/).map(line => line.trim()).filter(Boolean).map(line => {
    let name, definition;
    if (line.startsWith('"')) {
      const quoted = line.match(/^("(?:[^"\\]|\\.)*")\s*(?::([\s\S]*))?$/u);
      if (!quoted) throw new Error('Close the quoted keypoint name before adding its definition.');
      try {
        name = JSON.parse(quoted[1]);
      } catch {
        throw new Error('Use a valid quoted string for this keypoint name.');
      }
      definition = (quoted[2] || '').trim();
    } else {
      const split = line.indexOf(':');
      name = (split === -1 ? line : line.slice(0, split)).trim();
      definition = split === -1 ? '' : line.slice(split + 1).trim();
    }
    if (!name.trim() || seen.has(name)) throw new Error('Landmark names must be unique and nonempty.');
    seen.add(name);
    if (definition.startsWith('"')) {
      try {
        definition = JSON.parse(definition);
      } catch { /* A definition can also be free text beginning with a quotation. */ }
    }
    return {name, definition};
  });
}

export function formatLandmarks(keypoints) {
  return keypoints.map(({name, definition}) => {
    const label = /[:"\\\r\n]/.test(name) || name !== name.trim() ? JSON.stringify(name) : name;
    if (!definition) return label;
    const text = /[\r\n]/.test(definition) || definition.startsWith('"') || definition !== definition.trim()
      ? JSON.stringify(definition) : definition;
    return label + ': ' + text;
  }).join('\n');
}
