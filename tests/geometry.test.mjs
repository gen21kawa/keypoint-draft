import test from 'node:test';
import assert from 'node:assert/strict';
import {fittedScale, parseLandmarks, pixelPoint} from '../src/keypoint_draft/static/geometry.mjs';

test('non-square fit and zoom preserve both axes', () => {
  for (const zoom of [1, 2, 4, 8]) {
    const scale = fittedScale(160, 90, 510, 206, zoom);
    assert.equal(scale, 2 * zoom);
    for (const [x, y] of [[0, 0], [79.75, 8.25], [159, 89]]) {
      const screen = {x: (x + 0.5) * scale, y: (y + 0.5) * scale};
      assert.deepEqual(pixelPoint(screen.x / scale - 0.5, screen.y / scale - 0.5, 160, 90), {x, y});
    }
  }
});

test('edge drags clamp to image pixel centers', () => {
  assert.deepEqual(pixelPoint(-20, 250, 160, 90), {x: 0, y: 89});
});

test('definitions preserve user order and colons', () => {
  assert.deepEqual(parseLandmarks('z: dark: tip\n\nx\n'), [
    {name: 'z', definition: 'dark: tip'}, {name: 'x', definition: ''}]);
  assert.throws(() => parseLandmarks('a\na: other'));
});
