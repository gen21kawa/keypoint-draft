import test from 'node:test';
import assert from 'node:assert/strict';
import {fittedScale, formatLandmarks, parseLandmarks, pixelPoint, zoomCenter} from '../src/keypoint_draft/static/geometry.mjs';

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

test('zoom holds the image pixel under the pointer on both axes, even after panning', () => {
  const width = 1280, height = 720, center = {x: 975, y: 250};
  for (const anchor of [{x: 1279, y: 0}, {x: 992.25, y: 376.5}]) {
    for (const next of [2.5, 4, 8]) {
      const after = zoomCenter(center, anchor, 2, next, width, height);
      for (const axis of ['x', 'y']) {
        assert.ok(Math.abs((anchor[axis] - after[axis]) * next - (anchor[axis] - center[axis]) * 2) < 1e-9);
      }
      assert.deepEqual(zoomCenter(after, anchor, next, 2, width, height), center);
    }
  }
  assert.deepEqual(zoomCenter({x: 15, y: 703}, {x: 55, y: 655}, 4, 2, width, height), {x: 0, y: 719});
});

test('definitions preserve user order and colons', () => {
  assert.deepEqual(parseLandmarks('z: dark: tip\n\nx\n'), [
    {name: 'z', definition: 'dark: tip'}, {name: 'x', definition: ''}]);
  assert.throws(() => parseLandmarks('a\na: other'));
});

test('imported names and definitions can be edited and saved without changing their spelling', () => {
  const landmarks = [
    {name: 'front:left', definition: 'animal: left'},
    {name: 'tip\nof "beak"', definition: 'first line\nsecond line'},
    {name: 'tail\\end', definition: '"tip"'},
    {name: ' plain ', definition: ''},
    {name: 'nose', definition: 'Snout tip'},
  ];
  const input = formatLandmarks(landmarks);
  assert.equal(input.split('\n').length, landmarks.length);
  assert.equal(input.split('\n')[0], '"front:left": animal: left');
  assert.ok(input.endsWith('nose: Snout tip'));
  assert.deepEqual(parseLandmarks(input), landmarks);
});

test('quoted entries reject invalid escapes, incomplete names, and duplicates', () => {
  assert.throws(() => parseLandmarks('"unterminated'));
  assert.throws(() => parseLandmarks('"invalid\\escape"'));
  assert.throws(() => parseLandmarks('"nose"\nnose: tip'));
});
