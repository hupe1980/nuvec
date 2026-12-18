import assert from "node:assert/strict";
import { project } from "nuvec";

const input = {
  x: new Float32Array([0, 1, 2, 3, 4]).subarray(1),
  weights: new Float32Array([2, 1]),
  bias: new Float32Array([1]),
  shape: [2, 2, 1],
};

assert.deepEqual(project(input), new Float32Array([5, 11]));
assert.deepEqual(
  project({
    ...input,
    weights: new Float32Array([2, -1, 1, 2]),
    bias: new Float32Array([1, 2]),
    shape: [2, 2, 2],
  }),
  new Float32Array([5, 5, 11, 7]),
);
for (const shape of [[0, 2, 1], [1, 1, 1], [1, 1, 2 ** 30], [2, 2.1, 1]]) {
  assert.throws(() => project({ ...input, shape }), RangeError);
}
assert.throws(() => project({ ...input, x: [] }), TypeError);
