# nuvec

Check small dense projections in a browser or Node.js with a dependency-free JavaScript reference implementation.

```sh
npm install nuvec@alpha
```

```js
import { project } from "nuvec";

const result = project({
  x: new Float32Array([1, 2, 3, 4]),
  weights: new Float32Array([2, 1]),
  bias: new Float32Array([1]),
  shape: [2, 2, 1]
});
// Float32Array [5, 11]
```

For shape `[m, k, n]`, supply row-major X (m × k), weights (k × n) and bias (n). The result is a new m × n array. Dimensions must be positive. Inputs and output together may occupy up to 64 MiB.

This alpha runs synchronously on the calling thread. It accumulates in JavaScript double precision and rounds to float32 on output. Results may differ slightly from native kernels. Use small fixtures. This package includes no Rust, Wasm or GPU runtime.
