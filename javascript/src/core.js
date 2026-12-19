import { execute } from "./wasm/execute.js";
// Intrinsic accessors work across realms and ignore shadowed properties.
const typedArray = Object.getPrototypeOf(Float32Array.prototype);
const kind = Object.getOwnPropertyDescriptor(
  typedArray,
  Symbol.toStringTag,
).get;
const lengthOf = Object.getOwnPropertyDescriptor(typedArray, "length").get;

let planner;
function wasmBytes(encoded) {
  if (Uint8Array.fromHex) return Uint8Array.fromHex(encoded);
  const bytes = new Uint8Array(encoded.length / 2);
  const digit = (c) => (c <= 57 ? c - 48 : c - 87);
  for (let i = 0; i < bytes.length; i++)
    bytes[i] =
      (digit(encoded.charCodeAt(2 * i)) << 4) |
      digit(encoded.charCodeAt(2 * i + 1));
  return bytes;
}

function planning() {
  return (planner ??= new WebAssembly.Instance(
    new WebAssembly.Module(wasmBytes("NUVEC_PLANNER_BYTES")),
  ).exports);
}

function lowerWasm(steps) {
  const wasm = planning();
  const base = wasm.reserve_steps(steps.length);
  if (!base) throw new RangeError("Cannot allocate GPU plan");
  const values = new Uint32Array(wasm.memory.buffer, base, steps.length * 4);
  for (let i = 0; i < steps.length; i++) values.set(steps[i], 4 * i);
  const ptr = wasm.lower_dense();
  if (!ptr) return null;
  return new Uint32Array(wasm.memory.buffer, ptr);
}

export function createAPI(openGPU, host, lower = lowerWasm) {
  let compiled, runtime, loading;
  async function ready() {
    if (compiled) return;
    try {
      loading ??= (
        host ? host.read() : import("./wasm/index.js").then((m) => m.readCPU())
      ).then((bytes) => WebAssembly.compile(bytes));
      const module = await loading;
      compiled ??= module;
    } finally {
      loading = undefined;
    }
  }
  function cpu() {
    if (!compiled) {
      if (!host)
        throw new Error(
          "Call await nv.ready() before synchronous CPU work with nuvec/lazy.",
        );
      compiled = new WebAssembly.Module(host.readSync());
    }
    return (runtime ??= new WebAssembly.Instance(compiled).exports);
  }

  // A node owns its storage. Only copies or freshly computed values escape.
  const nodes = new WeakMap();
  const size = (shape) => shape.reduce((a, b) => a * b, 1);
  function node(shape, op, args = [], data) {
    if (
      !shape.every((d) => Number.isSafeInteger(d) && d > 0) ||
      size(shape) > 2 ** 24
    )
      throw new RangeError(
        "Expected positive dimensions and at most 64 MiB per array",
      );
    const result = new Tensor();
    nodes.set(result, { op, args, data });
    result.shape = Object.freeze(shape);
    result.dtype = "float32";
    return Object.freeze(result);
  }

  const maxRank = 8;
  function dimensions(shape) {
    const rank = Array.isArray(shape) ? shape.length : -1;
    if (!Number.isInteger(rank) || rank < 0 || rank > maxRank)
      throw new RangeError("Expected at most eight dimensions");
    const dims = [];
    for (let i = 0; i < rank; i++) dims.push(shape[i]);
    return dims;
  }

  function array(values, shape) {
    const typed = kind.call(values) === "Float32Array";
    if (!typed && typeof values !== "number" && !Array.isArray(values))
      throw new TypeError("Expected numbers or Float32Array");
    const dims = [];
    if (shape !== undefined) {
      dims.push(...dimensions(shape));
      const length = typed ? lengthOf.call(values) : values.length;
      if (size(dims) !== length || (!typed && Array.isArray(values[0])))
        throw new RangeError("Supply flat data matching the requested shape");
    } else if (typed) dims.push(lengthOf.call(values));
    else {
      let first = values;
      while (Array.isArray(first)) {
        if (dims.length === maxRank)
          throw new RangeError("Expected at most eight dimensions");
        dims.push(first.length);
        first = first[0];
      }
    }
    const result = node(dims, "input");
    const data = typed
      ? new Float32Array(values)
      : new Float32Array(size(dims));
    if (typed && data.length !== size(dims))
      throw new RangeError("Input length changed during construction");
    const inputShape = shape === undefined ? dims : [data.length];
    let offset = 0;
    function copy(row, axis) {
      const n = inputShape[axis];
      if (!Array.isArray(row) || row.length !== n)
        throw new RangeError("Expected equally sized rows along every axis");
      if (axis + 1 < inputShape.length) {
        for (let i = 0; i < n; i++) copy(row[i], axis + 1);
      } else {
        for (let i = 0; i < n; i++) {
          const value = row[i];
          if (typeof value !== "number")
            throw new TypeError("Expected numeric elements");
          data[offset++] = value;
        }
      }
    }
    if (!typed) {
      if (inputShape.length) copy(values, 0);
      else data[0] = values;
    }
    nodes.get(result).data = data;
    return result;
  }

  function inspectHeader(prefix, length) {
    const wasm = planning();
    const ptr = wasm.reserve_header(prefix.length);
    if (!ptr) throw new RangeError("Cannot allocate Safetensors header");
    new Uint8Array(wasm.memory.buffer, ptr, prefix.length).set(prefix);
    const cursor = wasm.inspect_header(length);
    if (!cursor)
      throw new RangeError("Invalid Safetensors header or tensor ranges");
    if (cursor === 1) throw new RangeError("Expected at most 4096 tensors");
    if (cursor === 2)
      throw new RangeError(
        "Expected nonempty F32 tensors with at most eight dimensions",
      );
    return [new DataView(wasm.memory.buffer), cursor];
  }

  function saveSafetensors(tensors) {
    // Use the Map intrinsic so subclasses cannot alter the entries during validation.
    const entries = Map.prototype.entries.call(tensors);
    const header = Object.create(null);
    const values = [];
    let payload = 0,
      nameLength = 0;
    for (const [name, t] of entries) {
      if (values.length >= 4096)
        throw new RangeError("Expected at most 4096 tensors");
      if (typeof name !== "string" || !nodes.has(t))
        throw new TypeError("Expected a Map of string names to nuvec tensors");
      if (name === "__metadata__" || name.startsWith("__nuvec_pad_"))
        throw new RangeError("Reserved Safetensors name");
      nameLength += name.length;
      if (nameLength > 2 ** 20)
        throw new RangeError("Safetensors header exceeds 1 MiB");
      const end = payload + size(t.shape) * 4;
      if (end > 2 ** 26)
        throw new RangeError("Safetensors file exceeds 64 MiB");
      header[name] = {
        dtype: "F32",
        shape: t.shape,
        data_offsets: [payload, end],
      };
      values.push(t);
      payload = end;
    }
    const json = new TextEncoder().encode(JSON.stringify(header));
    const padded = Math.ceil(json.length / 8) * 8;
    if (padded > 2 ** 20)
      throw new RangeError("Safetensors header exceeds 1 MiB");
    const length = 8 + padded + payload;
    if (length > 2 ** 26)
      throw new RangeError("Safetensors file exceeds 64 MiB");
    const bytes = new Uint8Array(length);
    const prefix = bytes.subarray(0, 8 + padded);
    new DataView(prefix.buffer).setBigUint64(0, BigInt(padded), true);
    prefix.set(json, 8);
    prefix.fill(32, 8 + json.length);
    // Validate the entire layout in Rust before evaluating any lazy values.
    inspectHeader(prefix, length);
    let offset = prefix.length;
    for (const t of values) {
      const data = nodes.get(t).data ?? evaluate(t)[0];
      bytes.set(
        new Uint8Array(data.buffer, data.byteOffset, data.byteLength),
        offset,
      );
      offset += data.byteLength;
    }
    return bytes;
  }

  function loadSafetensors(bytes) {
    if (kind.call(bytes) !== "Uint8Array")
      throw new TypeError("Expected Safetensors bytes as Uint8Array");
    const length = lengthOf.call(bytes);
    if (length < 9 || length > 2 ** 26)
      throw new RangeError("Expected a Safetensors file of at most 64 MiB");
    const buffer = Object.getOwnPropertyDescriptor(
      typedArray,
      "buffer",
    ).get.call(bytes);
    // Reject shared storage and ignore overridden view accessors.
    Object.getOwnPropertyDescriptor(
      ArrayBuffer.prototype,
      "byteLength",
    ).get.call(buffer);
    const start = Object.getOwnPropertyDescriptor(
      typedArray,
      "byteOffset",
    ).get.call(bytes);
    const source = new DataView(buffer, start, length);
    const headerLength = Number(source.getBigUint64(0, true));
    if (!headerLength || headerLength > 2 ** 20 || headerLength + 8 > length)
      throw new RangeError("Invalid Safetensors header (maximum 1 MiB)");
    let [index, cursor] = inspectHeader(
      new Uint8Array(buffer, start, headerLength + 8),
      length,
    );
    const read = () => {
      const n = index.getUint32(cursor, true);
      cursor += 4;
      return n;
    };
    const decoder = new TextDecoder("utf-8", { fatal: true, ignoreBOM: true });
    const result = new Map();
    const count = read();
    for (let i = 0; i < count; i++) {
      const offset = read();
      const shape = Array.from({ length: read() }, read);
      const n = read();
      const name = decoder.decode(new Uint8Array(index.buffer, cursor, n));
      cursor += n;
      const data = new Float32Array(size(shape));
      new Uint8Array(data.buffer).set(
        new Uint8Array(buffer, start + offset, data.byteLength),
      );
      result.set(name, node(shape, "input", [], data));
    }
    return result;
  }

  function binary(op, left, right) {
    if (!nodes.has(right)) right = array(right);
    const a = left.shape,
      b = right.shape;
    const [big, small] = a.length >= b.length ? [a, b] : [b, a];
    if (
      (small.length > 1 && small.length !== big.length) ||
      !small.every((d, i) => d === big[big.length - small.length + i])
    )
      throw new RangeError(
        "Expected equal shapes, a scalar or a matching row vector",
      );
    return node(big, op, [left, right]);
  }

  class Tensor {
    reshape(shape) {
      const dims = dimensions(shape);
      const infer = dims.indexOf(-1);
      if (infer >= 0) dims[infer] = 1;
      if (dims.some((d) => !Number.isSafeInteger(d) || d <= 0))
        throw new RangeError("Expected positive dimensions and at most one -1");
      const count = size(this.shape);
      if (infer >= 0) dims[infer] = count / size(dims);
      if (
        size(dims) !== count ||
        (infer >= 0 && !Number.isInteger(dims[infer]))
      )
        throw new RangeError("Reshape must preserve the element count");
      return node(dims, "reshape", [this]);
    }
    transpose(axes) {
      const rank = this.shape.length;
      const order =
        axes === undefined
          ? this.shape.map((_, i) => rank - i - 1)
          : dimensions(axes);
      if (order.length !== rank)
        throw new RangeError("Expected one axis per dimension");
      let seen = 0,
        packed = 0;
      const shape = order.map((raw, i) => {
        if (!Number.isInteger(raw) || raw < -rank || raw >= rank)
          throw new RangeError("Axis out of range");
        const axis = raw < 0 ? raw + rank : raw;
        if (seen & (1 << axis)) throw new RangeError("Duplicate axis");
        seen |= 1 << axis;
        packed |= (axis + 1) << (4 * i);
        return this.shape[axis];
      });
      const result = node(shape, "transpose", [this]);
      nodes.get(result).axes = packed;
      return result;
    }
    add(other) {
      return binary("add", this, other);
    }
    subtract(other) {
      return binary("subtract", this, other);
    }
    divide(other) {
      return binary("divide", this, other);
    }
    multiply(other) {
      return binary("multiply", this, other);
    }
    relu() {
      return node(this.shape, "relu", [this]);
    }
    gelu() {
      return node(this.shape, "gelu", [this]);
    }
    softmax() {
      if (!this.shape.length)
        throw new RangeError("softmax requires at least one axis");
      return node(this.shape, "softmax", [this]);
    }
    mean() {
      return node([], "mean", [this]);
    }
    sum() {
      return node([], "sum", [this]);
    }
    matmul(other) {
      if (!nodes.has(other)) other = array(other);
      if (
        !this.shape.length ||
        other.shape.length !== 2 ||
        this.shape.at(-1) !== other.shape[0]
      )
        throw new RangeError(
          "matmul expects [..., inputs] and [inputs, outputs]",
        );
      return node([...this.shape.slice(0, -1), other.shape[1]], "matmul", [
        this,
        other,
      ]);
    }
    async eval({ device = "cpu", signal } = {}) {
      signal?.throwIfAborted();
      if (typeof device === "string") {
        validate(device);
        const request =
          device === "cpu" ? planGraph(this, 2 ** 30) : dense(this);
        const session = await open(device, signal);
        try {
          signal?.throwIfAborted();
          return await session.run(request, signal, true);
        } finally {
          session.dispose?.();
        }
      }
      const scope = scopes.get(device);
      if (!scope)
        throw new TypeError("Expected cpu, gpu or a live device scope");
      if (scope.signal)
        signal = signal
          ? AbortSignal.any([signal, scope.signal])
          : scope.signal;
      signal?.throwIfAborted();
      return scope.session.run(
        device.name === "cpu" ? planGraph(this, 2 ** 30) : dense(this),
        signal,
      );
    }
    materialize() {
      if (nodes.get(this).data) return this;
      return node(this.shape, "input", [], evaluate(this)[0]);
    }
    evalSync() {
      return nodes.get(this).data?.slice() ?? evaluate(this)[0];
    }
    item() {
      if (size(this.shape) !== 1)
        throw new RangeError("item requires one element");
      return this.evalSync()[0];
    }
    toList() {
      const shape = this.shape;
      if (!shape.length) return this.item();
      let lists = 1,
        rows = 1;
      for (let i = 0; i < shape.length - 1; i++) {
        rows *= shape[i];
        lists += rows;
      }
      if (lists > 2 ** 20)
        throw new RangeError(
          "Too many nested lists. Read the flat buffer with eval().",
        );
      const data = nodes.get(this).data ?? evaluate(this)[0];
      let offset = 0;
      function list(axis) {
        const n = shape[axis];
        if (axis + 1 === shape.length) {
          offset += n;
          return Array.from(data.subarray(offset - n, offset));
        }
        return Array.from({ length: n }, () => list(axis + 1));
      }
      return list(0);
    }
  }

  const scopes = new WeakMap();

  function validate(name) {
    if (name !== "cpu" && name !== "gpu")
      throw new RangeError("Choose cpu or gpu");
  }

  async function open(name, signal) {
    if (name === "gpu") return openGPU(signal);
    const pending = Promise.all([import("./wasm/index.js"), ready()]);
    // A cancelled caller must not cancel initialization for other consumers.
    let abort;
    const cancelled =
      signal &&
      new Promise((_, reject) => {
        abort = () => reject(signal.reason);
        signal.addEventListener("abort", abort, { once: true });
      });
    let worker;
    try {
      [worker] = await (cancelled
        ? Promise.race([pending, cancelled])
        : pending);
    } finally {
      if (abort) signal.removeEventListener("abort", abort);
    }
    signal?.throwIfAborted();
    return worker.createSession({
      backend: "wasm",
      module: compiled,
      threads: host?.threads,
      signal,
    });
  }

  async function withDevice(name, fn, { signal } = {}) {
    validate(name);
    if (typeof fn !== "function")
      throw new TypeError("Expected a device callback");
    signal?.throwIfAborted();
    const session = await open(name, signal);
    const device = Object.freeze({ name, backend: session.backend });
    scopes.set(device, { session, signal });
    try {
      signal?.throwIfAborted();
      return await fn(device);
    } finally {
      scopes.delete(device);
      session.dispose?.();
    }
  }

  function dense(output) {
    const { steps, inputs } = planGraph(output, 2 ** 30, undefined, true);
    if (steps.some(([op]) => op === 16 || op === 17))
      throw new TypeError("General axis permutations require CPU");
    const plan = lower(steps);
    if (!plan)
      throw new TypeError(
        "GPU evaluation requires a matmul, Linear, normalization or attention chain. For projected attention, use one input and matching head layouts. Use CPU for other expressions.",
      );
    const data = new Map(inputs);
    const [count, start] = plan;
    const layers = [];
    for (let i = 1; i <= count; i++) {
      const offset = 13 * i;
      const [weights, bias, flags, rows, k, n, bits] = plan.slice(
        offset,
        offset + 7,
      );
      if (flags === 512) {
        const pair = (j) => [
          data.get(plan[offset + j]),
          data.get(plan[offset + j + 1] - 1),
        ];
        layers.push({
          shape: [rows, k, n],
          flags: 0,
          qkv: [...pair(0), ...pair(6), ...pair(8), plan[offset + 10]],
        });
        continue;
      }
      const attention = plan[offset + 7]
        ? Array.from(plan.slice(offset + 7, offset + 13))
        : undefined;
      layers.push({
        shape: [rows, k, n],
        weights: data.get(bits || attention ? weights - 1 : weights),
        attention,
        eps: bits
          ? new Float32Array(Uint32Array.of(bits).buffer)[0]
          : undefined,
        bias: bias ? data.get(bias - 1) : undefined,
        flags,
      });
    }
    return { x: data.get(start), layers };
  }

  // Encode references in dependency order. A shared node is sent once.
  const codes = {
    input: 0,
    add: 1,
    multiply: 2,
    sum: 3,
    matmul: 4,
    relu: 5,
    gelu: 6,
    softmax: 7,
    linear: 8,
    mse: 9,
    subtract: 10,
    divide: 11,
    mean: 12,
    argument: 13,
    rmsNorm: 14,
    layerNorm: 15,
  };
  function planGraph(output, limit, parameters, gpu = false) {
    const ids = new Map(),
      stack = [output],
      steps = [],
      inputs = [];
    let slot = 0,
      total = 0,
      work = 0,
      values = 0;
    // Build the primals first. Distinct slots keep aliases and captures independent.
    if (parameters) {
      for (let i = parameters.length - 1; i >= 0; i--)
        stack.push(parameters[i]);
      for (let i = parameters.length - 1; i >= 0; i--)
        stack.push(nodes.get(parameters[i]).args[0]);
    }
    while (stack.length) {
      const t = stack.at(-1);
      if (ids.has(t)) {
        stack.pop();
        continue;
      }
      const { op, args, data, norm, attention, axes } = nodes.get(t);
      const pending = args.find((x) => !ids.has(x));
      if (pending) {
        stack.push(pending);
        continue;
      }
      stack.pop();
      if (op === "argument" && parameters?.[slot++] !== t)
        throw new TypeError(
          "Evaluate gradient arguments outside the transform",
        );
      const [a, b, c] = args;
      values += size(t.shape);
      if (attention) {
        const scores = (size(a.shape) / a.shape[3]) * b.shape[2];
        values += scores;
        work += scores * (a.shape[3] + c.shape[3]);
      }
      if (values > 2 ** 24 || steps.length >= 65536)
        throw new RangeError("Graph exceeds 64 MiB or 65,536 nodes");
      if (op === "matmul" || op === "linear") {
        work += size(a.shape) * t.shape.at(-1);
      }
      if (work > limit)
        throw new RangeError(
          "Use smaller batches. Matrix work exceeds the device limit.",
        );
      if (gpu && attention) {
        if (steps.length > 65533)
          throw new RangeError("GPU graph exceeds 65,536 instructions");
        steps.push([
          20,
          ids.get(b),
          ids.get(c),
          new Uint32Array(Float32Array.of(attention.scale).buffer)[0],
        ]);
        steps.push([21, a.shape[0], a.shape[1], b.shape[1]]);
      }
      ids.set(t, steps.length);
      if (data) {
        inputs.push([total, data]);
        // Pack contiguous rows. Attention restores batch and head axes in Rust.
        const width = t.shape.length > 1 ? t.shape.at(-1) : 0;
        const rows = width ? data.length / width : (t.shape[0] ?? 0);
        steps.push([0, total, rows, width]);
        total += data.length;
      } else if (gpu && attention) {
        steps.push([22, ids.get(a), +attention.causal, 0]);
      } else if (gpu && op === "transpose" && axes === 0x4231) {
        // [0,2,1,3] exchanges heads and tokens adjacent to attention.
        steps.push([23, ids.get(a), a.shape[1], a.shape[2]]);
      } else if (gpu && op === "reshape") {
        const width = t.shape.at(-1) ?? 1;
        steps.push([18, ids.get(a), size(t.shape) / width, width]);
      } else if (gpu && op === "transpose" && axes === 0x12) {
        // [1, 0] on a stored matrix. Rust checks its role in the product.
        steps.push([19, ids.get(a), 0, 0]);
      } else if (op === "reshape" || op === "transpose") {
        // Wasm fills omitted trailing integer arguments with zero.
        steps.push([
          17,
          ids.get(a),
          axes ?? 0,
          ...(op === "reshape" ? t.shape : a.shape),
        ]);
      } else if (attention) {
        steps.push([
          16,
          ids.get(a),
          ids.get(b),
          ids.get(c),
          a.shape[0],
          a.shape[1],
          b.shape[1],
          attention.scale,
          +attention.causal,
        ]);
      } else if (norm) {
        if (gpu && norm.eps < 2 ** -126)
          throw new RangeError(
            "GPU normalization requires a normal float32 epsilon",
          );
        // Optional one-based references fit the 65,536-node graph limit.
        const weight = norm.weight ? ids.get(norm.weight) + 1 : 0;
        const bias = norm.bias ? ids.get(norm.bias) + 1 : 0;
        const bits = new Uint32Array(Float32Array.of(norm.eps).buffer)[0];
        steps.push([codes[op], ids.get(a), weight + bias * 65536, bits]);
      } else
        steps.push([
          codes[op],
          ids.get(a),
          ids.get(b) ?? 0,
          c ? ids.get(c) + 1 : 0,
        ]);
    }
    return {
      steps,
      inputs,
      total,
      length: size(output.shape),
      output: ids.get(output),
      gradient: parameters && ids.get(parameters[0]),
      sizes: parameters?.map((t) => size(t.shape)),
    };
  }

  function evaluate(output, parameters) {
    return execute(cpu(), planGraph(output, 2 ** 24, parameters));
  }

  function valueAndGrad(fn, argnums = 0) {
    const multiple = Array.isArray(argnums);
    if (multiple && (!argnums.length || argnums.length > 65536))
      throw new RangeError("Expected 1 to 65,536 argument indices");
    const indices = multiple
      ? Array.from({ length: argnums.length }, (_, i) => argnums[i])
      : [argnums];
    if (
      indices.some((i) => !Number.isSafeInteger(i) || i < 0) ||
      new Set(indices).size !== indices.length
    )
      throw new RangeError("Expected distinct nonnegative argument indices");

    return (...args) => {
      if (indices.some((i) => i >= args.length))
        throw new RangeError("Gradient argument index out of range");
      if (args.some((x) => !nodes.has(x)))
        throw new TypeError("Expected a nuvec array for each argument");
      const parameters = indices.map((i) => {
        const input = args[i];
        return (args[i] = node(input.shape, "argument", [input]));
      });
      const output = fn(...args);
      if (!nodes.has(output) || output.shape.length)
        throw new TypeError("Return a scalar loss using sum() or mean()");
      const [value, ...buffers] = evaluate(output, parameters);
      const gradients = parameters.map((t, i) =>
        node(t.shape, "input", [], buffers[i]),
      );
      return [
        node([], "input", [], value),
        multiple ? gradients : gradients[0],
      ];
    };
  }
  function grad(fn, argnums) {
    const both = valueAndGrad(fn, argnums);
    return (...args) => both(...args)[1];
  }

  class Linear {
    constructor(weight, bias) {
      this.weight = nodes.has(weight) ? weight : array(weight);
      if (this.weight.shape.length !== 2)
        throw new RangeError(
          "Linear weights must have shape [outputs, inputs]",
        );
      if (bias !== undefined) {
        this.bias = nodes.has(bias) ? bias : array(bias);
        if (
          this.bias.shape.length !== 1 ||
          this.bias.shape[0] !== this.weight.shape[0]
        )
          throw new RangeError("Expected one bias per output");
      }
      Object.freeze(this);
    }
    forward(x) {
      const [outputs, inputs] = this.weight.shape;
      if (!nodes.has(x) || x.shape.at(-1) !== inputs)
        throw new RangeError("Linear expects [..., inputs]");
      return node(
        [...x.shape.slice(0, -1), outputs],
        "linear",
        this.bias ? [x, this.weight, this.bias] : [x, this.weight],
      );
    }
  }
  class Sequential {
    constructor(...layers) {
      if (
        !layers.length ||
        layers.some((l) => typeof l?.forward !== "function")
      )
        throw new TypeError("Expected layers with forward(input)");
      this.layers = Object.freeze(layers);
    }
    forward(input) {
      return this.layers.reduce((x, layer) => layer.forward(x), input);
    }
  }
  function scaledDotProductAttention(q, k, v, options = {}) {
    if (![q, k, v].every((t) => nodes.has(t) && t.shape.length === 4))
      throw new TypeError(
        "Expected attention tensors [batch, heads, length, width]",
      );
    if (
      !options ||
      typeof options !== "object" ||
      Array.isArray(options) ||
      Object.keys(options).some((key) => key !== "scale" && key !== "causal")
    )
      throw new TypeError("Attention accepts only scale and causal");
    const [batch, heads, length, width] = q.shape;
    const { scale = 1 / Math.sqrt(width), causal = false } = options;
    if (
      typeof scale !== "number" ||
      !Number.isFinite(Math.fround(scale)) ||
      typeof causal !== "boolean"
    )
      throw new TypeError("Expected finite float32 scale and boolean causal");
    if (
      batch !== k.shape[0] ||
      batch !== v.shape[0] ||
      heads % k.shape[1] ||
      k.shape[1] !== v.shape[1] ||
      k.shape[2] !== v.shape[2] ||
      width !== k.shape[3]
    )
      throw new RangeError("Incompatible attention shapes");
    const result = node([batch, heads, length, v.shape[3]], "attention", [
      q,
      k,
      v,
    ]);
    nodes.get(result).attention = { scale, causal };
    return result;
  }

  function featureVector(value) {
    if (value === undefined) return;
    const t = nodes.has(value) ? value : array(value);
    if (t.shape.length !== 1) throw new RangeError("Expected a feature vector");
    return t;
  }
  class Normalization {
    constructor(weight, bias, eps) {
      this.weight = featureVector(weight);
      this.bias = featureVector(bias);
      if (
        this.weight &&
        this.bias &&
        this.weight.shape[0] !== this.bias.shape[0]
      )
        throw new RangeError("Expected equal weight and bias widths");
      this.eps = typeof eps === "number" ? Math.fround(eps) : NaN;
      if (!(this.eps > 0) || !Number.isFinite(this.eps))
        throw new RangeError("eps must be positive and finite in float32");
      Object.freeze(this);
    }
    forward(x) {
      if (
        !nodes.has(x) ||
        !x.shape.length ||
        [this.weight, this.bias].some((t) => t && t.shape[0] !== x.shape.at(-1))
      )
        throw new RangeError("Expected a matching last axis for normalization");
      const op = this instanceof RMSNorm ? "rmsNorm" : "layerNorm";
      const result = node(
        x.shape,
        op,
        [x, this.weight, this.bias].filter(Boolean),
      );
      nodes.get(result).norm = this;
      return result;
    }
  }
  class RMSNorm extends Normalization {
    constructor(weight, eps = 1e-5) {
      super(weight, undefined, eps);
    }
  }
  class LayerNorm extends Normalization {
    constructor(weight, bias, eps = 1e-5) {
      super(weight, bias, eps);
    }
  }
  class ReLU {
    forward(x) {
      return x.relu();
    }
  }
  class GELU {
    forward(x) {
      return x.gelu();
    }
  }
  class Softmax {
    forward(x) {
      return x.softmax();
    }
  }
  function mseLoss(prediction, target) {
    if (!nodes.has(prediction) || !nodes.has(target))
      throw new TypeError("mseLoss expects two tensors");
    if (
      prediction.shape.length !== target.shape.length ||
      prediction.shape.some((n, i) => n !== target.shape[i])
    )
      throw new RangeError("mseLoss expects equal shapes");
    return node([], "mse", [prediction, target]);
  }
  const nn = Object.freeze({
    Linear,
    Sequential,
    RMSNorm,
    LayerNorm,
    ReLU,
    GELU,
    Softmax,
    mseLoss,
  });
  return {
    ready,
    array,
    grad,
    valueAndGrad,
    withDevice,
    nn,
    loadSafetensors,
    saveSafetensors,
    scaledDotProductAttention,
  };
}

// Only immutable tensor storage from the facade reaches this cache.
// Pack at the upload boundary so a warm scope keeps the original cache keys.
export function packProjection(layer) {
  if (!layer.qkv) return layer;
  const { shape, qkv } = layer;
  const [, k, n] = shape,
    width = n / 3;
  const weights = new Float32Array(k * n),
    bias = qkv[1] || qkv[3] || qkv[5] ? new Float32Array(n) : undefined;
  for (let j = 0; j < 3; j++) {
    const matrix = qkv[2 * j],
      offset = j * width;
    if (qkv[2 * j + 1]) bias.set(qkv[2 * j + 1], offset);
    const transposed = qkv[6] & (1 << j);
    for (let i = 0; i < k; i++)
      for (let c = 0; c < width; c++)
        weights[i * n + offset + c] =
          matrix[transposed ? c * k + i : i * width + c];
  }
  return { shape, flags: 0, weights, bias };
}

export function sameLayers(current, layers) {
  return (
    current?.length === layers.length &&
    layers.every(({ shape, weights, bias, flags, eps, attention, qkv }, i) => {
      const old = current[i];
      return (
        (qkv ? qkv.every((v, j) => v === old.qkv?.[j]) : !old.qkv) &&
        weights === old.weights &&
        bias === old.bias &&
        flags === old.flags &&
        eps === old.eps &&
        (attention
          ? attention.every((v, j) => v === old.attention?.[j])
          : !old.attention) &&
        shape.every((dim, j) => dim === old.shape[j])
      );
    })
  );
}
