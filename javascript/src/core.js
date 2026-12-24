import { planning } from "./wasm/planner.js";
import { execute } from "./wasm/execute.js";
// Intrinsic accessors work across realms and ignore shadowed properties.
const typedArray = Object.getPrototypeOf(Float32Array.prototype);
const kind = Object.getOwnPropertyDescriptor(
  typedArray,
  Symbol.toStringTag,
).get;
const lengthOf = Object.getOwnPropertyDescriptor(typedArray, "length").get;

const bufferOf = Object.getOwnPropertyDescriptor(typedArray, "buffer").get;
const offsetOf = Object.getOwnPropertyDescriptor(typedArray, "byteOffset").get;
const bufferLength = Object.getOwnPropertyDescriptor(ArrayBuffer.prototype, "byteLength").get;

// Both GPU planners consume four words per graph instruction.
export function writeSteps(steps, values) {
  for (let i = 0; i < steps.length; i++) values.set(steps[i], 4 * i);
  return values;
}

export function lowerWasm(steps) {
  const wasm = planning();
  const base = wasm.reserve_steps(steps.length);
  if (!base) throw new RangeError("Cannot allocate GPU plan");
  writeSteps(steps, new Uint32Array(wasm.memory.buffer, base, steps.length * 4));
  const ptr = wasm.lower_dense();
  if (!ptr) return null;
  return new Uint32Array(wasm.memory.buffer, ptr);
}

async function probeWebGPU() {
  const gpu = globalThis.navigator?.gpu;
  if (await gpu?.requestAdapter().catch(() => 0)) return { status: "ready", action: "" };
  return { status: gpu ? "no_device" : "not_built", action: "No WebGPU adapter. Use the cpu device." };
}

export function createAPI(openGPU, host, lower = lowerWasm, probeGPU = probeWebGPU) {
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
  async function doctor() {
    const row = { backend: "cpu", status: "ready", action: "" };
    try {
      await ready();
      cpu();
    } catch (e) {
      Object.assign(row, { status: "driver_error", action: e.message });
    }
    const p = globalThis.process;
    const runtime = p?.versions?.node ? `node ${p.versions.node} ${p.platform} ${p.arch}` : navigator.userAgent;
    return { runtime, devices: [row, { backend: "gpu", ...(await probeGPU()) }] };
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

  function inspectHeader(prefix, length, packed) {
    const wasm = planning();
    const ptr = wasm.reserve_header(prefix.length);
    if (!ptr) throw new RangeError("Cannot allocate Safetensors header");
    new Uint8Array(wasm.memory.buffer, ptr, prefix.length).set(prefix);
    const cursor = wasm.inspect_header(packed);
    if (!cursor)
      throw new RangeError("Invalid Safetensors header or tensor ranges");
    if (cursor === 1) throw new RangeError("Expected at most 4096 tensors");
    if (cursor === 2)
      throw new RangeError(
        "Expected nonempty F32 tensors with at most eight dimensions",
      );
    const index = new DataView(wasm.memory.buffer);
    const declared = index.getUint32(cursor, true);
    if (!declared) {
      const field = new TextDecoder("utf-8", { ignoreBOM: true }).decode(
        new Uint8Array(index.buffer, cursor + 8, index.getUint32(cursor + 4, true)),
      );
      throw Object.assign(
        new RangeError(`Invalid Safetensors field ${JSON.stringify(field)}. Check the tensor shape and dtype.`),
        { code: "invalid_tensor" },
      );
    }
    if (length !== undefined && declared !== length)
      throw new RangeError("Invalid Safetensors file length");
    // Consume this view synchronously before another load can reuse the planner.
    return [index, cursor + 4, declared];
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

  function prefixSize(view) {
    const n = Number(view.getBigUint64(0, true));
    if (!n || n > 2 ** 20)
      throw new RangeError("Invalid Safetensors header (maximum 1 MiB)");
    return n + 8;
  }

  async function readCheckpoint(response, packed, format) {
    if (packed) checkAffineFormat(format);
    if (!response.body || response.bodyUsed)
      throw new TypeError("Expected an unread Safetensors response body");
    const reader = response.body.getReader();
    try {
      if (!response.ok || response.status === 206)
        throw new Error(`Expected a complete Safetensors response (HTTP ${response.status})`);
      let prefix = new Uint8Array(8);
      let position = 0, length, result, next = 0;
      const ranges = [];
      for (;;) {
        const { done, value } = await reader.read();
        if (done) {
          if (position !== length)
            throw new RangeError("Truncated Safetensors response");
          return result;
        }
        const chunk = byteView(value);
        let i = 0;
        while (prefix && i < chunk.length) {
          const n = Math.min(prefix.length - position, chunk.length - i);
          prefix.set(chunk.subarray(i, i + n), position);
          i += n;
          position += n;
          if (position !== prefix.length) break;
          if (position === 8) {
            const full = new Uint8Array(prefixSize(new DataView(prefix.buffer)));
            full.set(prefix);
            prefix = full;
            continue;
          }
          const [index, cursor, declared] = inspectHeader(prefix, undefined, packed);
          length = declared;
          prefix = null;
          const fill = (offset, target) => ranges.push({ offset, target });
          const source = { index, cursor, fill };
          result = packed === 2 ? decodeTensors(source, true)
            : packed ? new PackedWeights(source) : decodeTensors(source);
          // Packed fields may appear in any order. Rust has checked all ranges.
          if (packed) ranges.sort((a, b) => a.offset - b.offset);
        }
        if (i === chunk.length) continue;
        const end = position + chunk.length - i;
        if (end > length) throw new RangeError("Trailing Safetensors bytes");
        // Intersect this chunk with each destination, skipping alignment padding.
        while (next < ranges.length && ranges[next].offset < end) {
          const { offset, target } = ranges[next];
          const from = Math.max(position, offset);
          const to = Math.min(end, offset + target.length);
          target.set(chunk.subarray(i + from - position, i + to - position), from - offset);
          if (to < offset + target.length) break;
          next++;
        }
        position = end;
      }
    } catch (error) {
      // A clone can defer cancellation.
      void reader.cancel().catch(() => {});
      throw error;
    } finally {
      reader.releaseLock();
    }
  }

  function byteView(bytes) {
    if (kind.call(bytes) !== "Uint8Array")
      throw new TypeError("Expected Safetensors bytes as Uint8Array");
    const length = lengthOf.call(bytes);
    const buffer = bufferOf.call(bytes);
    // Reject shared storage and ignore overridden view accessors.
    bufferLength.call(buffer);
    const start = offsetOf.call(bytes);
    return new Uint8Array(buffer, start, length);
  }

  function checkpoint(bytes, packed) {
    const { buffer, byteOffset: start, length } = byteView(bytes);
    if (length < 9 || length > 2 ** 26)
      throw new RangeError("Expected a Safetensors file of at most 64 MiB");
    const end = prefixSize(new DataView(buffer, start, length));
    if (end > length) throw new RangeError("Truncated Safetensors header");
    const [index, cursor] = inspectHeader(
      new Uint8Array(buffer, start, end),
      length,
      packed,
    );
    const fill = (offset, target) =>
      target.set(new Uint8Array(buffer, start + offset, target.length));
    return { index, cursor, fill };
  }

  function loadSafetensors(bytes) {
    if (kind.call(bytes) === undefined && typeof bytes?.ok === "boolean")
      return readCheckpoint(bytes, false);
    return decodeTensors(checkpoint(bytes, false));
  }

  function decodeTensors({ index, cursor, fill }, namedPacked = false) {
    const read = () => {
      const n = index.getUint32(cursor, true);
      cursor += 4;
      return n;
    };
    const decoder = new TextDecoder("utf-8", { fatal: true, ignoreBOM: true });
    const result = new Map();
    const count = read();
    for (let i = 0; i < count; i++) {
      const offset = namedPacked ? 0 : read();
      const shape = namedPacked ? undefined : Array.from({ length: read() }, read);
      const n = read();
      const name = decoder.decode(new Uint8Array(index.buffer, cursor, n));
      cursor += n;
      if (namedPacked) {
        result.set(name, new PackedWeights({ index, cursor, fill }));
        cursor += 6 * 4;
        continue;
      }
      const data = new Float32Array(size(shape));
      fill(offset, new Uint8Array(data.buffer));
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
      throw Object.assign(
        new RangeError("Expected equal shapes, a scalar or a matching row vector"),
        { code: "shape" },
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
        if (device === "cpu" && nodes.get(this).data) return this.evalSync();
        if (signal) signal = AbortSignal.any([signal]);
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
      signal = signal
        ? AbortSignal.any(scope.signal ? [signal, scope.signal] : [signal])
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
      return (nodes.get(this).data ?? evaluate(this)[0])[0];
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
    // A private dependent signal keeps cancellation independent of caller listeners.
    if (signal) signal = AbortSignal.any([signal]);
    const session = await open(name, signal);
    const device = Object.freeze({ name, backend: session.backend });
    scopes.set(device, { session, signal, nextCache: 1, cacheElements: 0 });
    try {
      signal?.throwIfAborted();
      return await fn(device);
    } finally {
      scopes.delete(device);
      session.dispose?.();
    }
  }

  function packedActivation(op) {
    return op === "relu" ? 2 : op === "gelu" ? 1024 : 0;
  }

  function packedInput(t) {
    const node = nodes.get(t);
    return node?.packed || (packedActivation(node?.op) && nodes.get(node.args[0]).packed);
  }

  function affinePlan(output, limit, gpu) {
    if (gpu && host) throw new TypeError("Use CPU or browser WebGPU for packed inference");
    const layers = [];
    let cursor = output, total = 0, intermediates = 0, work = 0;
    while (!nodes.get(cursor).data) {
      let step = nodes.get(cursor);
      const flags = packedActivation(step.op);
      if (flags) step = nodes.get(step.args[0]);
      const { k, n, weights, bias } = step.packed;
      cursor = step.args[0];
      const m = size(cursor.shape) / k;
      total += weights.length + (bias?.length ?? 0);
      intermediates += m * n;
      work += m * k * n;
      if (layers.length >= 32 || work > limit || total + intermediates > 2 ** 24)
        throw new RangeError("Packed network exceeds the device limit");
      layers.push({ shape: [m, k, n], flags, packed: true, weights, bias });
    }
    const x = nodes.get(cursor).data;
    if (total + intermediates + x.length > 2 ** 24)
      throw new RangeError("Packed network exceeds the device limit");
    layers.reverse();
    if (gpu) return { x, layers };
    const inputs = [[0, x]];
    let offset = x.length;
    const steps = layers.map(({ shape, flags, weights, bias }) => {
      inputs.push([offset, weights]);
      offset += weights.length;
      if (bias) {
        inputs.push([offset, bias]);
        offset += bias.length;
      }
      // Wasm uses compact opcodes. WebGPU shares the dense activation bits.
      return [(flags === 1024 ? 4 : flags) | Number(!!bias), ...shape];
    });
    return { affine: true, steps, inputs, total: offset, length: size(output.shape) };
  }

  function dense(output, residual) {
    const node = nodes.get(output);
    if (node.op === "softmax") {
      const [m, n] = output.shape;
      if (output.shape.length !== 2 || !m || !n || n > 1024)
        throw Object.assign(new TypeError("GPU softmax requires a matrix with 1–1024 columns"), { code: "unsupported_graph" });
      if (packedInput(node.args[0])) {
        const plan = affinePlan(node.args[0], 2 ** 30, true);
        plan.layers.push({ shape: [m, n, n], flags: 4096 });
        return plan;
      }
    }
    if (packedInput(output)) return affinePlan(output, 2 ** 30, true);
    const { steps, inputs } = planGraph(output, 2 ** 30, undefined, true);
    if (steps.some(([op]) => op === 16 || op === 17))
      throw new TypeError("General axis permutations require CPU");
    const plan = lower(steps);
    if (residual && !plan) throw new TypeError("Use the original input as residual");
    if (!plan)
      throw Object.assign(
        new TypeError(steps.some(([op]) => op === codes.rope)
          ? "GPU rope requires matching rotations on projected queries and keys. Use CPU for standalone rotation."
          : steps.some(([op]) => op === codes.swiglu)
          ? "GPU SwiGLU requires two equal-width matmul or Linear projections of the same input. Use CPU for other graphs."
          : "GPU evaluation requires a matmul, Linear, normalization, attention or terminal softmax chain. Use CPU for other expressions."),
        { code: "unsupported_graph" },
      );
    const data = new Map(inputs);
    const [count, start] = plan;
    const layers = [];
    for (let i = 1; i <= count; i++) {
      const offset = 13 * i;
      const [weights, bias, flags, rows, k, n, bits] = plan.subarray(
        offset,
        offset + 7,
      );
      if (flags === 4096) {
        layers.push({ shape: [rows, k, n], flags });
        continue;
      }
      if (flags === 512 || flags === 8192) {
        const pair = (j) => [
          data.get(plan[offset + j]),
          data.get(plan[offset + j + 1] - 1),
        ];
        layers.push({
          shape: [rows, k, n],
          flags: flags === 512 ? 0 : flags,
          projections: [...pair(0), ...pair(6), ...(flags === 512 ? pair(8) : []), plan[offset + 10]],
        });
        continue;
      }
      const attention = plan[offset + 7]
        ? Array.from(plan.subarray(offset + 7, offset + 13))
        : undefined;
      if (attention?.[5] & 16) {
        // Packed QKV reuses weight slots for RoPE.
        if (bias) attention.push(weights, bias);
        layers.push({ shape: [rows, k, n], flags, attention });
        continue;
      }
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
    swiglu: 24,
    rope: 25,
  };
  function planGraph(output, limit, parameters, gpu = false) {
    const root = nodes.get(output);
    if (!parameters && !gpu && root.op === "softmax" && packedInput(root.args[0])) {
      const plan = affinePlan(root.args[0], limit, false);
      plan.steps.push([codes.softmax, 0, 0, 0]);
      return plan;
    }
    if (!parameters && packedInput(output))
      return affinePlan(output, limit, false);
    const ids = new Map(),
      stack = [output],
      steps = [],
      inputs = [];
    let slot = 0,
      total = 0,
      work = 0,
      values = 0;
    // Separate aliased primals from captures.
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
      const { op, args, data, norm, attention, axes, rotation } = nodes.get(t);
      if (op === "affine")
        throw new TypeError("Evaluate the packed layer separately before other operations");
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
      } else if (rotation) {
        // Input index and token count minus one fit in 16 bits each.
        steps.push([codes.rope, ids.get(a) + (a.shape.at(-2) - 1) * 65536, ...rotation]);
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
        throw Object.assign(
          new TypeError("Return a scalar loss using sum() or mean()"),
          { code: "non_scalar_loss" },
        );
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

  function checkAffineFormat({ bits, groupSize, mode = "affine" } = {}) {
    if (bits !== 4 || groupSize !== 64 || mode !== "affine")
      throw new RangeError("Expected affine weights with bits: 4 and groupSize: 64");
  }

  class PackedWeights {
    constructor({ index, cursor, fill }) {
      const [n, k, words, scales, offsets, outputBias] =
        Array.from({ length: 6 }, (_, i) => index.getUint32(cursor + 4 * i, true));
      const groups = n * (k / 64);
      // One bit-preserving upload, even for words that encode NaNs as floats.
      const weights = new Float32Array(groups * 10);
      const raw = new Uint8Array(weights.buffer);
      fill(words, raw.subarray(0, groups * 32));
      fill(scales, raw.subarray(groups * 32, groups * 36));
      fill(offsets, raw.subarray(groups * 36));
      const bias = outputBias ? new Float32Array(n) : undefined;
      if (bias) fill(outputBias, new Uint8Array(bias.buffer));
      Object.assign(this, { k, n, weights, bias });
    }

    validate() {
      // Packed words may encode NaNs. Only the two parameter arrays and bias are floats.
      const { weights, bias, n, k } = this;
      const groups = n * (k / 64);
      if (!weights.subarray(groups * 8, groups * 9).every(Number.isFinite))
        throw new RangeError("Expected finite scales");
      if (!weights.subarray(groups * 9).every(Number.isFinite))
        throw new RangeError("Expected finite biases (offsets)");
      if (bias && !bias.every(Number.isFinite))
        throw new RangeError("Expected finite bias");
    }
  }

  class QuantizedLinear {
    #layer;
    static loadMany(source, format) {
      function finish(layers) {
        for (const [name, weights] of layers) {
          try {
            layers.set(name, new QuantizedLinear(weights));
          } catch (error) {
            throw new RangeError(`Invalid packed layer ${JSON.stringify(name.slice(0, 160))}: ${error.message}`);
          }
        }
        return layers;
      }
      if (kind.call(source) === undefined && typeof source?.ok === "boolean")
        return readCheckpoint(source, 2, format).then(finish);
      checkAffineFormat(format);
      return finish(decodeTensors(checkpoint(source, 2), true));
    }
    static async fromResponse(response, format) {
      return new QuantizedLinear(await readCheckpoint(response, true, format));
    }
    constructor(bytes, format) {
      if (!(bytes instanceof PackedWeights)) {
        checkAffineFormat(format);
        bytes = new PackedWeights(checkpoint(bytes, true));
      }
      bytes.validate();
      this.#layer = bytes;
      Object.freeze(this);
    }

    forward(x) {
      const { k, n } = this.#layer;
      if ((!nodes.get(x)?.data && !packedInput(x)) || x.shape.at(-1) !== k)
        throw new TypeError(`Expected a materialized input or packed layer with ${k} features`);
      const result = node([...x.shape.slice(0, -1), n], "affine", [x]);
      nodes.get(result).packed = this.#layer;
      return result;
    }
  }

  class Linear {
    static fromWeights(state, prefix = "") {
      if (typeof prefix !== "string" || (prefix && prefix.split(".").includes("")))
        throw new TypeError("Expected a dot-separated layer prefix");
      const base = prefix ? prefix + "." : "";
      const weight = state.get(base + "weight");
      if (!nodes.has(weight))
        throw new TypeError(`Expected a tensor at ${base}weight`);
      const bias = state.get(base + "bias");
      if ((bias !== undefined || state.has(base + "bias")) && !nodes.has(bias))
        throw new TypeError(`Expected a tensor at ${base}bias`);
      return new Linear(weight, bias);
    }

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
  function rope(x, options = {}) {
    if (!nodes.has(x) || !options || typeof options !== "object" || Array.isArray(options) ||
        Object.keys(options).some(k => !["base", "offset", "traditional"].includes(k)))
      throw new TypeError("Expected a tensor and rope options { offset, traditional, base }");
    const { offset = 0, traditional = false, base = 10000 } = options;
    const length = x.shape.at(-2);
    if (x.shape.length < 3 || !length || length > 65536 || !x.shape.at(-1) || x.shape.at(-1) % 2)
      throw new RangeError("rope expects [batch, ..., 1–65536 tokens, even positive width]");
    if (typeof traditional !== "boolean" || !Number.isInteger(offset) || offset < 0 ||
        offset + length > 2 ** 24 || typeof base !== "number" || !(base >= 1) || !Number.isFinite(Math.fround(base)))
      throw new RangeError("Expected boolean traditional, positions in [0, 2^24) and finite float32 base >= 1");
    const result = node(x.shape, "rope", [x]);
    nodes.get(result).rotation = [offset + (traditional ? 2 ** 31 : 0), new Uint32Array(Float32Array.of(base).buffer)[0]];
    return result;
  }

  function swiglu(gate, up) {
    if (!nodes.has(gate) || !nodes.has(up))
      throw new TypeError("swiglu expects two tensors");
    if (gate.shape.length !== up.shape.length || gate.shape.some((n, i) => n !== up.shape[i]))
      throw new RangeError("swiglu expects equal shapes");
    return node(gate.shape, "swiglu", [gate, up]);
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
  const maxCacheElements = 2 ** 24; // 64 MiB of FP32 keys and values per scope
  const maxTokens = device => device.backend === "webgpu" ? 2048 : 2 ** 24;

  class AttentionCache {
    #device;
    #capacity;
    #id;
    #length = 0;
    #layout;
    #busy = false;
    constructor(capacity, device) {
      const scope = scopes.get(device);
      if (!scope || device.name !== "gpu")
        throw new TypeError("Pass a live GPU scope from withDevice");
      if (!Number.isSafeInteger(capacity) || capacity < 1 || capacity > maxTokens(device))
        throw new RangeError(`Invalid cache capacity. Choose 1–${maxTokens(device)} tokens`);
      this.#capacity = capacity;
      this.#device = device;
      this.#id = scope.nextCache++;
    }
    get capacity() { return this.#capacity; }
    get length() { return this.#length; }
    truncate(length) {
      if (this.#busy) throw new Error("Await the current cache update");
      if (!Number.isSafeInteger(length) || length < 0 || length > this.#length)
        throw new RangeError("Can only shorten the committed prefix");
      this.#length = length;
    }
    clear() { this.truncate(0); }
    async attend(q, k, v, { signal, output, residual, feedForward } = {}) {
      const scope = scopes.get(this.#device);
      if (!scope) throw new Error("The GPU scope ended");
      if (this.#busy) throw new Error("Await the current cache update");
      signal = signal ? AbortSignal.any(scope.signal ? [signal, scope.signal] : [signal]) : scope.signal;
      signal?.throwIfAborted();
      const inputs = [q, k, v].map(t => {
        if (!nodes.has(t) || t.shape.length !== 4)
          throw new TypeError("Pass [batch, heads, tokens, width] tensors");
        return nodes.get(t).data;
      });
      const [b, h, n, d] = q.shape;
      const kv = k.shape[1];
      const layout = [b, h, kv, d].join();
      if (h % kv || [k, v].some(t => t.shape.join() !== [b, kv, n, d].join()))
        throw new RangeError("Match key and value shapes and use a whole number of query heads per KV head");
      if (this.#layout && layout !== this.#layout)
        throw new RangeError("Attention layout changed. Use a new cache for a different batch or head layout");
      const capacity = this.#capacity, start = this.#length;
      if (n > capacity - start) {
        const limit = maxTokens(this.#device);
        const hint = start + n > limit
          ? `This backend supports at most ${limit} tokens. Shorten the sequence`
          : "For a longer sequence, replay the prefix in a larger cache";
        throw new RangeError(`Token capacity exceeded (${n} requested, ${capacity - start} available). ${hint}`);
      }
      const elements = 2 * b * kv * capacity * d;
      if (!this.#layout && scope.cacheElements + elements > maxCacheElements) {
        const available = (maxCacheElements - scope.cacheElements) * 4;
        const hint = elements > maxCacheElements
          ? "Reduce batch size or cache capacity"
          : "For a new request, reuse a compatible cache with clear() or start a new scope";
        throw new RangeError(`GPU scope exceeds 64 MiB of cached keys and values (${elements * 4} requested, ${available} available in bytes). ${hint}`);
      }
      const cache = { slot: this.#id, capacity, start, dims: [b, h, kv, n, d] };
      let plan, shape = q.shape;
      if (feedForward !== undefined || output !== undefined || residual !== undefined || !inputs.every(Boolean)) {
        let y = scaledDotProductAttention(q, k, v, { causal: true });
        if (output !== undefined) {
          if (!(output instanceof Linear) || inputs.some(Boolean))
            throw new TypeError("output requires Linear and three lazy projections");
          y = output.forward(y.transpose([0, 2, 1, 3]).reshape([b, n, h * d]));
          shape = y.shape;
        }
        if (residual !== undefined) {
          if (!output || !nodes.has(residual) || residual.shape.join() !== shape.join())
            throw new RangeError("residual requires a matching output layer");
          y = y.add(residual);
        }
        if (feedForward !== undefined) {
          const { norm, gate, up, down } = feedForward ?? {};
          if (!residual || !(norm instanceof RMSNorm) || ![gate, up, down].every(l => l instanceof Linear))
            throw new TypeError("feedForward requires a residual, RMSNorm and gate, up and down Linear layers");
          const u = norm.forward(y);
          y = down.forward(swiglu(gate.forward(u), up.forward(u))).add(y);
        }
        plan = dense(y, residual);
        const layers = plan.layers;
        const norm = +(layers[0].eps !== undefined);
        const projection = layers[norm], a = layers[norm + 1]?.attention;
        if (layers.length !== norm + (feedForward ? 6 : output ? 3 : 2) || layers[0].flags ||
            (norm && layers[0].shape[0] !== b * n) ||
            !projection?.projections || a?.[5] !== (output ? 25 : 17) ||
            (residual && layers[norm + 2].flags !== 9) ||
            (feedForward && layers.at(-1).flags !== 1 + 8 * (norm + 4)))
          throw new TypeError("Use shared QKV input, optional RMSNorm and the original residual");
        const scores = b * h * n * (start + n);
        let work = 2 * scores * d;
        for (const { shape: [rows, k, n], eps, attention } of layers)
          if (!attention) work += rows * n * (eps === undefined ? k : 1);
        if (scores > 2 ** 24 || work > 2 ** 30)
          throw new RangeError("Cached attention exceeds the GPU work limit");
        if (a.length === 8) {
          if ((a[6] & 0x7fffffff) !== start)
            throw new RangeError("Rotary offset must equal cache.length");
          // Only the pairing is static.
          a[6] -= start;
        }
      }
      this.#busy = true;
      try {
        const data = await scope.session.attend(cache, plan ?? inputs, signal);
        signal?.throwIfAborted();
        if (!scopes.has(this.#device)) throw new Error("The GPU scope ended");
        if (!this.#layout) scope.cacheElements += elements;
        this.#layout = layout;
        this.#length += n;
        return node(shape, "input", [], data);
      } finally {
        this.#busy = false;
      }
    }
  }

  const nn = Object.freeze({
    AttentionCache,
    Linear,
    QuantizedLinear,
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
    doctor,
    array,
    grad,
    valueAndGrad,
    withDevice,
    nn,
    loadSafetensors,
    saveSafetensors,
    rope,
    scaledDotProductAttention,
    swiglu,
  };
}

// Pack on upload so cache hits reuse the original tensor identities.
export function packProjection(layer) {
  if (!layer.projections) return layer;
  const { shape, projections, flags } = layer;
  const [, k, n] = shape;
  const weights = new Float32Array(k * n),
    bias = projections[1] || projections[3] || projections[5] ? new Float32Array(n) : undefined;
  let offset = 0;
  for (let j = 0; j * 2 + 1 < projections.length; j++) {
    const matrix = projections[2 * j],
      width = matrix.length / k;
    if (projections[2 * j + 1]) bias.set(projections[2 * j + 1], offset);
    const transposed = projections.at(-1) & (1 << j);
    if (!transposed && width >= 64) {
      for (let i = 0; i < k; i++)
        weights.set(matrix.subarray(i * width, (i + 1) * width), i * n + offset);
    } else if (transposed) {
      for (let start = 0; start < width; start += 32) {
        const end = Math.min(start + 32, width);
        for (let i = 0; i < k; i++)
          for (let c = start; c < end; c++)
            weights[i * n + offset + c] = matrix[c * k + i];
      }
    } else {
      for (let i = 0; i < k; i++)
        for (let c = 0; c < width; c++)
          weights[i * n + offset + c] = matrix[i * width + c];
    }
    offset += width;
  }
  return { shape, flags, weights, bias };
}

export function sameLayers(current, layers, cached = false) {
  return (
    current?.length === layers.length &&
    layers.every(({ shape, weights, bias, flags, eps, attention, projections, packed }, i) => {
      const old = current[i];
      return (
        (projections ? projections.every((v, j) => v === old.projections?.[j]) : !old.projections) &&
        packed === old.packed &&
        weights === old.weights &&
        bias === old.bias &&
        flags === old.flags &&
        eps === old.eps &&
        (attention
          ? attention.length === old.attention?.length && attention.every((v, j) => (cached && j === 3) || v === old.attention[j])
          : !old.attention) &&
        shape.every((dim, j) => (cached && j === 0) || dim === old.shape[j])
      );
    })
  );
}
