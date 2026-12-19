// The packer includes execute.js in this verified, self-contained worker.
const port =
  typeof self === "undefined"
    ? globalThis.process.getBuiltinModule("node:worker_threads").parentPort
    : self;
const version = 8;
port.onmessage = ({ data }) => {
  port.onmessage = null;
  try {
    const instance = new WebAssembly.Instance(data);
    let previous = 0;
    port.onmessage = ({ data: { id, plan } }) => {
      if (
        id !== ++previous ||
        plan.gradient !== undefined ||
        plan.sizes !== undefined
      )
        throw Error("Invalid graph request");
      const [values] = execute(instance.exports, plan);
      port.postMessage({ id, version, values }, [values.buffer]);
    };
    port.postMessage({
      id: 0,
      version,
      backend: "wasm",
    });
  } catch {
    port.postMessage({ id: 0, version, error: "wasm_blocked" });
  }
};
