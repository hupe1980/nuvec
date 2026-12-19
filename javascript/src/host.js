import * as threads from "node:worker_threads";
import { readFileSync, promises } from "node:fs";

const url = new URL("./wasm/cpu.wasm", import.meta.url);
export const host = {
  threads,
  read: () => promises.readFile(url),
  readSync: () => readFileSync(url),
};
