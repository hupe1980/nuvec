import { ready } from "./lazy.js";
export * from "./lazy.js";

// The default browser import supports synchronous reads immediately.
await ready();
