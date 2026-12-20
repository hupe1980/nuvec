import { nn } from "nuvec";

const format = { bits: 4, groupSize: 64 } as const;
const bytes = nn.QuantizedLinear.loadMany(new Uint8Array(), format);
const response = nn.QuantizedLinear.loadMany(new Response(), format);
const layer: nn.QuantizedLinear | undefined = bytes.get("encoder.up");
const streamed: typeof bytes = await response;
// @ts-expect-error A lookup may miss.
const missing: nn.QuantizedLinear = streamed.get("unknown");
// @ts-expect-error The public map is read-only.
bytes.clear();
// @ts-expect-error Only affine four-bit checkpoints are supported.
nn.QuantizedLinear.loadMany(new Uint8Array(), { bits: 8, groupSize: 64 });

import { loadDecoder } from "nuvec/lm";
declare const checkpoint: import("nuvec/lm").Checkpoint;
const model = await loadDecoder({ checkpoint, weights: new Blob(), tokenizer: new Blob() });
const completion: string = (await model.generate("Hello", { maxTokens: 1, onText: chunk => chunk.toUpperCase() })).text;
// @ts-expect-error Raw completions require a string.
await model.generate([12]);
model.dispose();
