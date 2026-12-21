// Both snapshots share the tokenizer but have different stop tokens.
const tokenizerSHA256 = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4";
export const checkpoints = [
  {
    id: "standard",
    name: "Qwen3-0.6B",
    bytes: 335450584,
    eos: 151645,
    tokenizerSHA256,
    headerSHA256: "cdf6a0738a46d8c36eed082bc8ba668333e31372369bd3c39a65ff1749823fac",
    chunksSHA256: "ec19692e2de140b674652fcb51a373b7f5fc3a5d92c08f30afb1772aa4e6f3eb",
  },
  {
    id: "base",
    name: "Qwen3-0.6B-Base",
    bytes: 335450548,
    eos: 151643,
    tokenizerSHA256,
    headerSHA256: "4e24099b30b128b96b20e37962d68348046de919e4257b4dc6bf53c9f68caaab",
    chunksSHA256: "a45cbad61e659154f88aad7bd7668e9010ce297389448cbac98ee3e6cca952d9",
  },
];

// Size only selects a candidate. The worker verifies all three digests.
export function identify(weights) {
  const match = checkpoints.find(c => c.bytes === weights?.size);
  if (!match) throw Error("Choose model.safetensors from one of the linked snapshots.");
  return match;
}

// Validate the selection before opening a worker or reading either file.
export function selectCheckpoint(files) {
  const selected = Array.from(files);
  const weights = selected.find(file => file.name === "model.safetensors");
  const tokenizer = selected.find(file => file.name === "tokenizer.json");
  if (selected.length !== 2 || !weights || !tokenizer?.size) {
    throw Error("Select model.safetensors and tokenizer.json together, with no other files.");
  }
  return { checkpoint: identify(weights), weights, tokenizer };
}
