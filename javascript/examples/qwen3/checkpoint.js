// Both snapshots share the tokenizer but have different stop tokens.
const tokenizerSHA256 = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4";
const files = (repository, revision) => {
  const base = `https://huggingface.co/mlx-community/${repository}/resolve/${revision}/`;
  return { weights: base + "model.safetensors", tokenizer: base + "tokenizer.json" };
};
export const checkpoints = [
  {
    id: "standard",
    name: "Qwen3-0.6B",
    ...files("Qwen3-0.6B-4bit", "73e3e38d981303bc594367cd910ea6eb48349da8"),
    bytes: 335450584,
    eos: 151645,
    tokenizerSHA256,
    headerSHA256: "cdf6a0738a46d8c36eed082bc8ba668333e31372369bd3c39a65ff1749823fac",
    chunksSHA256: "ec19692e2de140b674652fcb51a373b7f5fc3a5d92c08f30afb1772aa4e6f3eb",
  },
  {
    id: "base",
    name: "Qwen3-0.6B-Base",
    ...files("Qwen3-0.6B-Base-4bit", "f493c65c2f0ff5a5fe37cc435cf8e2f1b6e72cf7"),
    bytes: 335450548,
    eos: 151643,
    tokenizerSHA256,
    headerSHA256: "4e24099b30b128b96b20e37962d68348046de919e4257b4dc6bf53c9f68caaab",
    chunksSHA256: "a45cbad61e659154f88aad7bd7668e9010ce297389448cbac98ee3e6cca952d9",
  },
];
