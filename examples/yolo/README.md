# YOLOv8n detection and pose

Run from this directory. Download the [nano checkpoints](https://huggingface.co/lmz/candle-yolo-v8/tree/be388c6fab95ae3035a039070e1b883b9c5a1325) after reviewing the model terms. The example checks the digest for each task. It never downloads a model or sends an image.

```sh
base=https://huggingface.co/lmz/candle-yolo-v8/resolve/be388c6fab95ae3035a039070e1b883b9c5a1325
curl -fLO "$base/yolov8n.safetensors"
curl -fLO "$base/yolov8n-pose.safetensors"
cargo run --release --locked -- cpu detect yolov8n.safetensors photo.jpg
cargo run --release --locked -- cpu pose yolov8n-pose.safetensors photo.jpg
```

Replace `cpu` with `metal` on Apple Silicon. The network runs on the selected device. The host resizes the image, decodes predictions and suppresses overlapping boxes per class.

Each JSON result has a zero-based COCO class, confidence score and `box` in original pixel coordinates (left, top, right, bottom). Pose adds 17 `points` in COCO order, each with x, y and confidence. An empty array means no detection passed the threshold.

Use a JPEG or PNG up to 48 MB and 16 megapixels. Rotate the pixels upright first. The longer side scales to 640 and both dimensions round down to multiples of 32. For tightly packed RGB8, replace `photo.jpg` with `image.rgb WIDTH HEIGHT`. Raw input also accepts two trailing thresholds for confidence and IoU (defaults 0.25 and 0.45).
