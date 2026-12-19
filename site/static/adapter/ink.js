// Fixed-size ink buffer. The visible keyboard cursor never enters the model.
export function drawingPad(pad, clear, changed) {
  const size = pad.width;
  const ink = document.createElement("canvas");
  ink.width = ink.height = size;
  const pen = ink.getContext("2d", { willReadFrequently: true });
  const display = pad.getContext("2d");
  pen.lineWidth = size / 7;
  pen.lineCap = "round";
  pen.strokeStyle = "white";
  let pointer, last, down = false;
  let cursor = [size / 2, size / 2];

  function paint() {
    display.clearRect(0, 0, size, size);
    display.drawImage(ink, 0, 0);
    if (pad.matches(":focus-visible")) {
      display.strokeStyle = "#ff6a1a";
      display.lineWidth = 3;
      display.strokeRect(cursor[0] - 6, cursor[1] - 6, 12, 12);
    }
  }

  function stroke(start, end) {
    pen.beginPath();
    pen.moveTo(...start);
    pen.lineTo(...end);
    pen.stroke();
    paint();
    changed();
  }

  function point(event) {
    const rect = pad.getBoundingClientRect();
    return [(event.clientX - rect.left) * size / rect.width,
            (event.clientY - rect.top) * size / rect.height];
  }

  pad.onpointerdown = event => {
    if (event.button !== 0 || pointer !== undefined) return;
    pointer = event.pointerId;
    pad.setPointerCapture(pointer);
    last = point(event);
  };
  pad.onpointermove = event => {
    if (event.pointerId !== pointer) return;
    const next = point(event);
    stroke(last, next);
    last = next;
  };
  pad.onlostpointercapture = () => { pointer = undefined; };
  pad.onfocus = paint;
  function lift() {
    down = false;
    pad.setAttribute("aria-label", "Digit pad, pen up");
    paint();
  }
  pad.onblur = lift;
  pad.onkeydown = event => {
    const steps = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };
    if (event.key === " ") {
      event.preventDefault();
      if (!event.repeat) down = !down;
      pad.setAttribute("aria-label", down ? "Digit pad, pen down" : "Digit pad, pen up");
    } else if (steps[event.key]) {
      event.preventDefault();
      const old = cursor;
      cursor = old.map((v, i) => Math.max(8, Math.min(size - 8, v + steps[event.key][i] * size / 12)));
      if (down) stroke(old, cursor);
      else paint();
    }
  };
  clear.onclick = () => {
    cursor = [size / 2, size / 2];
    pen.clearRect(0, 0, size, size);
    lift();
    changed();
  };

  return () => {
    const alpha = pen.getImageData(0, 0, size, size).data;
    let left = size, top = size, right = 0, bottom = 0;
    for (let i = 0; i < size * size; i++) {
      if (alpha[4 * i + 3] < 128) continue;
      const x = i % size, y = Math.floor(i / size);
      left = Math.min(left, x);
      right = Math.max(right, x + 1);
      top = Math.min(top, y);
      bottom = Math.max(bottom, y + 1);
    }
    const width = right - left, height = bottom - top;
    if (Math.max(width, height) < size / 5) return null;
    const scale = Math.min(24 / width, 32 / height);
    const pixels = Array(64).fill(0);
    for (let y = 0; y < 32; y++) {
      for (let x = 0; x < 32; x++) {
        const u = Math.floor(left + width / 2 + (x - 15.5) / scale);
        const v = Math.floor(top + height / 2 + (y - 15.5) / scale);
        if (u >= left && u < right && v >= top && v < bottom && alpha[4 * (v * size + u) + 3] >= 128)
          pixels[(y >> 2) * 8 + (x >> 2)] += 1 / 16;
      }
    }
    return pixels;
  };
}
