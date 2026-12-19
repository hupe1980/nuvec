(() => {
  const guide = document.getElementById("workloads");
  const controls = guide.querySelector(".choices");
  const answers = guide.querySelectorAll("[data-answer]");
  const button = guide.querySelector("button");
  const feedback = guide.querySelector("output");
  const selection = name => controls.querySelector(`input[name="${name}"]:checked`)?.value;
  let command = "";

  function update() {
    const device = selection("dev");
    const work = selection("work");
    let key = "unknown";
    if (["cpu", "metal", "cuda"].includes(device)) {
      if (["matmul", "packed", "bf16"].includes(work)) {
        key = device === "cuda" ? "cuda" : `${work}-${device}`;
      }
      if (work === "speech") key = "speech";
    }
    command = "";
    for (const answer of answers) {
      answer.hidden = answer.dataset.answer !== key;
      if (!answer.hidden && key.includes("-")) {
        const suffix = work === "matmul" ? "" : ` --workload ${work}`;
        const expected = `python -m nuvec --check ${device}${suffix}`;
        if (answer.querySelector("code")?.textContent === expected) command = expected;
      }
    }
    button.hidden = !command;
    feedback.textContent = "";
  }

  button.addEventListener("click", async () => {
    const text = command;
    if (!text) return;
    let message;
    try {
      await navigator.clipboard.writeText(text);
      message = "Copied.";
    } catch {
      message = "Select the command above to copy it manually.";
    }
    if (command === text) feedback.textContent = message;
  });
  controls.addEventListener("change", update);
  window.addEventListener("pageshow", update);
  update();
  controls.hidden = false;
})();
