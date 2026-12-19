// Read the code element so repeated copies never include button text.
if (navigator.clipboard?.writeText) {
  document.querySelectorAll(".prose pre > code, .example pre > code").forEach((code) => {
    const button = document.createElement("button");
    button.className = "copy";
    button.type = "button";
    button.textContent = "Copy";
    button.setAttribute("aria-live", "polite");
    let reset;
    button.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(code.innerText.trimEnd());
        button.textContent = "Copied";
      } catch {
        button.textContent = "Select code to copy";
      }
      clearTimeout(reset);
      reset = setTimeout(() => { button.textContent = "Copy"; }, 1800);
    });
    code.after(button);
  });
}
