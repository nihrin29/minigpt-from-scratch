// The chat screen. (Sending questions to the model is added in the next step.)

const form = document.getElementById("ask-form");
const input = document.getElementById("question");

// The message box grows with the text, up to a few lines
input.addEventListener("input", () => {
  input.style.height = "auto";
  input.style.height = Math.min(input.scrollHeight, 140) + "px";
});

// Enter sends, Shift+Enter makes a new line
input.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); form.requestSubmit(); }
});

// Clicking a starter question puts it in the box
document.querySelectorAll(".starter").forEach((b) =>
  b.addEventListener("click", () => { input.value = b.textContent; input.focus(); }));

form.addEventListener("submit", (e) => e.preventDefault());
