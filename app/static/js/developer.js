// Developer page: shows what happens inside Boop for one question.

const $ = (id) => document.getElementById(id);
const post = (url, body) => fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }).then((r) => r.json());

// ---------- live timer + word-by-word typing (like the chat) ----------
const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
function liveTimer(el, label) {             // shows "label 3.4 s", counting up until stop() is called
  const start = performance.now();
  const tick = () => { el.textContent = `${label} ${((performance.now() - start) / 1000).toFixed(1)} s`; };
  tick();
  const id = setInterval(tick, 100);
  return () => { clearInterval(id); return (performance.now() - start) / 1000; };
}
function typeOut(el, text) {                 // writes the text word by word, like Boop's chat answers
  el.textContent = "";
  if (reduceMotion) { el.textContent = text; return; }
  const words = text.split(" ");
  let i = 0;
  const id = setInterval(() => {
    el.textContent += (i ? " " : "") + words[i];
    i += 1;
    if (i >= words.length) clearInterval(id);
  }, 45);
}

// ---------- tabs ----------
document.querySelectorAll(".dev-tabs button").forEach((b) => b.addEventListener("click", () => {
  document.querySelectorAll(".dev-tabs button").forEach((x) => x.classList.toggle("on", x === b));
  document.querySelectorAll(".tab-pane").forEach((p) => p.classList.toggle("hidden", p.id !== "tab-" + b.dataset.tab));
}));

// ---------- Inspect: the 5 steps ----------
$("inspect-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const btn = e.target.querySelector("button");
  btn.disabled = true;
  const stop = liveTimer(btn, "Running…");
  const r = await post("/api/inspect", { question: $("inspect-q").value });
  const total = stop();
  btn.disabled = false; btn.textContent = "Run";
  if (r.error) return alert(r.error);
  $("inspect-out").classList.remove("hidden");

  // 2. safety check
  const s = r.safety;
  $("i-safety").innerHTML = "";
  const badge = document.createElement("span");
  badge.className = "due " + (s ? { toxic: "red", careful: "amber", safe: "grey" }[s.level] : "grey");
  badge.textContent = s ? `${s.label} for ${s.kind}s · ${s.name}` : "No food or plant from the list in this question";
  $("i-safety").append(badge);

  // 3. search results with scores
  $("i-search").innerHTML = "";
  if (!r.sources.length) $("i-search").textContent = r.note === "small talk" ? "Small talk: no search needed." : "Nothing relevant found.";
  r.sources.forEach((src, i) => {
    const row = document.createElement("div");
    row.className = "r" + (i === r.used ? " used" : "");
    row.innerHTML = `<span class="sc"></span><span></span>`;
    row.children[0].textContent = src.score.toFixed(2);
    row.children[1].textContent = `[${i + 1}] ${src.text}  · ${src.source}`;
    $("i-search").append(row);
  });

  // 4. the exact prompt and how much of the 256-token window it uses
  $("i-prompt").textContent = r.prompt || "(no prompt: answered without the model)";
  const used = r.prompt_tokens || 0;
  $("i-tokens").textContent = r.prompt_tokens ? `${used} / 256 tokens` : "";
  $("i-bar").style.width = Math.min(100, (used / 256) * 100) + "%";

  // 5. answer + numbers
  typeOut($("i-answer"), r.text);
  $("i-note").textContent = "How it was made: " + r.note;
  $("i-time").textContent = `${r.seconds} s model · ${total.toFixed(1)} s in total (incl. loading)`;
  $("i-speed").textContent = r.tok_per_s ? r.tok_per_s + " tok/s" : "—";
  $("i-model").textContent = r.model;
});

// ---------- Compare: ask the 3 models one after another ----------
$("compare-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const q = $("compare-q").value.trim();
  if (!q) return;
  const btn = e.target.querySelector("button");
  btn.disabled = true;
  const boxes = document.querySelectorAll(".cmp");
  const timeEl = (box) => {                        // the time line under each answer (made once)
    let t = box.querySelector(".cmp-time");
    if (!t) { t = document.createElement("div"); t.className = "cmp-time"; box.querySelector(".cmp-answer").after(t); }
    return t;
  };
  boxes.forEach((b) => {
    b.querySelector(".cmp-answer").textContent = "Waiting…";
    timeEl(b).textContent = "";
    b.classList.remove("ok", "bad");
  });
  for (const box of boxes) {                       // one at a time: each model is loaded, asked, unloaded
    const a = box.querySelector(".cmp-answer");
    const stop = liveTimer(a, "Loading the model and thinking…");
    const r = await post("/api/compare/" + box.dataset.model, { question: q });
    const total = stop();
    a.classList.toggle("small", !r.answer);
    typeOut(a, r.answer || r.note);
    timeEl(box).textContent = r.seconds !== undefined
      ? `⏱ ${total.toFixed(1)} s in total (model ${r.seconds} s)` : `⏱ ${total.toFixed(1)} s`;
  }
  btn.disabled = false;
});

// ✓ / ✗ marks (set by the presenter, not saved)
document.querySelectorAll(".cmp").forEach((box) => {
  box.querySelector(".mk.ok").onclick = () => { box.classList.toggle("ok"); box.classList.remove("bad"); };
  box.querySelector(".mk.bad").onclick = () => { box.classList.toggle("bad"); box.classList.remove("ok"); };
});
