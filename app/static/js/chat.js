// The chat screen. The flow for one question:
//   1. show my message + "Boop is thinking…"
//   2. send the question to the server: POST /api/ask. The server streams each real step as it happens
//      (safety list ✓, search ✓, asking my GPT…), and the step list fills in live
//   3. replace the step list with the answer (the steps fold into "Thought for 3.1s ›"): mood face, safety badge, text appearing word by word,
//      [1] source marker, buttons (read aloud, copy, another source, 👍 👎, save to notes), follow-up chips

const B = window.BOOP;
const form = document.getElementById("ask-form");
const input = document.getElementById("question");
const thread = document.getElementById("thread");
const empty = document.getElementById("empty");
const sendBtn = form.querySelector(".send");
const panel = document.getElementById("sources-panel");
const sourcesList = document.getElementById("sources-list");
const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches || document.body.classList.contains("no-anim");

// ---------- small helpers ----------
const el = (tag, cls, text) => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;     // textContent = never runs HTML typed by someone
  return e;
};
const face = (mood) => document.getElementById("tpl-mood-" + (mood || "happy")).content.cloneNode(true);
const scrollDown = () => thread.scrollTo({ top: thread.scrollHeight, behavior: reduceMotion ? "auto" : "smooth" });
const kindWord = (k) => (k === "other" || !k ? "pets" : k + "s");

// ---------- my message ----------
function addMine(text) {
  const row = el("div", "msg me");
  row.append(el("div", "bubble", text), document.getElementById("tpl-me").content.cloneNode(true));
  thread.append(row);
  scrollDown();
}

// ---------- Boop thinking: the real steps, live ----------
// The server sends each step the moment it happens. The newest step gets the little cat face
// (still working); when the next one arrives, the previous step gets a ✓.
const catFace = () => document.getElementById("tpl-cat").content.cloneNode(true);

function stepRow(s, working) {
  const r = el("div", "think-step" + (working ? " working" : ""));
  const icon = el("span", "step-icon");
  if (working) icon.append(catFace()); else icon.textContent = "✓";
  const label = el("span", "step-label", s.label);
  if (s.detail) label.append(el("span", "step-detail", " · " + s.detail));
  r.append(icon, label);
  return r;
}

function addThinking() {
  const row = el("div", "msg boop thinking");
  const head = el("div", "who");
  head.append(face("thinking"), el("b", "", "Boop"));
  const title = el("div", "think-title", "Boop is thinking…");
  const list = el("div", "think-steps");
  row.append(head, title, list);
  thread.append(row);
  scrollDown();
  const start = Date.now();
  const clock = setInterval(() => (title.textContent = `Boop is thinking… ${Math.floor((Date.now() - start) / 1000)}s`), 1000);
  let current = null;                               // the step still working (has the cat face)
  return {
    remove: () => { clearInterval(clock); row.remove(); },
    step: (s) => {
      if (current) current.row.replaceWith(stepRow(current.s, false));   // the previous step is finished now
      current = { s, row: stepRow(s, true) };
      list.append(current.row);
      scrollDown();
    },
  };
}

// After the answer: a quiet "Thought for 3.1s ›" line; click it to see the steps again
function thoughtFor(m) {
  if (!m.steps || !m.steps.length) return null;
  const box = el("details", "thought");
  const secs = m.seconds != null ? m.seconds : m.steps[m.steps.length - 1].t;
  box.append(el("summary", "", `Thought for ${Number(secs).toFixed(1)}s`));
  const list = el("div", "think-steps");
  m.steps.forEach((s) => list.append(stepRow(s, false)));
  box.append(list);
  return box;
}

// ---------- Boop's answer ----------
function addBoop(m, animate) {
  const row = el("div", "msg boop");
  const head = el("div", "who");
  head.append(face(m.mood), el("b", "", "Boop"));
  row.append(head);
  const thought = thoughtFor(m);
  if (thought) row.append(thought);

  // Safety badge (from the checked list, not the model)
  if (m.safety) {
    const s = m.safety;
    const icon = { toxic: "❌", careful: "⚠️", safe: "✅" }[s.level];
    const badge = el("div", "safety " + s.level);
    const top = el("div", "safety-top");
    top.append(el("b", "", `${icon} ${s.label} for ${kindWord(s.kind)}`), el("span", "verified", "· verified fact"));
    badge.append(top, el("div", "", `${s.name}: ${s.why}`));
    row.append(badge);
  }
  // Emergency banner
  if (m.emergency) {
    const ban = el("div", "emergency");
    ban.append(el("span", "", "🚨 This could be an emergency. Please call a vet now. "));
    const a = el("a", "", "Find a vet");
    a.href = "/vets";
    ban.append(a);
    row.append(ban);
  }

  const text = el("div", "answer");
  row.append(text);
  const after = el("div", "after");                 // sources, buttons and chips appear after the typing
  row.append(after);
  thread.append(row);

  // [1] [2] markers: which source(s) the answer came from (an explanation + advice can use two)
  const markers = () => {
    if (m.used === null || m.used === undefined || !m.sources.length) return [];
    return [m.used, m.also].filter((i) => i !== null && i !== undefined).map((i) => {
      const b = el("button", "mark", `[${i + 1}]`);
      b.title = "Show this source";
      b.onclick = () => openSources(m, i);
      return b;
    });
  };

  const finish = () => {
    markers().forEach((mk) => text.append(" ", mk));
    buildAfter(after, m);
    if (animate && B.readAloud) speak(m.text);
    if (animate && m.mood === "winky") hearts(row);
    scrollDown();
  };

  if (animate && !reduceMotion) {
    // word by word, like typing
    const words = m.text.split(" ");
    let i = 0;
    const timer = setInterval(() => {
      text.textContent += (i ? " " : "") + words[i];
      i += 1;
      scrollDown();
      if (i >= words.length) { clearInterval(timer); finish(); }
    }, 45);
  } else {
    text.textContent = m.text;
    finish();
  }
}

function buildAfter(after, m) {
  if (m.sources && m.sources.length) {
    const sb = el("button", "sources-btn", `📚 Sources (${m.sources.length})`);
    sb.onclick = () => openSources(m, m.used);
    after.append(sb);
  }

  const acts = el("div", "acts");
  const btn = (label, title, fn) => { const b = el("button", "act", label); b.title = title; b.setAttribute("aria-label", title); b.onclick = () => fn(b); acts.append(b); return b; };
  if ("speechSynthesis" in window) btn("🔊", "Read aloud", () => speak(m.text));
  btn("⧉", "Copy", (b) => { navigator.clipboard?.writeText(m.text); flashLabel(b, "✓"); });
  if (m.question && m.sources && m.sources.length) btn("↻", "Show another source", () => ask(m.question, (m.skip || 0) + 1));
  const up = btn("👍", "Helpful", (b) => feedback(m, 1, b, down));
  const down = btn("👎", "Not helpful", (b) => feedback(m, -1, b, up));
  if (m.feedback === 1) up.classList.add("on");
  if (m.feedback === -1) down.classList.add("on");
  if (B.petName) {
    const pin = el("button", "act pin", `📌 Save to ${B.petName}'s notes`);
    pin.onclick = () => saveNote(m, pin);
    acts.append(pin);
  }
  after.append(acts);

  if (m.followups && m.followups.length) {
    const chips = el("div", "followups");
    m.followups.forEach((q) => {
      const c = el("button", "chip", q);
      c.onclick = () => ask(q);
      chips.append(c);
    });
    after.append(chips);
  }
}

function flashLabel(b, label) {
  const old = b.textContent;
  b.textContent = label;
  setTimeout(() => (b.textContent = old), 1200);
}

// ---------- sources side panel ----------
function openSources(m, highlight) {
  sourcesList.innerHTML = "";
  m.sources.forEach((s, i) => {
    const card = el("div", "src-card" + (i === highlight ? " on" : ""));
    const top = el("div", "src-top");
    top.append(el("b", "", `[${i + 1}] ${s.title}`));
    const meta = el("div", "src-meta");
    // relevance on a smooth 0-99% scale: the raw search score can be above 1 (words + meaning + trusted-source bonus)
    const relevance = Math.min(99, Math.round(100 * (1 - Math.exp(-s.score))));
    meta.append(el("span", "tag", s.source), el("span", "", `relevance ${relevance}%`));
    // short preview (2 lines); a click shows the full sentence and opens the original source in a new tab
    card.append(top, meta, el("div", "src-text", s.text));
    card.append(el("div", "src-hint", s.url ? "Tap to read in full and open the source ↗" : "Tap to read in full (our own fact sheet)"));
    if (s.url) {
      const a = el("a", "src-link", "Open source ↗");
      a.href = s.url; a.target = "_blank"; a.rel = "noopener";
      card.append(a);
    }
    card.onclick = (e) => {
      if (e.target.tagName === "A") return;          // the link itself opens the source on its own
      const opening = !card.classList.contains("open");
      card.classList.toggle("open");
      if (opening && s.url) window.open(s.url, "_blank", "noopener");
    };
    sourcesList.append(card);
  });
  panel.classList.add("open");
}
document.getElementById("sources-close").onclick = () => panel.classList.remove("open");

// ---------- buttons ----------
function speak(text) {
  if (!("speechSynthesis" in window)) return;
  speechSynthesis.cancel();
  const u = new SpeechSynthesisUtterance(text.replace(/[\u{1F300}-\u{1FAFF}]/gu, ""));
  u.rate = 1;
  speechSynthesis.speak(u);
}

async function feedback(m, value, b, other) {
  const newValue = b.classList.contains("on") ? 0 : value;     // click again = undo
  await post("/api/feedback", { message_id: m.id, value: newValue });
  b.classList.toggle("on", newValue !== 0);
  other.classList.remove("on");
  if (newValue === 1) hearts(b);
}

async function saveNote(m, pin) {
  const r = await post("/api/notes", { message_id: m.id });
  if (r.ok) {
    pin.textContent = `📌 Saved to ${r.pet}'s notes`;
    pin.classList.add("saved", "bounce");
    pin.disabled = true;
  }
}

function hearts(anchor) {
  if (reduceMotion) return;
  const box = anchor.getBoundingClientRect();
  for (let i = 0; i < 6; i++) {
    const h = el("span", "heart", "💕");
    h.style.left = box.left + box.width / 2 + (Math.random() * 60 - 30) + "px";
    h.style.top = box.top + "px";
    h.style.animationDelay = i * 70 + "ms";
    document.body.append(h);
    setTimeout(() => h.remove(), 1400);
  }
}

async function post(url, body) {
  const res = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  return res.json();
}

// ---------- asking ----------
// /api/ask answers as a stream: one JSON line per step, then a last line with the answer.
// We read the reply piece by piece, cut it at each new line, and pass every step to onStep.
async function askStream(body, onStep) {
  const res = await fetch("/api/ask", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  if (!res.ok) return res.json();                    // e.g. empty question -> {"error": ...}
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "", final = null;
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let nl;
    while ((nl = buffer.indexOf("\n")) >= 0) {
      const line = buffer.slice(0, nl).trim();
      buffer = buffer.slice(nl + 1);
      if (!line) continue;
      const msg = JSON.parse(line);
      if (msg.step) onStep({ label: msg.step, detail: msg.detail }); else final = msg;
    }
  }
  return final || { error: "Sorry, the answer was cut off. Please try again." };
}

async function ask(question, skip = 0) {
  question = question.trim();
  if (!question) return;
  empty.classList.add("hidden");
  if (!skip) addMine(question);
  const thinking = addThinking();
  sendBtn.disabled = true;
  try {
    const r = await askStream({ question, chat_id: B.chatId, skip }, thinking.step);
    thinking.remove();
    if (r.error) { addBoop({ text: r.error, mood: "confused", sources: [] }, false); return; }
    if (!B.chatId) {                                  // first question: this is now a saved chat
      B.chatId = r.chat_id;
      history.replaceState(null, "", "/chat/" + r.chat_id);
      addToHistory(r.chat_id, question);
    }
    addBoop(r.message, true);
  } catch (err) {
    thinking.remove();
    addBoop({ text: "Sorry, I couldn't reach the server. Is it still running?", mood: "confused", sources: [] }, false);
  } finally {
    sendBtn.disabled = false;
  }
}

function addToHistory(id, title) {
  const nav = document.getElementById("history");
  const a = el("a", "side-item on", title.length > 40 ? title.slice(0, 38) + "…" : title);
  a.href = "/chat/" + id;
  a.dataset.title = title.toLowerCase();
  a.dataset.id = id;
  const del = el("button", "del", "✕");
  del.type = "button"; del.title = "Delete chat";
  a.append(del);
  let cap = nav.querySelector(".side-cap");
  if (!cap || cap.textContent !== "Today") {
    nav.querySelector(".small")?.remove();
    cap = el("div", "side-cap", "Today");
    nav.prepend(cap);
  }
  cap.after(a);
}

form.addEventListener("submit", (e) => {
  e.preventDefault();
  if (sendBtn.disabled) return;
  const q = input.value;
  input.value = "";
  input.style.height = "auto";
  ask(q);
});

// The message box grows with the text; Enter sends, Shift+Enter = new line
input.addEventListener("input", () => {
  input.style.height = "auto";
  input.style.height = Math.min(input.scrollHeight, 140) + "px";
});
input.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); form.requestSubmit(); }
});

// Starter questions are sent straight away
document.querySelectorAll(".starter").forEach((b) => b.addEventListener("click", () => ask(b.textContent)));

// ---------- 🎤 voice input (the browser turns speech into text: works in Chrome, Edge and Safari) ----------
// Every problem is shown in the input box, so the user knows why it didn't work instead of nothing happening.
const Speech = window.SpeechRecognition || window.webkitSpeechRecognition;
const mic = document.getElementById("mic");
const placeholder = input.placeholder;
const tell = (msg) => {                       // show a short message in the input box for a few seconds
  input.value = "";
  input.placeholder = msg;
  setTimeout(() => { input.placeholder = placeholder; }, 6000);
};
mic.classList.remove("hidden");
if (!Speech) {
  // e.g. Firefox: it has no speech recognition built in
  mic.onclick = () => tell("Voice input isn't supported in this browser. Please use Chrome or Edge.");
} else {
  const rec = new Speech();
  rec.lang = "en-US";
  rec.interimResults = true;
  rec.onresult = (e) => { input.value = Array.from(e.results).map((r) => r[0].transcript).join(""); };
  rec.onend = () => {
    mic.classList.remove("listening");
    if (input.placeholder.startsWith("Listening")) input.placeholder = placeholder;
  };
  rec.onerror = (e) => {
    mic.classList.remove("listening");
    const why = {
      "not-allowed": "Microphone is blocked. Allow it in the address bar (🔒 → Microphone → Allow), then try again.",
      "service-not-allowed": "Microphone is blocked. Allow it in the address bar (🔒 → Microphone → Allow), then try again.",
      "no-speech": "I didn't hear anything. Tap 🎤 and speak a bit louder.",
      "audio-capture": "No microphone found. Check that one is connected.",
      "network": "Voice input needs the internet (the browser's speech service). Please check your connection.",
    };
    tell(why[e.error] || `Voice input stopped (${e.error}). Please type your question.`);
  };
  mic.onclick = () => {
    if (mic.classList.contains("listening")) { rec.stop(); return; }
    mic.classList.add("listening");
    input.placeholder = "Listening… speak now";
    try { rec.start(); } catch (err) { mic.classList.remove("listening"); tell("Voice input couldn't start. Please try again."); }
  };
}

// ---------- an old chat: show its saved messages ----------
B.messages.forEach((m) => (m.role === "user" ? addMine(m.text) : addBoop(m, false)));
