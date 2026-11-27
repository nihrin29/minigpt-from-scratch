// The chat screen. The flow for one question:
//   1. show my message + a "thinking" Boop
//   2. send the question to the server: POST /api/ask  (server -> search + my GPT -> answer)
//   3. replace the thinking Boop with the answer: mood face, safety badge, text appearing word by word,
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

// ---------- Boop thinking ----------
function addThinking() {
  const row = el("div", "msg boop thinking");
  const head = el("div", "who");
  head.append(face("thinking"), el("b", "", "Boop"));
  row.append(head, el("div", "small", "Boop is sniffing through the books… 🐾"));
  thread.append(row);
  scrollDown();
  return row;
}

// ---------- Boop's answer ----------
function addBoop(m, animate) {
  const row = el("div", "msg boop");
  const head = el("div", "who");
  head.append(face(m.mood), el("b", "", "Boop"));
  row.append(head);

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

  // [1] marker: which source the answer came from
  const marker = () => {
    if (m.used === null || m.used === undefined || !m.sources.length) return null;
    const b = el("button", "mark", `[${m.used + 1}]`);
    b.title = "Show this source";
    b.onclick = () => openSources(m, m.used);
    return b;
  };

  const finish = () => {
    const mk = marker();
    if (mk) text.append(" ", mk);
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
    meta.append(el("span", "tag", s.source), el("span", "", `match ${Math.round(s.score * 100)}%`));
    card.append(top, meta, el("div", "src-text", s.text));
    if (s.url) {
      const a = el("a", "", "Open source ↗");
      a.href = s.url; a.target = "_blank"; a.rel = "noopener";
      card.append(a);
    }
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
async function ask(question, skip = 0) {
  question = question.trim();
  if (!question) return;
  empty.classList.add("hidden");
  if (!skip) addMine(question);
  const thinking = addThinking();
  sendBtn.disabled = true;
  try {
    const r = await post("/api/ask", { question, chat_id: B.chatId, skip });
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

// ---------- 🎤 voice input (Chrome / Edge only: the browser turns speech into text) ----------
const Speech = window.SpeechRecognition || window.webkitSpeechRecognition;
if (Speech) {
  const mic = document.getElementById("mic");
  mic.classList.remove("hidden");
  const rec = new Speech();
  rec.lang = "en-US";
  rec.interimResults = true;
  rec.onresult = (e) => { input.value = Array.from(e.results).map((r) => r[0].transcript).join(""); };
  rec.onend = () => mic.classList.remove("listening");
  mic.onclick = () => {
    if (mic.classList.contains("listening")) { rec.stop(); return; }
    mic.classList.add("listening");
    rec.start();
  };
}

// ---------- an old chat: show its saved messages ----------
B.messages.forEach((m) => (m.role === "user" ? addMine(m.text) : addBoop(m, false)));
