// The app frame: phone menu (☰) and searching the chat history in the sidebar.

const side = document.getElementById("side");
const scrim = document.getElementById("scrim");
const openMenu = () => { side.classList.add("open"); scrim.classList.add("open"); };
const closeMenu = () => { side.classList.remove("open"); scrim.classList.remove("open"); };
document.getElementById("side-open")?.addEventListener("click", openMenu);
document.getElementById("side-close")?.addEventListener("click", closeMenu);
scrim?.addEventListener("click", closeMenu);

// Search chats: hide the history links whose title doesn't contain the typed words
document.getElementById("chat-search")?.addEventListener("input", (e) => {
  const q = e.target.value.trim().toLowerCase();
  document.querySelectorAll("#history .side-item").forEach((a) => {
    a.classList.toggle("hidden", q !== "" && !a.dataset.title.includes(q));
  });
});

// ✕ on a chat in the sidebar: delete it (asks first). If it's the open chat, go to a new chat.
document.getElementById("history")?.addEventListener("click", async (e) => {
  const del = e.target.closest(".del");
  if (!del) return;
  e.preventDefault();
  const link = del.closest(".side-item");
  if (!confirm("Delete this chat?")) return;
  await fetch(`/api/chats/${link.dataset.id}/delete`, { method: "POST" });
  if (link.classList.contains("on")) window.location = "/chat";
  else link.remove();
});

// Close the pet switcher menu when clicking somewhere else
document.addEventListener("click", (e) => {
  document.querySelectorAll("details.pet-switch[open]").forEach((d) => {
    if (!d.contains(e.target)) d.removeAttribute("open");
  });
});
