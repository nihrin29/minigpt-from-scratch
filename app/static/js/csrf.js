// CSRF protection: every POST to Boop must carry the secret token from this page's <meta> tag.
// Another website can make your browser send a request to Boop, but it cannot read this token,
// so the server rejects its request (server.py, check_csrf).
(() => {
  const token = document.querySelector('meta[name="csrf-token"]').content;

  // 1. Forms: add a hidden csrf_token field to every POST form on the page
  const addField = (form) => {
    if ((form.method || "").toLowerCase() === "post" && !form.querySelector('input[name="csrf_token"]')) {
      const input = document.createElement("input");
      input.type = "hidden";
      input.name = "csrf_token";
      input.value = token;
      form.appendChild(input);
    }
  };
  document.addEventListener("DOMContentLoaded", () => document.querySelectorAll("form").forEach(addField));
  document.addEventListener("submit", (e) => addField(e.target), true);

  // 2. fetch(): send the token as a header, but only to Boop itself (never to other sites like the map service)
  const originalFetch = window.fetch;
  window.fetch = (url, options = {}) => {
    const target = new URL(typeof url === "string" ? url : url.url, location.href);
    if (target.origin === location.origin) {
      options.headers = new Headers(options.headers || {});
      options.headers.set("X-CSRFToken", token);
    }
    return originalFetch(url, options);
  };
})();
