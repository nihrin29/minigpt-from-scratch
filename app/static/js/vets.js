// Find a vet. The flow:
//   1. Leaflet draws the map, using free map pictures (tiles) from OpenStreetMap
//   2. "Use my location" -> the browser asks permission -> our position (blue dot)
//   3. Ask OpenStreetMap's search service (Overpass) for places tagged "veterinary" within 20 km
//      (Dhaka has only a few vets on OpenStreetMap, so 5 km often found none)
//   4. Put an orange pin for each clinic, and list the 3 nearest with Call / Go buttons
// If location is refused, the map stays on Dhaka.

const DHAKA = [23.8103, 90.4125];
const RADIUS = 20000;                         // metres (20 km)
const map = L.map("map").setView(DHAKA, 13);
// Map pictures ("tiles") from CARTO, made from OpenStreetMap data. OpenStreetMap's own volunteer tile server
// blocked the deployed site ("Access blocked, 403"), so we use CARTO's free basemap for light, non-commercial use.
L.tileLayer("https://{s}.basemaps.cartocdn.com/rastertiles/voyager/{z}/{x}/{y}{r}.png", {
  maxZoom: 19,
  subdomains: "abcd",
  attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors &copy; <a href="https://carto.com/attributions">CARTO</a>',
}).addTo(map);

const pin = L.divIcon({ className: "vet-pin", html: "<span>🐾</span>", iconSize: [30, 30], iconAnchor: [15, 30], popupAnchor: [0, -28] });
const pins = L.layerGroup().addTo(map);
let me = null;
const status = document.getElementById("status");
const list = document.getElementById("vet-list");

// Distance between two points on Earth in km (haversine formula)
function km(a, b) {
  const R = 6371, rad = (d) => (d * Math.PI) / 180;
  const dLat = rad(b[0] - a[0]), dLon = rad(b[1] - a[1]);
  const h = Math.sin(dLat / 2) ** 2 + Math.cos(rad(a[0])) * Math.cos(rad(b[0])) * Math.sin(dLon / 2) ** 2;
  return 2 * R * Math.asin(Math.sqrt(h));
}

async function findVets(center) {
  list.innerHTML = '<div class="small empty-row">Boop is sniffing out vets nearby… 🐾</div>';
  const [lat, lon] = center;
  document.getElementById("gmaps").href = `https://www.google.com/maps/search/veterinary+clinic/@${lat},${lon},14z`;
  const query = `[out:json][timeout:25];(node["amenity"="veterinary"](around:${RADIUS},${lat},${lon});way["amenity"="veterinary"](around:${RADIUS},${lat},${lon}););out center tags;`;
  try {
    const data = await overpass(query);
    const vets = data.elements.map((e) => {
      const pos = e.type === "node" ? [e.lat, e.lon] : [e.center.lat, e.center.lon];
      const t = e.tags || {};
      return { pos, name: t.name || t["name:en"] || "Vet clinic", phone: t.phone || t["contact:phone"] || "", hours: t.opening_hours || "", dist: km(center, pos) };
    }).sort((a, b) => a.dist - b.dist);
    showVets(vets);
  } catch (err) {
    list.innerHTML = '<div class="small empty-row">Couldn\'t load clinics (no internet, or the map service is busy). Try "Open in Google Maps" below.</div>';
  }
}

// Overpass is a free public service and its servers are often busy or blocked on some networks.
// So we ask ALL of them at the same time and use the first one that answers (Promise.any).
const SERVERS = [
  "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
  "https://overpass-api.de/api/interpreter",
  "https://overpass.kumi.systems/api/interpreter",
];
const WAIT_MS = 20000; // stop waiting after 20 seconds, so the page never spins forever
async function overpass(query) {
  const stop = new AbortController();               // lets us cancel the slower requests
  const timer = setTimeout(() => stop.abort(), WAIT_MS);
  const tryServer = async (url) => {
    const res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/x-www-form-urlencoded" },
      body: "data=" + encodeURIComponent(query),
      signal: stop.signal,
    });
    if (!res.ok) throw new Error(url + " said " + res.status);   // busy (502) or refused (406)
    return res.json();
  };
  try {
    return await Promise.any(SERVERS.map(tryServer));            // first good answer wins
  } finally {
    clearTimeout(timer);
    stop.abort();                                                // cancel the others
  }
}

function showVets(vets) {
  pins.clearLayers();
  document.getElementById("count").textContent = `${vets.length} vet${vets.length === 1 ? "" : "s"} within 20 km`;
  vets.forEach((v) => L.marker(v.pos, { icon: pin }).bindPopup(`<b>${escapeHtml(v.name)}</b><br>${v.dist.toFixed(1)} km`).addTo(pins));
  if (!vets.length) {
    list.innerHTML = '<div class="small empty-row">No clinics listed here yet. Try "Open in Google Maps" below.</div>';
    return;
  }
  list.innerHTML = "";
  vets.slice(0, 3).forEach((v) => {
    const row = document.createElement("div");
    row.className = "row";
    const info = document.createElement("div");
    info.innerHTML = `<b></b><div class="small"></div>`;
    info.querySelector("b").textContent = v.name;
    info.querySelector(".small").textContent = `${v.dist.toFixed(1)} km` + (v.hours ? ` · Hours: ${v.hours}` : "");
    row.append(info);
    if (v.phone) {
      const call = document.createElement("a");
      call.className = "pill"; call.textContent = "📞 Call"; call.href = "tel:" + v.phone.split(";")[0].replace(/\s/g, "");
      row.append(call);
    }
    const go = document.createElement("a");
    go.className = "pill"; go.textContent = "➜ Go"; go.target = "_blank"; go.rel = "noopener";
    go.href = `https://www.google.com/maps/dir/?api=1&destination=${v.pos[0]},${v.pos[1]}`;
    row.append(go);
    row.addEventListener("mouseenter", () => map.panTo(v.pos));
    list.append(row);
  });
}

function escapeHtml(s) {
  return s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

document.getElementById("locate").onclick = () => {
  if (!navigator.geolocation) { status.textContent = "This browser can't share your location."; return; }
  status.textContent = "Finding you…";
  navigator.geolocation.getCurrentPosition((p) => {
    const here = [p.coords.latitude, p.coords.longitude];
    if (me) me.remove();
    me = L.circleMarker(here, { radius: 8, color: "#fff", weight: 3, fillColor: "#378ADD", fillOpacity: 1 }).addTo(map);
    map.setView(here, 14);
    status.textContent = "Showing vets near you.";
    findVets(here);
  }, () => {
    status.textContent = "Location not shared, so the map shows Dhaka. You can drag the map and tap \"Search this area\".";
  }, { enableHighAccuracy: true, timeout: 10000 });
};

document.getElementById("search-here").onclick = () => {
  const c = map.getCenter();
  findVets([c.lat, c.lng]);
};

findVets(DHAKA);
