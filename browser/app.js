// Asset browser over reports/browser-index.json (scripts/browser_index.py); paths are relative to the project root.
const PAGE_SIZE = 200;
const FOLDER_DEPTH = 2;
const TEXT_BYTES = 256 * 1024; // data preview: text shown up to this many bytes
const HEX_BYTES = 1024; // data preview: hex dump length for binary files
const SNIFF_BYTES = 4096; // a NUL byte in this prefix marks a file as binary
const ZOOM_RATE = 0.0015; // wheel delta -> zoom exponent
const MAX_ZOOM = 64;
const MIRROR_QUIET_MS = 300; // ignore player events this long after mirroring into the players
const IMAGE_EXT = /\.(bmp|png|svg)$/i;
const AUDIO_EXT = /\.(wav|mp3|flac)$/i;
const ICONS = { model: "3D", sound: "♪", music: "♫", video: "▶", data: "{}", texture_missing: "missing" };

const $ = (id) => document.getElementById(id);
const url = (path) => "../" + path.split("/").map(encodeURIComponent).join("/");
const folderOf = (path) => path.split("/").slice(0, FOLDER_DEPTH).join("/");
const synced = () => $("sync").checked;

function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
}

let assets = [];
let shown = [];
let page = 0;

function fillSelect(select, values) {
  for (const v of [...new Set(values)].filter(Boolean).sort()) select.append(el("option", { value: v, textContent: v }));
}

function applyFilters() {
  const q = $("q").value.trim().toLowerCase();
  const [kind, action, status, folder] = ["kind", "action", "status", "folder"].map((id) => $(id).value);
  const hasHd = $("hasHd").checked;
  shown = assets.filter(
    (a) =>
      (!kind || a.k === kind) &&
      (!action || a.a === action) &&
      (!status || a.s === status) &&
      (!folder || folderOf(a.p) === folder) &&
      (!hasHd || Object.keys(a.out).length > 0) &&
      (!q || `${a.p} ${a.t} ${a.r}`.toLowerCase().includes(q)),
  );
  page = 0;
  render();
}

function thumb(a) {
  const img = (path) => el("img", { src: url(path), alt: "", loading: "lazy" });
  if (a.th) return img(a.th);
  if (a.o && IMAGE_EXT.test(a.o)) return img(a.o);
  const hd = a.out.HD || a.out.SVG;
  if (hd && IMAGE_EXT.test(hd)) return img(hd);
  return el("span", { className: "icon", textContent: ICONS[a.k] ?? "?" });
}

function render() {
  const pages = Math.max(1, Math.ceil(shown.length / PAGE_SIZE));
  $("count").textContent = `${shown.length} of ${assets.length} assets`;
  $("page").textContent = `page ${page + 1} / ${pages}`;
  $("prev").disabled = page === 0;
  $("next").disabled = page >= pages - 1;
  $("grid").replaceChildren(
    ...shown.slice(page * PAGE_SIZE, (page + 1) * PAGE_SIZE).map((a) => {
      const tags = [el("span", { className: "tag", textContent: a.a })];
      if (Object.keys(a.out).length) tags.push(el("span", { className: "tag hd", textContent: "HD" }));
      if (a.s) tags.push(el("span", { className: "tag", textContent: a.s }));
      const button = el("button", { type: "button" }, thumb(a), el("span", { className: "name", textContent: a.p }), ...tags);
      button.addEventListener("click", () => openDetail(a));
      return el("li", {}, button);
    }),
  );
  window.scrollTo(0, 0);
}

function link(path) {
  return el("a", { href: url(path), title: path, textContent: path.split("/").pop() });
}

// Image zoom/pan, in fractions of the frame width so images of any resolution show the same region.
const sharedView = { s: 1, x: 0, y: 0 };
let panFrames = [];

function drawPans() {
  for (const { frame, img, own } of panFrames) {
    const v = synced() ? sharedView : own;
    const w = frame.clientWidth;
    img.style.transform = `translate(${v.x * w}px, ${v.y * w}px) scale(${v.s})`;
  }
}

function pannable(img) {
  const frame = el("div", { className: "pan", title: "wheel: zoom, drag: pan, double-click: reset" }, img);
  const own = { s: 1, x: 0, y: 0 };
  const view = () => (synced() ? sharedView : own);
  panFrames.push({ frame, img, own });
  frame.addEventListener(
    "wheel",
    (e) => {
      e.preventDefault();
      const v = view();
      const r = frame.getBoundingClientRect();
      const cx = (e.clientX - r.left) / r.width;
      const cy = (e.clientY - r.top) / r.width;
      const s = Math.min(MAX_ZOOM, Math.max(1, v.s * Math.exp(-e.deltaY * ZOOM_RATE)));
      v.x = cx - ((cx - v.x) * s) / v.s;
      v.y = cy - ((cy - v.y) * s) / v.s;
      v.s = s;
      drawPans();
    },
    { passive: false },
  );
  frame.addEventListener("pointerdown", (e) => {
    frame.setPointerCapture(e.pointerId);
    let [px, py] = [e.clientX, e.clientY];
    const move = (m) => {
      const v = view();
      v.x += (m.clientX - px) / frame.clientWidth;
      v.y += (m.clientY - py) / frame.clientWidth;
      [px, py] = [m.clientX, m.clientY];
      drawPans();
    };
    frame.addEventListener("pointermove", move);
    frame.addEventListener("pointerup", () => frame.removeEventListener("pointermove", move), { once: true });
  });
  frame.addEventListener("dblclick", () => {
    Object.assign(view(), { s: 1, x: 0, y: 0 });
    drawPans();
  });
  return frame;
}

// 3D views: the viewer the user moves leads; the others copy its orbit, target and field of view.
function copyCamera(from, viewers) {
  const orbit = from.getCameraOrbit().toString();
  const target = from.getCameraTarget().toString();
  const fov = `${from.getFieldOfView()}deg`;
  for (const v of viewers) {
    if (v === from) continue;
    Object.assign(v, { cameraOrbit: orbit, cameraTarget: target, fieldOfView: fov });
    v.jumpCameraToGoal();
  }
}

function syncModels(viewers) {
  if (viewers.length < 2) return;
  for (const v of viewers) {
    v.toggleAttribute("auto-rotate", !synced());
  }
  Promise.all(viewers.map((v) => (v.loaded ? null : new Promise((ok) => v.addEventListener("load", ok, { once: true }))))).then(
    () => synced() && copyCamera(viewers[0], viewers),
  );
}

// Video: play, pause and seek mirror to the other players; followers are muted (same soundtrack).
function syncPlayback(players) {
  if (players.length < 2) return;
  let quietUntil = 0;
  const mirror = (leader, act) => {
    if (!synced() || performance.now() < quietUntil) return;
    quietUntil = performance.now() + MIRROR_QUIET_MS;
    for (const p of players) {
      if (p === leader) continue;
      p.muted = true;
      act(p, leader);
    }
  };
  for (const p of players) {
    p.addEventListener("play", () =>
      mirror(p, (o, l) => {
        o.currentTime = l.currentTime;
        o.play().catch((err) => console.warn("synced play refused:", err)); // autoplay policy can refuse
      }),
    );
    p.addEventListener("pause", () => mirror(p, (o) => o.pause()));
    p.addEventListener("seeked", () => mirror(p, (o, l) => (o.currentTime = l.currentTime)));
  }
}

async function readHead(path, limit) {
  const res = await fetch(url(path));
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  const total = Number(res.headers.get("content-length"));
  const reader = res.body.getReader();
  const bytes = new Uint8Array(limit);
  let n = 0;
  while (n < limit) {
    const { done, value } = await reader.read();
    if (done) break;
    const part = value.subarray(0, limit - n);
    bytes.set(part, n);
    n += part.length;
  }
  await reader.cancel();
  return { bytes: bytes.subarray(0, n), total };
}

function hexDump(bytes) {
  const rows = [];
  for (let i = 0; i < bytes.length; i += 16) {
    const row = [...bytes.subarray(i, i + 16)];
    const hex = row.map((b) => b.toString(16).padStart(2, "0")).join(" ").padEnd(47);
    const ascii = row.map((b) => (b >= 0x20 && b < 0x7f ? String.fromCharCode(b) : ".")).join("");
    rows.push(`${i.toString(16).padStart(8, "0")}  ${hex}  ${ascii}`);
  }
  return rows.join("\n");
}

function dataPreview(path) {
  const pre = el("pre", { className: "text", textContent: "loading…" });
  const label = document.createTextNode("original: ");
  const caption = el("figcaption", {}, label, link(path));
  readHead(path, TEXT_BYTES)
    .then(({ bytes, total }) => {
      const binary = bytes.subarray(0, SNIFF_BYTES).includes(0);
      const shownBytes = binary ? Math.min(HEX_BYTES, bytes.length) : bytes.length;
      pre.textContent = binary ? hexDump(bytes.subarray(0, HEX_BYTES)) : new TextDecoder("windows-1252").decode(bytes);
      const more = total > shownBytes ? `, first ${shownBytes} of ${total} bytes` : "";
      label.data = `original (${binary ? `binary, no decoder${more}` : `text${more}`}): `;
    })
    .catch((err) => {
      pre.textContent = `could not load: ${err.message}`;
    });
  return el("figure", { className: "wide" }, caption, pre);
}

function media(label, path, load = false) {
  // An 8K image can use 256 MiB decoded, and a building can reference dozens.
  if (!load && path.startsWith("hd/ultra/") && !path.endsWith(".svg")) {
    const button = el("button", { type: "button", textContent: "Load " + label });
    const figure = el("figure", {}, el("figcaption", {}, label + ": ", link(path)), button);
    button.onclick = () => {
      figure.replaceWith(media(label, path, true));
      if (path.endsWith(".glb")) syncModels([...$("detailBody").querySelectorAll("model-viewer")]);
      else drawPans();
    };
    return figure;
  }
  const src = url(path);
  let view;
  if (IMAGE_EXT.test(path)) view = pannable(el("img", { src, alt: label, draggable: false }));
  else if (/\.glb$/i.test(path)) {
    view = document.createElement("model-viewer");
    view.addEventListener("camera-change", (e) => {
      if (synced() && e.detail.source === "user-interaction") {
        copyCamera(view, $("detailBody").querySelectorAll("model-viewer"));
      }
    });
    view.setAttribute("src", src);
    view.setAttribute("alt", label);
    view.setAttribute("camera-controls", "");
    view.setAttribute("shadow-intensity", "1");
  } else if (AUDIO_EXT.test(path)) view = el("audio", { src, controls: true, preload: "none" });
  else if (/\.mp4$/i.test(path)) view = el("video", { src, controls: true, preload: "metadata" });
  else view = el("p", { className: "note", textContent: "no in-browser preview" });
  // Most original WAVs are IMA ADPCM, which browsers do not decode; their FLAC browser copy plays.
  if (view instanceof HTMLMediaElement) {
    view.addEventListener("error", () =>
      view.replaceWith(el("p", { className: "note", textContent: "browser cannot decode this file; use the link" })),
    );
  }
  const caption = el("figcaption", {}, `${label}: `, link(path));
  if (label === "Motion") {
    const play = el("button", { type: "button", textContent: "Play" });
    play.onclick = () => view.paused ? view.play() : view.pause();
    view.addEventListener("play", () => { play.textContent = "Pause"; });
    view.addEventListener("pause", () => { play.textContent = "Play"; });
    if (!matchMedia("(prefers-reduced-motion: reduce)").matches) view.setAttribute("autoplay", "");
    caption.append(" ", play);
  }
  return el("figure", {}, caption, view);
}

function openDetail(a) {
  const facts = [
    ["path", a.p],
    ["kind", a.k],
    ["action", a.a],
    ["tool", a.t],
    ["reason", a.r],
    ["status", a.s],
    ["size", a.w ? `${a.w} × ${a.h}` : ""],
    ["triangles", a.tris],
    ["sample rate", a.hz ? `${a.hz} Hz` : ""],
    ["duration", a.sec ? `${a.sec} s` : ""],
  ].filter(([, v]) => v); // drops "", 0, null: a zero size or count means not applicable
  Object.assign(sharedView, { s: 1, x: 0, y: 0 });
  panFrames = [];
  const figures = [];
  // Originals without a browser decoder: a model's .bgf (its decoded glb is in a.out), movies and ADPCM
  // WAVs (their "original, browser copy" is in a.out); other data files get a text or hex preview.
  if (a.o && a.k === "data" && !/\.glb$/i.test(a.o)) {
    if (!("Motion" in a.out)) figures.push(dataPreview(a.o));
  } else if (a.o && a.k !== "model" && !("original, browser copy" in a.out)) figures.push(media("original", a.o));
  for (const [label, path] of Object.entries(a.out)) {
    if (/\.(blend|npz)$/i.test(path)) facts.push([label, link(path)]);
    else figures.push(media(label, path));
  }
  $("detailBody").replaceChildren(
    el("h2", { textContent: a.p }),
    el("dl", {}, ...facts.flatMap(([k, v]) => [el("dt", { textContent: k }), el("dd", {}, v instanceof Node ? v : String(v))])),
    figures.length ? el("div", { className: "compare" }, ...figures) : el("p", { className: "note", textContent: "no previewable files" }),
  );
  syncModels([...$("detailBody").querySelectorAll("model-viewer")]);
  syncPlayback([...$("detailBody").querySelectorAll("video")]);
  $("detail").showModal();
}

function onSyncToggle() {
  const viewers = [...$("detailBody").querySelectorAll("model-viewer")];
  for (const v of viewers) v.toggleAttribute("auto-rotate", !synced());
  if (synced() && viewers.length > 1 && viewers.every((v) => v.loaded)) copyCamera(viewers[0], viewers);
  drawPans();
}

function openFonts(fonts) {
  const sample = "Europa 1400 · The Guild · ÄÖÜ äöü ß 0123456789";
  const symbols = String.fromCodePoint(...[17, 18, 19, 20, 91, 92, 93, 94, 95, 128, 146, 166].map(slot => 0xe000 + slot));
  const style = el("style", {
    textContent: fonts.map((f, i) => `@font-face { font-family: "gf${i}"; src: url("${url(f)}"); }`).join("\n"),
  });
  $("fontsBody").replaceChildren(
    style,
    el("h2", { textContent: "Gothic fonts" }),
    ...fonts.flatMap((f, i) => [
      el("p", {}, link(f)),
      el("p", { className: "sample", style: `font-family: "gf${i}"` },
        sample, el("br"), "Œuvre · Łódź · Šibenik · £ € §  ", el("span", { textContent: symbols, ariaLabel: "Coins, action points, arrows and tokens" })),
    ]),
  );
  $("fonts").showModal();
}

async function main() {
  const res = await fetch("../reports/browser-index.json");
  if (!res.ok) {
    $("count").textContent = `could not load ../reports/browser-index.json (${res.status}); run scripts/browser_index.py`;
    return;
  }
  const index = await res.json();
  assets = index.assets;
  fillSelect($("kind"), assets.map((a) => a.k));
  fillSelect($("action"), assets.map((a) => a.a));
  fillSelect($("status"), assets.map((a) => a.s));
  fillSelect($("folder"), assets.map((a) => folderOf(a.p)));
  $("filters").addEventListener("input", applyFilters);
  $("filters").addEventListener("submit", (e) => e.preventDefault());
  $("fontsBtn").addEventListener("click", () => openFonts(index.fonts));
  $("detail").addEventListener("close", () => {
    $("detailBody").replaceChildren();
    panFrames = [];
  });
  $("sync").addEventListener("change", onSyncToggle);
  $("prev").addEventListener("click", () => { page -= 1; render(); });
  $("next").addEventListener("click", () => { page += 1; render(); });
  applyFilters();
}

main();
