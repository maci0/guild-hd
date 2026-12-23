const $ = selector => document.querySelector(selector);
const groups = {
  all: ["All artwork", "M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z"],
  still: ["Rendered scenes", "M3 5h18v14H3z M3 16l5-5 4 4 3-3 6 5 M16 9h.01"],
  motion: ["Animated fires", "M12 2c1 5-9 9-7 15a7.5 7.5 0 0 0 14-1c1-3-1-6-2-8l-2 5C16 7 13 4 12 2Z M12 14q-5 7 0 7t0-7Z"],
  heraldry: ["Banners & city arms", "M3 3h18v8c0 6-5 9-9 11-4-2-9-5-9-11ZM12 3v18M3 10h18"],
  goods: ["Goods & furnishings", "M3 9h18v11H3zM3 9l4-5h10l4 5m-11 0v4h4V9"],
  insignia: ["Emblems", "M4 3h16v10l-8 8-8-8zM9 9l3 4 3-4"],
  cards: ["Cards & books", "M5 2h14v20H5zM9 12l3-5 3 5-3 5z"],
  controls: ["Interface", "M3 4h18v16H3zM3 9h18M9 9v11"],
  frames: ["Animation frames", "M3 4h18v16H3zM10 8l6 4-6 4z"],
  marks: ["Project marks", "M12 2l9 4v7l-9 9-9-9V6z"],
  room: ["Interiors", "M3 20h18M5 20V9a7 7 0 0 1 14 0v11M9 20V9a3 3 0 0 1 6 0v11m-3-6h1"],
  building: ["Architecture", "M4 21V7H2V3h4v2h4V3h4v2h4V3h4v4h-2v14z M9 21v-5a3 3 0 0 1 6 0v5M8 9h1m6 0h1"],
  workshop: ["Workshop", "m4 18 10-10 2 2-10 10q-3 1-2-2Z M10 5l4-3 7 7-3 4z"],
  garden: ["Outdoors", "M4 20 16 8 M8 16C-1 7 13 5 20 4c0 11-1 17-12 12Z"],
  vessel: ["Objects", "M9 3h6v2h-1v5q9 7 2 11H8Q1 17 10 10V5H9zM7 15h10"],
  desk: ["Study & trade", "M12 6q-5-4-10-2v14q6-2 10 2 5-4 10-2V4q-6-2-10 2v14"],
  figures: ["Figures", "M12 3a4 4 0 1 1 0 8 4 4 0 0 1 0-8ZM4 21v-2q0-6 8-6t8 6v2Z"],
  textiles: ["Textiles", "m8 3-6 4 2 5 3-2v11h10V10l3 2 2-5-6-4c0 5-8 5-8 0Z"],
};
const notes = {
  3001: "A bench by a leaded window on a winter morning, about 1400. Every object is modelled. The light comes from two windows, a candle and the fire. Wood, leather and plaster use public-domain texture photographs from Poly Haven.",
  2107: "The griffin’s feathers and claws are painted on a curved shield. The casting gives the rim its depth.",
  2109: "Berlin’s bear stands below a pair of eagles. Look for the mounted version to see the gilded border and garnet studs.",
  2117: "This interpretation uses an N on the red band. The historical device is uncertain.",
  21: "The library is an open cutaway. Switch to the rear view to see the timber frame behind the shelves.",
  117: "A square hole passes through the heel of the anvil. Two hoops bind the wooden block underneath.",
  353: "A hand crank turns the abrasive stone above a shallow trough. The side view shows the wheel and its axle.",
  139: "Two independent screws run through the jaws of the clamp. Both threads are modelled in relief.",
  137: "The plane has a separate blade and cheeks. Two pins fasten it to the display board.",
  519: "Crossed rawhide straps bind the bone head to the handle.",
  307: "A copper tube links the heated still to a glass receiver. Play the loop to see the fire beneath the vessel.",
  119: "The forge glows as the coals brighten and fade in a two-second cycle.",
};
const picks = [3001, 21, 307, 218];
const sequence = [3001,117,2107,238,16,5,353,678,118,119,24,139,218,307,21,166,86,17,619,137,276,349,217,618,519,4,214,135,620,156,40,116,247,170,587];
const angles = {front:"Front", side:"Side", back:"Back", loop:"Animation"};
const viewer = $("#viewer");
const search = $("#q");
const pageSize = 24;
const code = item => String(item.id).padStart(3, "0");
const file = (item, view) => item.group==="marks" ? "vectors/"+item.id+".svg" : "art/" + item.id + "-" + view + ".webp";
const url = () => new URLSearchParams(location.search);
function link(changes) {
  const params = url();
  for (const [key, value] of Object.entries(changes)) {
    if (value) params.set(key, value);
    else params.delete(key);
  }
  return params.size ? "?" + params : "./";
}
function go(changes, replace = false, state = null) {
  history[replace ? "replaceState" : "pushState"](state, "", link(changes));
  show();
}
function button(label, click, disabled = false) {
  const b = document.createElement("button");
  b.textContent = label;
  b.disabled = disabled;
  b.onclick = click;
  return b;
}
const data = await fetch("art.json").then(response => {
  if (!response.ok) throw Error(response.status);
  return response.json();
}).catch(() => {
  $("#count").textContent = "The catalogue could not load. Please reload the page.";
  return [];
});
const byId = new Map(data.map(item => [item.id, item]));
const belongs = (item, key) => key === "all" || item.group === key || (key === "motion" && item.sizes.loop);
const priority = new Map(sequence.map((id, i) => [id, i]));
const rank = item => priority.get(item.id) ?? 1000 + item.id;
const sorters = {
  curated: (a, b) => rank(a) - rank(b),
  name: (a, b) => a.name.localeCompare(b.name, "en"),
  id: (a, b) => a.id - b.id,
  faces: (a, b) => b.faces - a.faces,
};
let filtered = [], current, lastList, page, group, copyTimer;
for (const [key, [name, shape]] of Object.entries(groups)) {
  const count = data.filter(item => belongs(item, key)).length;
  const a = document.createElement("a");
  a.href = key === "all" ? "./" : "?group=" + key;
  a.dataset.group = key;
  a.innerHTML = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="'+shape+'"/></svg>'+name+'<small>'+count+'</small>';
  $("#categories").append(a);
  $("#collection").add(new Option(name + " (" + count + ")", key));
}
function card(item, featured = false) {
  const li = document.createElement("li");
  li.classList.toggle("scene",item.group==="still");
  const a = document.createElement("a");
  a.className = "work";
  const target = {art:item.id,view:group==="motion" ? "loop" : null};
  a.href = link(target);
  a.onclick = event => {
    if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    a.focus({preventScroll:true});
    go(target, false, {inside:true});
  };
  a.innerHTML = '<span class="plate"><img alt=""></span><span class="info"><b></b><small></small></span>';
  const image = a.querySelector("img");
  image.loading = featured ? "eager" : "lazy";
  image.src = file(item, featured ? "front" : "thumb");
  if (item.sizes.loop) image.insertAdjacentHTML("afterend",'<span class="play">▶ &nbsp;Loop</span>');
  a.querySelector("b").textContent = item.name;
  a.querySelector("small").innerHTML = groups[item.group][0]+'<span class="num">#'+code(item)+'</span>';
  li.append(a);
  return li;
}
function pageTo(n) {
  go({page:n === 1 ? null : n});
  $("#category").focus({preventScroll:true});
  $("#library").scrollIntoView();
}
function list(params) {
  const q = (params.get("q") || "").trim().toLowerCase();
  const order = Object.hasOwn(sorters,params.get("order")) ? params.get("order") : "curated";
  group = Object.hasOwn(groups,params.get("group")) ? params.get("group") : "all";
  if (search.value.trim().toLowerCase() !== q) search.value = params.get("q") || "";
  $("#order").value = order;
  $("#collection").value = group;
  for (const a of $("#categories").children) {
    if (a.dataset.group === group) a.setAttribute("aria-current","page");
    else a.removeAttribute("aria-current");
  }
  filtered = data.filter(item => belongs(item,group) && q.split(/\s+/).every(word =>
    /^#?\d+$/.test(word) ? item.id === Number(word.replace("#","")) :
    [item.name,groups[item.group][0],item.ref,item.label].join(" ").toLowerCase().replaceAll("_"," ").includes(word.replaceAll("_"," "))
  )).sort(sorters[order]);
  const pages = Math.max(1,Math.ceil(filtered.length / pageSize));
  page = Math.min(pages,Math.max(1,parseInt(params.get("page"),10) || 1));
  const start = (page - 1) * pageSize;
  const items = filtered.slice(start,start + pageSize);
  const home = group === "all" && !q && page === 1 && order === "curated";
  $("#highlights").hidden = !home;
  $("#intro").hidden = !home;
  $("#total").textContent = data.length;
  $("#featured").replaceChildren(...(home ? picks.filter(id => byId.has(id)).map(id => card(byId.get(id),true)) : []));
  $("#category").textContent = q ? "Search results" : groups[group][0];
  $("#count").textContent = items.length ? (start+1)+"–"+(start+items.length)+" of "+filtered.length+" works" : "0 works";
  $("#empty").hidden = Boolean(items.length);
  $("#grid").replaceChildren(...items.map(item => card(item)));
  for (const node of [$("#pager"),$("#more")]) {
    node.hidden = pages <= 1;
    node.replaceChildren(button("Previous",() => pageTo(page-1), page === 1),
      page+" / "+pages,button("Next",() => pageTo(page+1), page === pages));
  }
}
function closeViewer() {
  if (history.state?.inside) history.back();
  else go({art:null,view:null},true);
}
function step(direction) {
  const index = filtered.indexOf(current);
  if (index < 0 || filtered.length < 2) return;
  const next = filtered[(index+direction+filtered.length)%filtered.length];
  const angle = url().get("view");
  go({art:next.id,view:Object.hasOwn(next.sizes,angle) ? angle : null},true,history.state);
}
function display(item, view) {
  current = item;
  const [width,height] = item.sizes[view];
  const src = file(item,view);
  $("#sub").textContent = groups[item.group][0]+" · #"+code(item);
  $("#title").textContent = item.name;
  $("#caption").hidden = !notes[item.id];
  $("#caption").textContent = notes[item.id] || "";
  $("#size").textContent = width+" × "+height+" px · " + (view==="loop" ? "48 frames · 24 fps" : item.faces ? item.faces.toLocaleString("en-US")+" faces" : item.group==="marks" ? "Vector drawing" : item.full ? "Path-traced still" : "Interface art");
  $("#reference").hidden = !item.ref;
  if (item.ref) {
    const slot=String(item.slot).padStart(5,"0");
    const link=$("#reference a");
    link.href="status.html?filter=all&q="+slot+"#slots";
    link.textContent="Slot "+slot+(item.label ? " · "+item.label.replaceAll("_"," ") : "")+" ↗";
    $("#reference code").textContent=item.ref;
  }
  $("#picture").src = src;
  $("#picture").alt = item.name+" · "+angles[view];
  $("#views").hidden = Object.keys(item.sizes).length < 2;
  $("#vector").hidden = !item.vector && !item.full;
  $("#vector").href = item.full ? file(item,"full") : "vectors/"+item.id+".svg";
  $("#vector").textContent = item.full ? "Download "+item.full.join(" × ") : "Download SVG";
  $("#save").hidden = item.group==="marks";
  $("#save").href = src;
  $("#save").download = "guild-"+code(item)+"-"+view+".webp";
  $("#copy").textContent = "Copy link";
  $(".viewport").scrollTo(0,0);
  const zoom = $("#zoom");
  zoom.classList.remove("large");
  $("#picture").style.setProperty("--zoom-width",Math.max(720,width)+"px");
  zoom.setAttribute("aria-label","Zoom in");
  zoom.onclick = () => {
    const large = zoom.classList.toggle("large");
    zoom.setAttribute("aria-label",large ? "Zoom out" : "Zoom in");
    const frame = $(".viewport");
    frame.scrollTo((frame.scrollWidth-frame.clientWidth)/2,(frame.scrollHeight-frame.clientHeight)/2);
  };
  $("#views").replaceChildren(...Object.keys(item.sizes).map(key => {
    const b = button(angles[key],() => {
      go({view:key==="front" ? null : key},true,history.state);
      $("#views [aria-pressed=true]").focus({preventScroll:true});
    });
    b.setAttribute("aria-pressed",String(view === key));
    return b;
  }));
  $("#previous").disabled = $("#next").disabled = filtered.length<2 || !filtered.includes(item);
  if (!viewer.open) viewer.showModal();
}
function show() {
  const p = url();
  const state = link({view:null,art:null});
  if (lastList !== state) {
    list(p);
    lastList = state;
  }
  const item = byId.get(Number(p.get("art")));
  document.title = (item ? item.name+" · " : "")+"The Guild HD · Art Gallery";
  if (item) {
    const view = p.get("view");
    display(item,Object.hasOwn(item.sizes,view) ? view : "front");
  } else if (viewer.open) {
    viewer.close();
    $("#picture").src = "mark.svg";
  }
}
viewer.oncancel = event => {event.preventDefault();closeViewer();};
viewer.onclick = event => {if (event.target === viewer) closeViewer();};
$("#close").onclick = closeViewer;
$("#previous").onclick = () => step(-1);
$("#next").onclick = () => step(1);
$("#copy").onclick = async () => {
  try {
    await navigator.clipboard.writeText(location.href);
    $("#copy").textContent = "Copied";
    clearTimeout(copyTimer);
    copyTimer = setTimeout(() => {$("#copy").textContent="Copy link";},1800);
  } catch {window.prompt("Copy this address",location.href);}
};
search.oninput = () => {
  go({q:search.value.trim(),page:null},true);
  window.scrollTo(0,0);
};
$("#collection").onchange = e => {
  go({page:null,q:null,group:e.target.value==="all" ? null : e.target.value});
  window.scrollTo(0,0);
};
$("#order").onchange = e => go({page:null,order:e.target.value==="curated" ? null : e.target.value});
window.addEventListener("popstate",show);
document.addEventListener("keydown",event => {
  if (event.altKey || event.metaKey || event.ctrlKey) return;
  if (viewer.open) {
    if ($("#zoom").classList.contains("large")) return;
    if (event.key==="ArrowLeft") step(-1);
    if (event.key==="ArrowRight") step(1);
  } else if (event.key==="/" && document.activeElement!==search) {
    event.preventDefault();
    search.focus();
    search.select();
  }
});
if (data.length) show();
