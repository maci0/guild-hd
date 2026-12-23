const $ = selector => document.querySelector(selector);
const names = ["Manuscript I", "Menu I", "Manuscript II", "Menu II", "Narrow hand", "Menu III"];
const sample = $("#sample");
const chars = await (await fetch("type/chars.json")).json();
const selector = $("#face");
for (const [bank, name] of names.entries()) {
  for (const edition of ["", "-gold"]) {
    const title = name + (edition ? " · Gold" : " · Plain");
    const family = "hand-" + bank + edition;
    const file = "type/" + family + ".otf";
    const face = new FontFace(family,"url("+file+")");
    document.fonts.add(face);
    await face.load();
    selector.add(new Option(title, family));
    const card = document.createElement("article");
    card.innerHTML='<div><h2></h2><a download>Download OTF</a></div><p></p>';
    card.querySelector("a").href=file;
    card.querySelector("h2").textContent=title;
    card.querySelector("p").style.fontFamily=family;
    $("#hands").append(card);
  }
}
function update(){
  const text=sample.value || sample.defaultValue;
  for (const p of document.querySelectorAll("#hands p")) p.textContent=text;
  $("#points").textContent=$("#point").value+" px";
  $("#hands").style.fontSize=$("#point").value+"px";
}
function glyphs(){
  const query=$("#letter").value;
  const code=query.toUpperCase().replace(/^U\+/,"");
  const subset=$("#subset").value;
  const nodes=[];
  for(const cp of chars){
    const symbol=cp>=0xe000 && cp<=0xf8ff;
    const hex=cp.toString(16).toUpperCase().padStart(4,"0");
    const text=String.fromCodePoint(cp);
    if ((subset==="symbols"&&!symbol)||(subset==="text"&&symbol)) continue;
    if (query && (Array.from(query).length===1 ? text!==query : !hex.includes(code))) continue;
    const li=document.createElement("li");
    const span=document.createElement("span");
    span.style.fontFamily=selector.value;
    span.textContent=text;
    li.append(span,"U+"+hex);
    nodes.push(li);
  }
  $("#hits").textContent=nodes.length+" matching glyph"+(nodes.length===1?"":"s")+". Spaces have no ink.";
  $("#glyphs").replaceChildren(...nodes);
}
$("#point").oninput=sample.oninput=update;
selector.onchange=$("#subset").onchange=$("#letter").oninput=glyphs;
update();
glyphs();
