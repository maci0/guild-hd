const $ = selector => document.querySelector(selector);
const fmt = n => n.toLocaleString("en-US");
const report = await (await fetch("status.json")).json();
const {items,types,findings,methods,reasons,seconds,materials} = report;
const count = (list,state) => list.filter(item => item[1] === state).length;
const slots = list => list.filter(item => item[3]).length;
const rows = types.map((_,i) => items.filter(row => row[0]===i));
const names = {ready:"Ready",kept:"Kept",missing:"Missing output",absent:"Missing source",review:"Review"};
const family = $("#family");
const type = $("#kind");
const filter = $("#filter");
const query = $("#find");
const params = new URLSearchParams(location.search);
let page = Math.max(1,parseInt(params.get("page"),10)||1);
$("#snapshot").textContent = "Local build · "+report.date;
const stats=[
  ["Local files",items.length-count(items,"absent"),"all"],
  ["Need review",count(items,"review"),"review"],
  ["Missing sources",count(items,"absent"),"absent"],
  ["Missing outputs",count(items,"missing"),"missing"],
  ["Placeholders",slots(items),"gap"],
];
for(const [label,value,state] of stats){
  const a=document.createElement("a");
  a.href="?filter="+state+"#slots";
  a.innerHTML="<b>"+fmt(value)+"</b>"+label;
  $("#stats").append(a);
}
for(const key of ["2D","3D","Font","Audio","Video","Data"])family.add(new Option(key,key));
for(const [index,[label]] of types.entries())type.add(new Option(label,String(index)));
function row(label,list,key){
  const tr=document.createElement("tr");
  const th=document.createElement("th");
  const shown=key!==null ? document.createElement("a") : document.createElement("span");
  if(key!==null)shown.href="?type="+key+"&filter=all#slots";
  shown.textContent=label;
  th.append(shown);
  tr.append(th);
  const values=[list.length,count(list,"ready"),count(list,"review"),count(list,"kept"),count(list,"absent")+count(list,"missing"),slots(list)];
  for(const [i,n] of values.entries()){
    const td=document.createElement("td");
    td.textContent=fmt(n);
    if(n && i)td.className=["","ready","review","kept","absent","gap"][i];
    tr.append(td);
  }
  return tr;
}
function totals(){
  const selected=types.map((_,i)=>i).filter(i=>family.value==="" || types[i][1]===family.value);
  const subset=selected.flatMap(i=>rows[i]);
  $("tbody").replaceChildren(...selected.map(i=>row(types[i][0],rows[i],i)));
  $("tfoot").replaceChildren(row("Total",subset,null));
  $("#summary").textContent="Total includes "+fmt(count(subset,"absent"))+" missing source references. Placeholders overlap the other columns. They count entries without an independent public replacement.";
}
family.onchange=totals;
totals();
const duration=k => Math.floor(seconds[k]/60)+" min "+seconds[k]%60+" s";
const sections=[
 ["2D artwork",fmt(methods.blender)+" Blender images and "+fmt(methods.texture)+" texture masters. The inventory includes 683 item cells for 641 designs, 15 coins and 142 reserved or marker cells. The other raster slots include 38 colour maps used as data."],
 ["Gothic fonts","6 regular and 6 gold editions, each with 390 characters including 45 inline symbols. The "+fmt(rows[5].length)+" original slots include "+methods.outline+" drawn glyphs, "+methods.blank+" blanks and "+methods.marker+" edge markers. The new letterforms and spacing are interpretations."],
 ["Models & materials",fmt(rows[7].length)+" HD and Ultra models. "+materials[0]+" static substitutions on "+materials[2]+" models cover "+materials[1]+" missing texture names. One coin stack uses its own embedded images. Costume changes and in-game loading still need testing."],
 ["Animation",fmt(count(rows[8],"ready"))+" motion previews have a mesh and Blender scene. "+count(rows[8],"review")+" have vertex caches only. Timing and secondary tracks need in-game checks."],
 ["Audio","48 kHz, 24-bit FLAC · "+duration("speech")+" of speech, "+duration("effects")+" of effects and "+duration("music")+" of music. Another "+count(rows[10],"kept")+" effects retain full-band source audio."],
 ["Video",rows[12].length+" H.264 movies at 1280 × 960 with MP2 audio, totalling "+duration("video")+". The restored recordings and movies remain local."],
 ["Data & decoding",findings["Raw format awaiting a decoder"]+" scripts, forms and resource tables await decoders. "+findings["Unsupported group element"]+" of "+rows[13].length+" group files have unsupported elements. Decoded copies are included in the local file count."],
 ["How to read this report","Ready means the expected local files were found with no current flag. File checks use the catalogue, build reports, output presence and media headers. They do not certify visual quality or game compatibility."],
];
for(const [title,body] of sections){
  const article=document.createElement("article");
  article.innerHTML="<h3></h3><p></p>";
  article.firstChild.textContent=title;
  article.lastChild.textContent=body;
  $("#breakdown").append(article);
}
const more=document.createElement("details");
more.innerHTML="<summary>Review reasons · one file can have multiple flags</summary>";
for(const [reason,n] of Object.entries(findings).sort((a,b)=>b[1]-a[1])){
  const a=document.createElement("a");
  a.href="?filter=review&q="+encodeURIComponent(reason)+"#slots";
  a.textContent=reason+" · "+fmt(n);
  more.append(a);
}
$("#breakdown").after(more);
function setSelect(control,key){
  if([...control.options].some(o=>o.value===params.get(key)))control.value=params.get(key);
}
setSelect(type,"type");
setSelect(filter,"filter");
query.value=params.get("q")||"";
const normalize = text => text.toLowerCase().replaceAll("_"," ").trim();
const entries=items.map(([kind,state,reason,gap,number],i)=>{
  const [ref,label,art]=report.references[i];
  const filename=ref.split("/").pop();
  const title=(label || filename.replace(/\.[^.]+$/,"")).replaceAll("_"," ").trim() || filename;
  const object=types[kind][0]==="Inventory cells" ? "#"+String(number).padStart(3,"0") : "";
  const slot=String(i+1).padStart(5,"0");
  const search=normalize([ref,label,title,types[kind][0],reasons[reason],object,slot].join(" "));
  return {kind,state,reason:reasons[reason],gap,object,slot,ref,title,art,search};
});
function refresh(){
  const q=normalize(query.value);
  const terms=q.split(/\s+/);
  const bySlot=/^\d{5}$/.test(q);
  const found=entries.filter(r=>
    (!type.value || String(r.kind)===type.value) &&
    (filter.value==="gap" ? r.gap : filter.value==="all" || filter.value===r.state) &&
    (bySlot ? r.slot===q : terms.every(term=>/^#\d+$/.test(term)
      ? r.object==="#"+term.slice(1).padStart(3,"0")
      : r.search.includes(term)))
  );
  const pages=Math.max(1,Math.ceil(found.length/24));
  page=Math.min(page,pages);
  $("#placeholder-title").textContent=filter.value==="gap"?"Recreation placeholders":"Catalogue entries";
  const offset=(page-1)*24;
  $("#found").textContent=found.length ? fmt(offset+1)+"–"+fmt(Math.min(found.length,offset+24))+" of "+fmt(found.length) : "No matching entries";
  const controls=$("#pager");
  controls.hidden=pages===1;
  controls.replaceChildren();
  for(const n of [-1,1]){
    const b=document.createElement("button");
    b.textContent=n===-1?"Previous":"Next";
    b.disabled=page+n<1||page+n>pages;
    b.onclick=()=>{page+=n;refresh();$("#slots").scrollIntoView();};
    controls.append(b);
    if(n===-1)controls.append(page+" / "+pages);
  }
  $("#slots-list").replaceChildren(...found.slice(offset,offset+24).map(r=>{
    const li=document.createElement("li");
    li.className=r.gap?"placeholder":"";
    li.innerHTML='<div><a class="num"></a><span></span></div><b></b><small></small><code></code><p></p>';
    const link=li.querySelector(".num");
    link.textContent="Slot "+r.slot;
    link.href="?filter=all&q="+r.slot+"#slots";
    const state=li.querySelector("span:last-child");
    state.className=r.state;
    state.textContent=names[r.state];
    li.querySelector("b").textContent=r.title;
    li.querySelector("small").textContent=types[r.kind][0]+(r.object ? " · "+r.object : "");
    li.querySelector("code").textContent=r.ref;
    li.querySelector("p").textContent=r.reason+(r.gap && filter.value!=="gap"?" · Placeholder":"");
    if(r.art && !r.gap){
      const a=document.createElement("a");
      a.href="./?art="+r.art;
      a.textContent="View artwork →";
      li.append(a);
    }
    return li;
  }));
  const p=new URLSearchParams();
  if(type.value)p.set("type",type.value);
  if(filter.value!=="gap")p.set("filter",filter.value);
  if(q)p.set("q",query.value);
  if(page>1)p.set("page",page);
  history.replaceState(null,"",location.pathname+(p.size?"?"+p:"")+location.hash);
}
for(const node of [type,filter,query])node.oninput=()=>{page=1;refresh();};
$("#reset").onclick=()=>{page=1;type.value="";filter.value="gap";query.value="";refresh();};
refresh();
if(location.hash==="#slots")$("#slots").scrollIntoView();
