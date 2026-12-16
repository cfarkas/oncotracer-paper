"""Offline, local before/after reader. The preview uses only the exported PDF pages."""

import json
from pathlib import Path
from layout import original_path, HERE, OUT, PAPER, PLAN, ORIGINAL_ART, pdf

root = HERE / "analysis/previews"
root.mkdir(exist_ok=True)
items = []
for k, v in json.loads(PLAN.read_text())["pages"].items():
    ref = v["reference"]
    for suffix, base in [("original", PAPER), ("edition", OUT)]:
        with pdf.open(original_path(ref) if suffix == "original" else base / ref) as doc:
            page = doc[0]
            zoom = 1500 / page.rect.width
            page.get_pixmap(matrix=pdf.Matrix(zoom, zoom)).save(root / f"{k}-{suffix}.png")
    items.append(
        dict(
            key=k,
            original_artwork=k in ORIGINAL_ART,
            path=ref,
            before=("baseline/" if k == "Graphical_Abstract" else "../") + ref,
            title=(
                "Graphical abstract"
                if k.startswith("Graph")
                else ("Figure " if k.startswith("Fig") else "Supplementary Figure ") + k[-1]
            ),
            panels=[p["stem"] for p in v["panels"]],
            legend=(OUT / ref).with_name(Path(ref).stem + "_legend.txt").read_text(),
        )
    )
page = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>OncoTracer | Figure proofs</title>
<style>
*{box-sizing:border-box}body{font:16px/1.5 system-ui,sans-serif;color:#132c39;margin:0}
header,main,footer{max-width:1800px;margin:auto;padding:0 2.5vw}
header{padding-top:1.3em}h1{font:600 1.75em Georgia,serif;margin:0 0 .4em}
a{color:#185582;text-decoration-thickness:1px;text-underline-offset:.15em}
nav{display:flex;flex-wrap:wrap;gap:.65em 1.25em;font-size:.89em}
section{position:sticky;top:0;background:white;border-bottom:1px solid #829298;padding:.8em 0;display:flex;align-items:center;gap:1em;flex-wrap:wrap}
select,button{padding:.34em;font:inherit;border:1px solid #99aeb2;color:inherit;background:white}
button{cursor:pointer}#pair{display:grid;grid-template-columns:1fr 1fr;gap:2vw}
img{width:100%;height:auto}h2{font-size:1em;border-bottom:1px solid #d6dfe4;padding-bottom:.4em}
article{max-width:92ch;padding:.8em 0 1em}
#panels a{margin:0 .5em}footer{padding-bottom:2em}
#pair.single{display:block}#pair.single>div:first-child{display:none}#pair.single>div:last-child{max-width:1500px;margin:auto}
@media(max-width:780px){#pair{display:block}}
</style>
<header><h1>OncoTracer figure proofs</h1><nav>
<a href="../dossiers/OncoTracer_Genome_Biology_review.pdf">Genome Biology</a>
<a href="../dossiers/OncoTracer_Genome_Research_review.pdf">Genome Research</a>
<a href="edition/dossiers/OncoTracer_supplementary_figures.pdf">Supplementary figures</a>
<a href="../dossiers/OncoTracer_Bioinformatics_review.pdf">Bioinformatics</a>
<a href="Eight_graphical_abstracts.pdf">Eight graphical abstracts</a>
<a href="catalog.csv">Reference articles</a></nav></header>
<main>
<section><select id="select" aria-label="Select figure"></select><button id="mode">Enlarge edition</button>
<a id="before">Original PDF</a><a id="after">Edition PDF</a><a id="file">Edition PNG</a></section>
<div id="pair"><div><h2>Original</h2><img id="left" alt="Original figure"></div>
<div><h2 id="editionTitle">Edition</h2><img id="right" alt="Edition figure"></div></div>
<article id="legend"></article></main>
<footer id="panels"></footer>
<script>
const items=DATA,el=id=>document.getElementById(id),menu=el('select');
items.forEach((r,i)=>menu.add(new Option(r.title+(r.original_artwork?' · original artwork':''),i)));
function update(){
 const r=items[menu.selectedIndex],src='analysis/previews/'+r.key;
 el('editionTitle').textContent=r.original_artwork?'Edition · original artwork restored':'Edition';
 el('before').href=r.before;el('after').href='edition/'+r.path;
 el('file').href=el('after').href.replace(/pdf$/,'png');
 el('left').src=src+'-original.png';el('right').src=src+'-edition.png';
 el('legend').textContent=r.legend;el('panels').textContent=r.panels.length?'Panel PDFs':'';
 for(const p of r.panels){
    let a=document.createElement('a');a.href='edition/'+r.key+'/subpanels/'+p+'.pdf';
    a.textContent=p.split('_').at(-1);el('panels').append(a)
 }
 window.scrollTo(0,0)
}
el('mode').onclick=()=>{el('mode').textContent=el('pair').classList.toggle('single')?'Compare versions':'Enlarge edition'};
menu.onchange=update;menu.selectedIndex=12;update()
</script></html>"""
(HERE / "compare.html").write_text(
    page.replace("DATA", json.dumps(items, ensure_ascii=False).replace("</", "<\\/"))
)
