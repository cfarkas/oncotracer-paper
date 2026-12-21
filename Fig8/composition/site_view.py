"""Write an offline, controlled-access view of Figure 8D sites and supporting genomic profiles."""

import base64
import gzip
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from marker_cpg import OUT, inputs, sets
from genomic_context import display_samples

PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'">
<title>Figure 8D | CpG modification</title>
<style>
*{box-sizing:border-box}
body{margin:0 auto;padding:24px 3vw;max-width:1550px;font:15px/1.45 system-ui,sans-serif;color:#182833;font-variant-numeric:tabular-nums}
h1{font-size:clamp(23px,2.3vw,33px);margin:8px 0 4px;line-height:1.2}
header,.controls,.key,.caption,.move{display:flex;align-items:center;gap:10px 18px;flex-wrap:wrap}
header{justify-content:space-between;color:#186b70;font-weight:650;border-bottom:2px solid #16787b;padding-bottom:8px}
header span+span{font-weight:500;color:#795b3b}
p{margin:5px 0 16px;color:#475c68}
.controls{margin-bottom:12px}
label{display:grid;gap:4px;font-size:13px;color:#475c68;font-weight:600}
select,button{font:15px system-ui;color:#182833;padding:6px 9px;border:1px solid #a4b3bc;border-radius:4px;background:white}
button{cursor:pointer}
button:disabled{color:#9da9af;cursor:default}
button:hover:enabled{background:#edf6f6}
select:focus,button:focus,input:focus{outline:2px solid #137980}
#counts{margin-left:auto;align-self:end;font-size:15px;font-weight:600;padding-bottom:7px}
.key{gap:8px;font-size:13px;margin:12px 0 5px}
#legend{display:inline-block;width:155px;height:12px;background:linear-gradient(to right,#243d80,#628bc1,#b3d4df,#fcf7ee,#f7bd8b,#d96249,#8b163b)}
#gray{margin-left:10px;background:#d6d9dc;width:15px;height:13px}
#domain{margin-left:auto;font-weight:550}
#box{overflow:auto}
canvas{width:100%;display:block;min-width:700px;cursor:crosshair}
.move{margin:5px 0 10px;gap:10px}
input{flex:1 1 80px;accent-color:#147779}
#info{border-left:3px solid #10797d;padding:9px 12px;background:#edf5f5;min-height:40px}
#help{font-size:13px;margin:8px 0 14px}
details{border-top:1px solid #ced8de;padding-top:9px;font-size:14px}
summary{font-weight:650;cursor:pointer}
h2{font-size:20px;margin:22px 0 6px}
#region{overflow:auto}
table{font-size:14px;border-collapse:collapse;width:100%;white-space:nowrap}
th,td{text-align:right;padding:5px 10px;border-bottom:1px solid #e4e8eb}
th{background:#eff6f5}
td:nth-child(-n+2),th:nth-child(-n+2){text-align:left}
tr.change td{border-top:2px solid #799194}
</style></head>
<body>
<header><span>Figure 8D &nbsp; / &nbsp; Blood and bone marrow</span><span>Controlled study data &nbsp; · &nbsp; Offline copy</span></header>
<h1>CpG modification at blood cell markers</h1>
<p>16 samples from This Study &nbsp; · &nbsp; 17 reference cell types &nbsp; · &nbsp; 140,278 distinct CpGs in 9,496 EB50 regions</p>
<div class="controls">
<label>Reference cell type<select id="state"></select></label>
<label>Site order<select id="sort"><option value="ref">Reference contrast</option><option value="pos">Genomic position</option></select></label>
<label>Visible CpGs<select id="width"><option value="0">All sites</option><option>200</option><option>60</option><option>20</option></select></label>
<span id="counts"></span></div>
<div class="key"><b>Mean modification</b> 0% <span id="legend"></span> 100% <span id="gray"></span> Unmeasured <span id="domain"></span></div>
<div id="box"><canvas id="map" aria-label="CpG modification for each of the 16 study samples"></canvas></div>
<div class="move"><button id="prev">Previous</button><input type="range" min="0" value="0" max="0" id="start" aria-label="First visible CpG"><button id="next">Next</button></div>
<div id="info" role="status">Loading measurements…</div>
<p id="help">Select a column to see individual CpGs. Hover over a cell to inspect the measurements. Choose All sites to return.</p>
<details><summary>How to read the heatmap</summary>
<p>Each row is one bulk sample. Samples follow the order in Figure 8D. Each 1 kb region is assigned to the reference cell type whose mean modification differs most from the other 16 types. Three ties put 11 CpGs in two sets. Reference contrast increases from left to right. Positions use the forward cytosine on GRCh38, numbered from 1.</p>
<p>Color represents the mean of measured CpG percentages. Each site contributes equally, regardless of depth. In the overview, adjacent sites share a pixel when necessary. At 200, 60 or 20 sites, each column is one CpG. Blue indicates measured low modification. Gray indicates no confident calls. The right column counts measured CpGs in the visible range.</p>
<p>At a CpG, the percentage is the number of confident 5mC or 5hmC calls divided by all confident calls. The reference label describes the region. The cell producing a read is unknown.</p>
</details>
<h2>Autosomal CpGs by genomic feature</h2>
<p>Each site contributes once to the seven genomic categories. The overlapping view also counts entire gene bodies, including CpGs that fall in regulatory regions. Those columns can overlap.</p>
<div class="controls">
<label>Cohort<select id="cohort"><option>This Study</option><option>GSE280090</option></select></label>
<label>Categories<select id="scope"><option value="Partition">Exclusive features</option><option value="Overlap">Overlapping features</option></select></label>
<label>Measurement<select id="metric">
<option value="measured_cpg">Measured CpGs</option>
<option value="share_measured_pct">Share of all measured CpGs (%)</option>
<option value="modified_pct">Mean modification (%)</option>
<option value="mean_5mc_pct">Mean 5mC (%)</option>
<option value="mean_5hmc_pct">Mean 5hmC (%)</option>
<option value="coverage_pct">Reference CpGs covered (%)</option></select></label>
</div>
<div id="region"><table aria-label="Genomic features by sample"></table></div>
<script>
const packed="__PAYLOAD__";
const el=id=>document.getElementById(id);
const canvas=el('map'), ctx=canvas.getContext('2d');
const fmt=n=>n.toLocaleString('en-US'), gap=i=>i<3?0:i<9?6:12;
const topY=i=>26+gap(i)+i*23;
const offset=175, H=412;
let data, rows, samples, width, step, start=0, length, cols;
const ramp=[[36,61,128],[98,139,193],[179,212,223],[252,247,238],[247,189,139],[217,98,73],[139,22,59]];
const pal=Array.from({length:101},(_,i)=>{
  let pos=i*0.06,a=Math.min(5,Math.floor(pos));
  return 'rgb('+ramp[a].map((v,k)=>Math.round(v+(pos-a)*(ramp[a+1][k]-v))).join(',')+')';
});
function range(j){
  return [start+Math.floor(j*length/cols),start+Math.floor((j+1)*length/cols)];
}
function summary(i,a,b){
  let sum=0,n=0;
  for(let k=a;k<b;k++){
    let d=rows[k][3+2*i];
    if(d){sum+=rows[k][2+2*i]/d;n++;}
  }
  return [n,n?sum*100/n:null];
}
function draw(){
  if(!rows)return;
  length=Math.min(+el('width').value||rows.length,rows.length);
  start=Math.max(0,Math.min(start,rows.length-length));
  el('start').max=rows.length-length;el('start').value=start;
  el('start').disabled=length===rows.length;
  el('prev').disabled=!start;el('next').disabled=start+length===rows.length;
  el('domain').textContent=fmt(start+1)+' – '+fmt(start+length)+' of '+fmt(rows.length)+' CpGs';
  const scale=window.devicePixelRatio||1,W=canvas.clientWidth;
  canvas.style.height=H+'px';canvas.width=Math.round(W*scale);canvas.height=Math.round(H*scale);
  ctx.scale(scale,scale);width=W-offset-94;cols=Math.min(length,Math.floor(width));step=width/cols;
  ctx.fillStyle='#324b58';ctx.font='600 13px system-ui';ctx.textAlign='left';
  ctx.fillText('Sample',5,17);ctx.textAlign='right';ctx.fillText('Measured',W-5,17);
  ctx.textAlign='center';
  let label=el('sort').value==='ref'?'Reference contrast, low to high':'GRCh38, genomic order';
  ctx.fillText(label,offset+width/2,17);
  for(let i=0;i<samples.length;i++){
    const person=samples[i], y=topY(i);
    ctx.textAlign='left';ctx.font='600 13px system-ui';ctx.fillStyle=['#b74532','#425d98','#24844b'][i<3?0:i<9?1:2];
    ctx.fillText(person.diagnosis,5,y+15);
    ctx.textAlign='right';ctx.fillStyle='#152731';ctx.fillText(person.sample,offset-9,y+15);
    let measured=0;
    for(let j=0;j<cols;j++){
      const [a,b]=range(j),[n,v]=summary(i,a,b);
      measured+=n;ctx.fillStyle=n?pal[Math.round(v)]:'#d6d9dc';
      const x=Math.round(offset+step*j),x2=Math.round(offset+step*(j+1));
      ctx.fillRect(x,y,x2-x-(step>=5?1:0),21);
    }
    ctx.font='13px system-ui';ctx.fillStyle='#344d59';ctx.fillText(fmt(measured),W-5,y+15);
  }
  el('info').textContent=length===cols?'Each column is one CpG. Hover for its position and call counts.':'Overview of all sites. Each column averages up to '+Math.ceil(length/cols)+' adjacent CpGs in the selected order.';
}
function reset(){
  rows=data.sets[el('state').value].slice();
  if(el('sort').value==='pos')rows.sort((a,b)=>a[0]-b[0]||a[1]-b[1]);
  el('counts').textContent=fmt(rows.length)+' CpGs in this set';
  start=0;draw();
}
function inspect(e){
  if(!rows)return;
  const j=Math.floor((e.offsetX-offset)/step),i=samples.findIndex((s,i)=>e.offsetY>=topY(i)&&e.offsetY<topY(i)+21);
  if(j<0||j>=cols||i<0)return;
  const [a,b]=range(j);
  if(e.type==='click'&&length>20){
    el('width').value=length>200?'200':length>60?'60':'20';start=Math.floor((a+b)/2)-(+el('width').value/2);draw();return;
  }
  const [n,v]=summary(i,a,b), r=rows[a];
  const where=b===a+1?'chr'+r[0]+':'+fmt(r[1]+1):'Sites '+fmt(a+1)+'–'+fmt(b);
  const counts=b===a+1?r[2+2*i]+' of '+r[3+2*i]+' calls modified':n+' of '+(b-a)+' sites measured';
  el('info').textContent=[samples[i].diagnosis,samples[i].sample,where,n?v.toFixed(1)+'% modified':'Unmeasured',n?counts:'No confident calls'].join('   ·   ');
}
function showRegions(){
  const publicOnly=el("cohort").value==="GSE280090", measure=el("metric").value;
  const cohort=data.context.filter(r=>r.scope===el("scope").value && r.sample.startsWith("GSM")===publicOnly);
  const order=publicOnly?Array.from(new Set(cohort.sort((a,b)=>b.diagnosis.localeCompare(a.diagnosis)).map(r=>r.sample))):samples.map(s=>s.sample);
  const features=[...new Set(cohort.map(r=>r.feature))];
  const table=document.querySelector("#region table");
  table.replaceChildren();
  function line(tag,values,change=false){
    const tr=table.insertRow();
    if(change)tr.className="change";
    for(const value of values){
      const cell=document.createElement(tag);
      cell.textContent=value;tr.appendChild(cell);
    }
  }
  line("th",["Sample","Group",...features]);
  let last;
  for(const name of order){
    const subset=cohort.filter(r=>r.sample===name);
    const group=publicOnly&&subset[0].diagnosis==="ALL"?"B-ALL":subset[0].diagnosis;
    const values=features.map(f=>subset.find(r=>r.feature===f)[measure]);
    line("td",[name,group,...values.map(v=>measure==="measured_cpg"?fmt(v):v.toFixed(2))],last!==group);
    last=group;
  }
}
async function initialize(){
  const blob=new Blob([Uint8Array.from(atob(packed),c=>c.charCodeAt(0))]);
  data=await new Response(blob.stream().pipeThrough(new DecompressionStream('gzip'))).json();
  samples=data.samples;
  for(const control of ["cohort","scope","metric"])el(control).onchange=showRegions;
  showRegions();
  for(let state of Object.keys(data.sets))el('state').add(new Option(state.replace('Naive','Naïve'),state));
  el('state').value='Naive B cell';el('state').onchange=reset;el('sort').onchange=reset;
  el('width').onchange=()=>{start=0;draw()};
  el('start').oninput=e=>{start=+e.target.value;draw()};
  el('prev').onclick=()=>{start-=length;draw()};el('next').onclick=()=>{start+=length;draw()};
  canvas.onmousemove=inspect;canvas.onclick=inspect;window.addEventListener('resize',draw);
  reset();
}
initialize().catch(e=>{el('info').textContent='Use a current browser with local gzip support.';console.error(e)});
</script></body></html>"""


def build():
    regions, sites, units, modified, depth = inputs()
    samples = display_samples()
    ix = [units.index(unit) for unit in samples.unit]
    values = np.stack([modified[:, ix], depth[:, ix]], axis=2).reshape(len(sites), -1)
    values = np.column_stack((sites[["chrom", "start"]].to_numpy(), values))
    obj = dict(
        samples=samples[["sample", "diagnosis"]].to_dict("records"),
        context=pd.concat(
            [
                pd.read_table(OUT / name)
                for name in ("genomic_context.tsv", "public_context.tsv")
            ]
        )
        .drop(columns=["unit"])
        .to_dict("records"),
        sets={name: values[keep].tolist() for name, keep in sets(regions, sites)},
    )
    data = json.dumps(obj, separators=(",", ":")).encode()
    encoded = base64.b64encode(gzip.compress(data, mtime=0)).decode()
    dest = OUT.parents[1] / "Figure_8_CpGs.html"
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=dest.parent, delete=False
    ) as f:
        f.write(PAGE.replace("__PAYLOAD__", encoded))
    Path(f.name).replace(dest)
    print("Wrote local single-site view of", len(sites), "distinct CpGs.")


if __name__ == "__main__":
    build()
