"""Practical local memory inspector UI (v0.4).

Every control calls a real backend endpoint; no decorative or fake buttons.
Local-by-default: add authentication before exposing beyond localhost.
"""
from __future__ import annotations

INSPECTOR_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Cognitive MMU v0.4 — Memory Inspector</title>
<style>
body{background:#0d1117;color:#e6edf3;font:14px ui-monospace,SFMono-Regular,Menlo,monospace;margin:24px}
h1{font-size:20px} h2{font-size:15px;margin-top:24px;border-bottom:1px solid #30363d;padding-bottom:6px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:16px}
.card{background:#161b22;border:1px solid #30363d;border-radius:8px;padding:12px}
pre{white-space:pre-wrap;word-break:break-word;max-height:320px;overflow:auto;color:#8b949e}
button{background:#238636;color:#fff;border:0;border-radius:6px;padding:6px 10px;cursor:pointer;margin:4px 4px 4px 0}
input{background:#0d1117;color:#e6edf3;border:1px solid #30363d;border-radius:4px;padding:5px;width:150px}
.note{color:#8b949e;font-size:12px}
</style>
</head>
<body>
<h1>Cognitive MMU v0.4 — Memory Inspector</h1>
<p class="note">Local operator interface. All actions call live API endpoints. No sensitive payloads are shown by default.</p>
<button onclick="refreshAll()">Refresh all</button>
<div class="grid">
<section class="card"><h2>1. Cognitive state</h2><pre id="state"></pre></section>
<section class="card"><h2>2. Working memory</h2><pre id="working"></pre></section>
<section class="card"><h2>3. Episodic memory</h2><pre id="episodic"></pre></section>
<section class="card"><h2>4. Semantic memory</h2><pre id="semantic"></pre></section>
<section class="card"><h2>5. Procedural memory</h2><pre id="procedural"></pre></section>
<section class="card"><h2>6. Consolidation queue</h2><pre id="candidates"></pre>
<input id="approveId" placeholder="candidate id"><button onclick="approve()">Approve</button>
<button onclick="reject()">Reject</button></section>
<section class="card"><h2>7. Conflicts</h2><pre id="conflicts"></pre>
<input id="factA" placeholder="fact A"><input id="factB" placeholder="fact B">
<button onclick="resolve()">Resolve (supersede)</button></section>
<section class="card"><h2>8. Memory lineage</h2><input id="lineageId" placeholder="memory id">
<button onclick="lineage()">Inspect</button><pre id="lineageOut"></pre></section>
<section class="card"><h2>9. Governance audit</h2><pre id="audit"></pre></section>
<section class="card"><h2>10. Storage &amp; cache</h2><pre id="cache"></pre></section>
</div>
<script>
async function get(url){const r=await fetch(url);return r.ok?r.json():{error:await r.text()}}
function show(id,data){document.getElementById(id).textContent=JSON.stringify(data,null,2)}
async function refreshAll(){
 const s=await get('/cognitive/state');show('state',s);show('working',s.working_memory);
 show('episodic',(await get('/memory/episodic')).episodes);
 show('semantic',(await get('/memory/semantic')).facts);
 show('procedural',(await get('/memory/procedural')).procedures);
 show('candidates',(await get('/memory/consolidation/candidates')).candidates);
 show('conflicts',(await get('/memory/conflicts')).conflicts);
 show('audit',(await get('/memory/governance/audit')).audit);
 show('cache',await get('/kv/status'));
}
async function post(url,body){const r=await fetch(url,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});return r.json()}
async function approve(){const id=document.getElementById('approveId').value;if(!id)return;await post('/memory/approve',{candidate_id:id,memory_id:id});refreshAll()}
async function reject(){const id=document.getElementById('approveId').value;if(!id)return;await post('/memory/reject',{candidate_id:id,reason:'operator rejected'});refreshAll()}
async function resolve(){const a=document.getElementById('factA').value,b=document.getElementById('factB').value;if(!a||!b)return;await post('/memory/conflicts/resolve',{fact_a:a,fact_b:b,action:'supersede',reason:'operator resolved'});refreshAll()}
async function lineage(){const id=document.getElementById('lineageId').value;if(!id)return;show('lineageOut',await get('/memory/lineage/'+encodeURIComponent(id)))}
refreshAll();
</script>
</body></html>
"""
