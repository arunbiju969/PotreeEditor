"""Standalone 2D debug viewer for trunk reconstruction (port 8190).

For a tree, slices the trunk into non-overlapping 1 m slabs and, per slab, shows
the ACTUAL trunk points as a 2D scatter (down-trunk cross-section) with the fitted
circle overlaid. No heatmaps, no 3D — points + circle only.

Endpoints:
  GET /            -> the 2D points+circle page
  GET /points?itc= -> per-slab uv points + fitted circle + axis (JSON)
  GET /info        -> current LAS source
"""
from __future__ import annotations
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

import numpy as np
import laspy

from trunk_flatten import build_circle_stack
from applog import get_logger

_log = get_logger(__name__)

PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>Trunk 2D points + circle</title>
<style>
 body{margin:0;font-family:system-ui,monospace;background:#ffffff;color:#111}
 #top{position:sticky;top:0;z-index:10;display:flex;gap:12px;align-items:center;padding:10px 14px;border-bottom:1px solid #ddd;flex-wrap:wrap;background:#fff}
 input{background:#fff;border:1px solid #bbb;color:#111;padding:5px 8px;border-radius:4px;width:80px}
 button{background:#0ea5e9;border:0;color:#fff;padding:6px 14px;border-radius:4px;cursor:pointer;font-weight:600}
 #status{color:#666;font-size:12px}
 #stack{display:flex;flex-direction:column;gap:14px;padding:16px}
 .cell{background:#fff;border:1px solid #ddd;border-radius:8px;overflow:hidden}
 .cell .hdr{padding:8px 12px;font-size:13px;color:#333;border-bottom:1px solid #eee;background:#f7f7f7}
 .cell .wrap{display:flex;justify-content:center;background:#fff}
 canvas{display:block;cursor:pointer}
 #info{position:fixed;right:12px;bottom:12px;z-index:20;background:#fff;border:1px solid #bbb;border-radius:6px;padding:8px 12px;font-size:12px;color:#111;box-shadow:0 2px 8px rgba(0,0,0,.15);max-width:320px;display:none}
</style></head><body>
<div id="top">
 <label>Tree # <input id="itc" type="number" value="8190"></label>
 <label>slab m <input id="band" type="number" step="0.5" min="0.1" value="1" style="width:64px"></label>
 <label>r min <input id="rmin" type="number" step="0.05" min="0" value="0" style="width:64px"></label>
 <label>r max <input id="rmax" type="number" step="0.05" min="0" value="0" style="width:64px" title="0 = no limit"></label>
 <button id="load">Generate</button>
 <span id="status">idle</span>
 <span style="display:inline-flex;align-items:center;gap:6px;font-size:11px;color:#666">
  intensity
  <span style="width:90px;height:10px;border-radius:3px;background:linear-gradient(90deg,#000,#dcdcdc)"></span>
  high&rarr;low
 </span>
</div>
<div id="stack"></div>
<div id="info"></div>
<script>
function drawBand(b,i,n,imin,imax){
 const uv=b.uv||[]; const cir=b.circle; const inten=b.int; const pts=b.pts||[];
 let lo=Infinity,hi=-Infinity,lo2=Infinity,hi2=-Infinity;
 for(const p of uv){ lo=Math.min(lo,p[0]);hi=Math.max(hi,p[0]);lo2=Math.min(lo2,p[1]);hi2=Math.max(hi2,p[1]); }
 if(cir){ lo=Math.min(lo,cir.uc-cir.radius);hi=Math.max(hi,cir.uc+cir.radius);
          lo2=Math.min(lo2,cir.vc-cir.radius);hi2=Math.max(hi2,cir.vc+cir.radius); }
 if(!isFinite(lo)){lo=-1;hi=1;lo2=-1;hi2=1;}
 const pad=0.15*Math.max(hi-lo,hi2-lo2,0.2);
 lo-=pad;hi+=pad;lo2-=pad;hi2+=pad;
 const worldW=hi-lo, worldH=hi2-lo2;
 const maxW=Math.max(420,innerWidth-60), maxH=Math.max(280,innerHeight-160);
 let W=maxW,H=W*worldH/worldW; if(H>maxH){H=maxH;W=H*worldW/worldH;}
 const cv=document.createElement('canvas');cv.width=Math.round(W);cv.height=Math.round(H);cv.style.maxWidth='100%';
 const ctx=cv.getContext('2d');
 const px=u=>(u-lo)/worldW*W, py=v=>(1-(v-lo2)/worldH)*H;
 const span=Math.max(1e-9,imax-imin);
 const S=4; // larger point size
 function render(hl){
  ctx.clearRect(0,0,W,H);
  ctx.fillStyle='#ffffff';ctx.fillRect(0,0,W,H);
  for(let k=0;k<uv.length;k++){
   const t=inten?Math.max(0,Math.min(1,(inten[k]-imin)/span)):0.5;
   const g=Math.round(220*(1-t)); // grayscale: high intensity = dark
   ctx.fillStyle='rgb('+g+','+g+','+g+')';
   ctx.fillRect(px(uv[k][0])-S/2,py(uv[k][1])-S/2,S,S);
  }
  if(cir&&cir.radius>0){
   ctx.strokeStyle='#e11';ctx.lineWidth=2;
   ctx.beginPath();ctx.arc(px(cir.uc),py(cir.vc),cir.radius/worldW*W,0,Math.PI*2);ctx.stroke();
   ctx.beginPath();
   ctx.moveTo(px(cir.uc)-5,py(cir.vc));ctx.lineTo(px(cir.uc)+5,py(cir.vc));
   ctx.moveTo(px(cir.uc),py(cir.vc)-5);ctx.lineTo(px(cir.uc),py(cir.vc)+5);ctx.stroke();
  }
  if(hl>=0&&uv[hl]){
   ctx.strokeStyle='#06c';ctx.lineWidth=2;
   ctx.beginPath();ctx.arc(px(uv[hl][0]),py(uv[hl][1]),7,0,Math.PI*2);ctx.stroke();
  }
 }
 render(-1);
 cv.onclick=(ev)=>{
  const r=cv.getBoundingClientRect();
  const mx=(ev.clientX-r.left)*(W/r.width), my=(ev.clientY-r.top)*(H/r.height);
  let best=-1,bd=1e9;
  for(let k=0;k<uv.length;k++){
   const dx=px(uv[k][0])-mx, dy=py(uv[k][1])-my; const d=dx*dx+dy*dy;
   if(d<bd){bd=d;best=k;}
  }
  if(best>=0&&bd<=12*12){
   render(best);
   const p=pts[best]||[]; const it=inten?inten[best]:null;
   const info=document.getElementById('info');
   info.style.display='block';
   info.innerHTML='<b>slab '+b.lo.toFixed(0)+'&ndash;'+b.hi.toFixed(0)+' m</b><br>'
     +'intensity: '+(it!=null?it:'&mdash;')+'<br>'
     +'x: '+(p[0]!=null?p[0].toFixed(2):'&mdash;')+'<br>'
     +'y: '+(p[1]!=null?p[1].toFixed(2):'&mdash;')+'<br>'
     +'z: '+(p[2]!=null?p[2].toFixed(2):'&mdash;');
  } else { render(-1); document.getElementById('info').style.display='none'; }
 };
 return cv;
}
async function load(){
 const itc=+document.getElementById('itc').value||8190;
 const band=+document.getElementById('band').value||1;
 const rmin=+document.getElementById('rmin').value||0;
 const rmax=+document.getElementById('rmax').value||0;
 document.getElementById('status').textContent='loading…';
 const r=await fetch('/points?itc='+itc+'&band='+band+'&rmin='+rmin+'&rmax='+rmax); const d=await r.json();
 if(d.error){document.getElementById('status').textContent='error: '+d.error;return;}
 document.getElementById('status').textContent='Tree #'+d.itc+'  N='+d.n_total+'  slabs='+d.bands.length+'  (click a point)';
 const box=document.getElementById('stack');box.innerHTML='';
 const n=d.bands.length;
 d.bands.forEach((b,i)=>{
  const cell=document.createElement('div');cell.className='cell';
  const h=document.createElement('div');h.className='hdr';
  const r=b.circle?b.circle.radius.toFixed(3):'—';
  const tag=b.branch?'  ·  <b style="color:#c0c">BRANCH</b> (lat '+(b.lateral||0).toFixed(2)+' m)':'';
  h.innerHTML=b.lo.toFixed(0)+'–'+b.hi.toFixed(0)+' m  ·  '+b.n+' pts  ·  r='+r+' m'+tag;
  const wrap=document.createElement('div');wrap.className='wrap';
  wrap.appendChild(drawBand(b,i,n,d.int_min,d.int_max));
  cell.appendChild(h);cell.appendChild(wrap);box.appendChild(cell);
 });
}
document.getElementById('load').onclick=load;
load();
</script></body></html>"""


def _trunk_points_from_las(las_path, tree_id, with_intensity=False):
    """Stream trunk (wood) points for one tree. `tree_id` is the editor's ITC.

    Uses the sidecar tree/chunk indexes (same as the editor) to seek only the
    chunks containing the tree; falls back to a full scan when absent.
    Returns (N,3) xyz, or (N,4) xyz+intensity when with_intensity.
    """
    chunk_index = None
    tree_index = None
    try:
        with open(las_path + ".chunk_idx.json") as f:
            chunk_index = json.load(f)
    except Exception:
        chunk_index = None
    try:
        with open(las_path + ".tree_idx.json") as f:
            tree_index = {int(k): v for k, v in json.load(f).items()}
    except Exception:
        tree_index = None

    tx, ty, tz, ti = [], [], [], []
    with laspy.open(las_path) as reader:
        dims = [d.name for d in reader.header.point_format.dimensions]
        has_sem = "semantic_pred" in dims
        has_cls = "classification" in dims
        has_int = "intensity" in dims
        tid_field = next((n for n in ("tree_id", "treeID") if n in dims), None)
        has_itc = "itc" in dims
        itc_name = "itc" if has_itc else tid_field

        def _chunks():
            if tree_index is not None and chunk_index and tree_id in tree_index:
                for i in tree_index[tree_id]:
                    c = chunk_index[i]
                    reader.seek(c["point_offset"])
                    yield reader.read_points(c["count"])
            elif chunk_index:
                for c in chunk_index:
                    if c.get("min_itc", 0) <= tree_id <= c.get("max_itc", 0):
                        reader.seek(c["point_offset"])
                        yield reader.read_points(c["count"])
            else:
                for chunk in reader.chunk_iterator(2_000_000):
                    yield chunk

        for chunk in _chunks():
            m = None
            if itc_name:
                m = np.asarray(getattr(chunk, itc_name)) == tree_id
            if (m is None or not m.any()) and has_itc and itc_name != "itc":
                m = np.asarray(getattr(chunk, "itc")) == tree_id
            if m is None or not m.any():
                continue
            if has_sem:
                trunk = m & (np.asarray(chunk.semantic_pred) == 1)
            elif has_cls:
                trunk = m & (np.asarray(chunk.classification) == 4)
            else:
                trunk = m
            if trunk.any():
                tx.append(np.asarray(chunk.x[trunk], dtype=np.float64))
                ty.append(np.asarray(chunk.y[trunk], dtype=np.float64))
                tz.append(np.asarray(chunk.z[trunk], dtype=np.float64))
                if has_int:
                    ti.append(np.asarray(chunk.intensity[trunk], dtype=np.float64))
    if tx:
        cols = [np.concatenate(tx), np.concatenate(ty), np.concatenate(tz)]
        if with_intensity:
            cols.append(np.concatenate(ti) if ti else np.zeros(len(cols[0])))
        return np.column_stack(cols)
    return None


class _Handler(BaseHTTPRequestHandler):
    las_path = None
    manager = None

    def log_message(self, *a):
        pass

    def _json(self, obj, code=200):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _resolve_las_path(self):
        if self.las_path and os.path.exists(self.las_path):
            return self.las_path
        mgr = self.manager
        p = getattr(mgr, "las_path", None) if mgr is not None else None
        return p if p and os.path.exists(p) else None

    def do_GET(self):
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            body = PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if path == "/info":
            self._json({"ok": True, "source": self._resolve_las_path()})
            return
        if path == "/points":
            self._serve_points(_query_int(self, "itc"))
            return
        self._json({"error": "not found"}, 404)

    def _serve_points(self, itc):
        if itc <= 0:
            self._json({"error": "enter a tree id"})
            return
        src = self._resolve_las_path()
        if not src:
            self._json({"error": "no cloud loaded (open a cloud in the editor, or start with --las)"})
            return
        # Prefer the editor's synchronized query when the manager is serving
        # the SAME file (it owns the sidecar indexes and the lock); the local
        # reader remains the standalone --las fallback.
        pts = None
        mgr = self.manager
        if mgr is not None and hasattr(mgr, "get_trunk_points"):
            try:
                mgr_path = getattr(mgr, "las_path", None)
                if mgr_path and os.path.abspath(mgr_path) == os.path.abspath(src):
                    pts = mgr.get_trunk_points(itc, with_intensity=True)
            except Exception:
                pts = None
        if pts is None:
            try:
                pts = _trunk_points_from_las(src, itc, with_intensity=True)
            except Exception as e:
                self._json({"error": f"read {os.path.basename(src)}: {e}"})
                return
        if pts is None or len(pts) == 0:
            self._json({"error": f"tree {itc}: no trunk (wood) points in {os.path.basename(src)}"})
            return
        # Shared pipeline (same function CircleStackWorker uses): weak-return
        # cut, slab slicing with a clamped band, branch detection, radius window.
        MIN_INT = 15000
        band = max(0.05, _query_float(self, "band") or 1.0)
        rmin = _query_float(self, "rmin")
        rmax = _query_float(self, "rmax") or 1e9
        bands, kept, axis = build_circle_stack(
            pts, band=band, rmin=rmin, rmax=rmax, min_intensity=MIN_INT)
        if len(kept) == 0:
            self._json({"error": f"tree {itc}: no points with intensity >= {MIN_INT}"})
            return
        if not bands:
            self._json({"error": f"tree {itc}: degenerate points"})
            return
        imin = float(kept[:, 3].min()) if kept.shape[1] > 3 else 0.0
        imax = float(kept[:, 3].max()) if kept.shape[1] > 3 else 1.0
        self._json({
            "itc": itc,
            "n_total": int(len(kept)),
            "top": float(kept[:, 2].max()),
            "int_min": imin, "int_max": imax,
            "axis": axis,
            "bands": bands,
        })


def _query_int(handler, key):
    q = parse_qs(urlparse(handler.path).query)
    try:
        return int(q.get(key, [0])[0])
    except Exception:
        return 0


def _query_float(handler, key):
    q = parse_qs(urlparse(handler.path).query)
    try:
        return float(q.get(key, [0])[0])
    except Exception:
        return 0.0


class TrunkViewerServer:
    def __init__(self, manager=None, las_path=None, port: int = 8190):
        self.manager = manager
        self.las_path = las_path
        self.port = port
        self.httpd = None

    def start(self):
        _Handler.manager = self.manager
        _Handler.las_path = self.las_path
        # Port fallback scan (same pattern as HybridServer): an occupied 8190
        # must not prevent the app from launching.
        last_err = None
        for p in range(self.port, self.port + 20):
            try:
                self.httpd = ThreadingHTTPServer(("127.0.0.1", p), _Handler)
                self.port = p
                break
            except OSError as e:
                last_err = e
                continue
        if self.httpd is None:
            raise RuntimeError(
                f"TrunkViewer: could not bind ports {self.port}-{self.port + 19}: {last_err}")
        self.httpd.daemon_threads = True
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        _log.info(f"2D points+circle viewer at http://127.0.0.1:{self.port}/")

    def stop(self):
        if self.httpd:
            self.httpd.shutdown()
            self.httpd.server_close()