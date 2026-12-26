"""End-to-end test in Firefox: zip checks, spherizing, editing, exports, GPU/CPU agreement and GPU-failure recovery.

  python3 tools/tests/browser.py [cpu|gpu] [--headed]

Needs only Python, geckodriver and Firefox (set GECKODRIVER / FIREFOX to choose them). Without WebGL the 3D view is skipped.
"""
import base64, http.server, io, json, os, socket, subprocess, sys, tempfile, threading, time, urllib.error, urllib.request, zipfile
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEV = next((a for a in sys.argv[1:] if a in ("cpu", "gpu")), "cpu")
PREFS = {"dom.webgpu.enabled": True, "dom.webgpu.workers.enabled": True, "gfx.webgpu.ignore-blocklist": True, "webgl.force-enabled": True, "webgl.forbid-software": False}


class Files(http.server.SimpleHTTPRequestHandler):
    zips = None
    def translate_path(self, p):
        return str(Path(self.zips) / p[6:]) if p.startswith("/zips/") else super().translate_path(p)
    def log_message(self, *a): pass


class Browser:
    def __init__(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"
        self.proc = subprocess.Popen([os.environ.get("GECKODRIVER", "geckodriver"), "--port", str(port)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(100):
            try: urllib.request.urlopen(self.url + "/status", timeout=2); break
            except OSError: time.sleep(0.1)
        opt = {"args": [] if "--headed" in sys.argv else ["-headless"], "prefs": PREFS}
        if os.environ.get("FIREFOX"): opt["binary"] = os.environ["FIREFOX"]
        self.sid = ""
        self.sid = "/session/" + self.call("/session", {"capabilities": {"alwaysMatch": {"moz:firefoxOptions": opt, "timeouts": {"script": 120000}}}})["sessionId"]
    def call(self, path, body=None, method="POST"):
        r = urllib.request.Request(self.url + self.sid + path, method=method, data=None if method == "GET" else json.dumps(body or {}).encode(), headers={"Content-Type": "application/json"})
        try: return json.load(urllib.request.urlopen(r, timeout=130))["value"]
        except urllib.error.HTTPError as e: raise RuntimeError(e.read().decode()[:800])
    def js(self, code, *args):
        v = self.call("/execute/async", {"script": "const cb=arguments[arguments.length-1],args=[...arguments].slice(0,-1);(async()=>{" + code + "})().then(v=>cb({v}),e=>cb({e:String(e)+(e.stack||'')}))", "args": args})
        if "e" in v: raise RuntimeError(v["e"])
        return v.get("v")
    def close(self):
        try: self.call("", method="DELETE")
        finally: self.proc.terminate()


fails = 0
def check(name, ok, info=""):
    global fails
    fails += not ok
    print("ok  " if ok else "FAIL", name, info if not ok or info else "", flush=True)


LOAD = "const d=document.getElementById('dlg');if(d.open)d.close();await foam.loadZip(await(await fetch('/zips/'+args[0])).arrayBuffer(),args[0]);const o=d.open,t=document.getElementById('dlg-title').textContent;if(o)d.close();return [o,t,foam.total(),foam.pool.device]"
EDIT = """const F=foam,n=F.total(),out={n},key=(k,o={})=>document.body.dispatchEvent(new KeyboardEvent('keydown',{key:k,bubbles:true,...o})),L=()=>F.S.spheres[1].get('upper_arm');
F.select('upper_arm',0);const r=L()[0][3];key(']');out.grown=L()[0][3]/r;key('d');out.dup=F.total();key('Delete');out.del=F.total();
for(let i=0;i<3;i++)key('z',{ctrlKey:true});out.undone=L()[0][3]===r&&F.total()===n;key('z',{ctrlKey:true,shiftKey:true});out.redone=L()[0][3]>r;key('z',{ctrlKey:true});return out"""
EXPORT = """const F=foam,doc=new DOMParser().parseFromString(F.urdfText(),'text/xml'),c=[...doc.querySelectorAll('collision')];const srdf=await F.srdf();const {openZip,read}=await import('/js/zip.js');
const buf=await(await F.bundle()).arrayBuffer(),z=openZip(buf);for(const f of z.values())await read(f);
return {n:F.total(),spheres:c.filter(e=>e.querySelector('sphere')).length,all:c.length,visuals:doc.querySelectorAll('visual').length,pairs:(srdf.match(/<disable_collisions/g)||[]).length,files:[...z.keys()].filter(k=>/spherized/.test(k)),zip:btoa([...new Uint8Array(buf)].map(c=>String.fromCharCode(c)).join(''))}"""
COVER = """const F=foam;let worst=0;for(const it of F.S.items){if(!it.soup)continue;const S=it.res.levels[1].spheres,T=it.soup;for(let t=0;t<T.length;t+=9)for(let a=0;a<=8;a++)for(let b=0;a+b<=8;b++){const u=a/8,v=b/8,w=1-u-v,p=[0,1,2].map(k=>w*T[t+k]+u*T[t+3+k]+v*T[t+6+k]);
worst=Math.max(worst,Math.min(...S.map(s=>Math.hypot(p[0]-s[0],p[1]-s[1],p[2]-s[2])-s[3])))}}return worst"""
KERNELS = """const {GpuBackend}=await import('/js/gpu.js'),{CpuBackend}=await import('/js/cpu.js'),G=await import('/js/geom.js');const g=await GpuBackend.create(true),c=new CpuBackend(),out={};
let s=7;const R=()=>(s=s*48271%2147483647)/2147483647,mesh=G.weld(G.cylinderSoup(.2,1)),bvh=G.buildBvh(mesh),ico=G.icoPoints(2),gs=g.session(bvh,ico),cs=c.session(bvh,ico);
const diff=(a,b)=>{let m=0;for(let i=0;i<a.length;i++)m=Math.max(m,Math.abs(a[i]-b[i]));return m};const pts=Array.from({length:400},()=>[R()*.2-.1,R()*.2-.1,R()*.8-.4,.05]).flat();
const [a,b]=await Promise.all([gs.converge(pts,1),cs.converge(pts,1)]);out.converge=diff(a,b);
const tri=G.toSoup(mesh),box=Array.from({length:300},()=>[R()*.6-.3,R()*.6-.3,R()*1.2-.6,.05]).flat(),pr=Uint32Array.from({length:60000},(_,i)=>i%2?Math.floor(R()*300):Math.floor(R()*tri.length/9));g.latency=0;
out.triBox=diff(await g.triBox(tri,box,pr),await c.triBox(tri,box,pr));
const p=foam.pack(foam.S.robot,foam.S.spheres[1]),C=await import('/js/srdf.js');out.srdf=(await C.classify(p,{samples:5000},g)).xml===(await C.classify(p,{samples:5000},c)).xml;return out"""
FAILOVER = """const W=window.Worker,src=`import '${location.origin}/js/worker.js';let n=0;const o=GPUQueue.prototype.submit;GPUQueue.prototype.submit=function(...a){if(++n>25)throw new Error('GPU lost (test)');return o.apply(this,a)}`;
window.Worker=class extends W{constructor(u,o){super(URL.createObjectURL(new Blob([src],{type:'text/javascript'})),o)}};const {Pool}=await import('/js/pool.js'),{boxSoup}=await import('/js/geom.js'),p=new Pool('gpu');const d=await p.ready;
const r=await Promise.allSettled([1,2,3,4,5,6].map(k=>p.run('spherize',{item:{name:'b',soup:boxSoup([1,.3,.2*k])},params:{volumeRatio:9}})));window.Worker=W;return [d,p.device,r.every(x=>x.status==='fulfilled')]"""

CRASH = """const {Pool}=await import('/js/pool.js'),{boxSoup}=await import('/js/geom.js'),p=new Pool('gpu');await p.ready;
const jobs=Promise.allSettled([1,2,3,4,5,6].map(k=>p.run('spherize',{item:{name:'b',soup:boxSoup([1,.3,.2*k])},params:{volumeRatio:9}})));await new Promise(r=>setTimeout(r,30));
p.gpu.terminate();p.gpu.onerror({message:'crashed (test)'});const r=await jobs;return [p.device,r.every(x=>x.status==='fulfilled')]"""
TWINS = """const F=foam,run=F.pool.run;let n=0;const twin={...F.S.items.find(i=>i.soup)};twin.soup=twin.soup.slice();twin.link=F.S.robot.links.find(l=>!l.collision.length)?.name??twin.link;const keep=F.S.items;
F.pool.run=(...a)=>{n+=a[0]==='spherize';return run.apply(F.pool,a)};F.S.items=[{...twin,key:null},{...twin,key:null}];await F.spherize();const r=F.S.items.map(i=>JSON.stringify(i.res.levels));F.pool.run=run;F.S.items=keep;return [n,r[0]===r[1]]"""

CANCEL = """const F=foam,S=F.S,$=i=>document.getElementById(i),set=(k,v)=>{$(k).value=v;$(k).oninput()},out={},sl=t=>new Promise(r=>setTimeout(r,t)),same=()=>JSON.stringify([...S.spheres[1]].sort()),was=same(),dev=F.pool.device;
set('depth',4);set('branch',64);set('volumeRatio',2);const old=[...F.pool.all],a=F.spherize();await sl(700);out.shown=!$('cancel').hidden&&!$('loader').hidden;$('cancel').click();out.returned=await Promise.race([a.then(()=>true),sl(2000)]);
out.back=same()===was&&S.spheres.length===2&&$('loader').hidden&&!S.fitting;out.stopped=old.every(w=>!F.pool.all.has(w));set('depth',1);set('branch',6);set('volumeRatio',.7);await F.spherize();out.works=F.total()>9&&F.pool.device===dev;
set('branch',8);const b=F.spherize();document.body.dispatchEvent(new KeyboardEvent('keydown',{key:'Escape',bubbles:true}));await b;out.esc=!S.fitting;await F.spherize();out.again=same()===was;return Object.entries(out).filter(([k,v])=>!v).map(([k])=>k)"""

# runs that are replaced, undone, exported or edited half way, and what the enter key presses
RUNS = """const F=foam,S=F.S,$=i=>document.getElementById(i),set=(k,v)=>{$(k).value=v;$(k).oninput()},out={},n=F.total(),same=()=>JSON.stringify([...S.spheres[1]].sort()),was=same();
set('depth',2);const a=F.spherize();set('depth',1);await F.spherize();await a;out.reverted=same()===was&&$('loader').hidden&&!S.fitting;
F.select('upper_arm',0);F.change(s=>{s[3]=.5});F.commit();const edited=same();set('branch',6);const b=F.spherize();await new Promise(r=>setTimeout(r,300));set('branch',7);await F.spherize();await b;$('undo').click();out.editsBack=same()===edited;$('undo').click();out.undone=same()===was;
set('branch',8);set('depth',2);const c=F.spherize();$('undo').click();F.select('upper_arm',0);F.add();out.locked=S.sel===null;out.joined=F.spherize()===c;await c;out.finished=S.spheres.length===3&&F.total()===n;
set('level',0);set('depth',1);await F.spherize();out.level=+$('level').value===S.level&&S.level===1;
const save=URL.createObjectURL;let blob=null;URL.createObjectURL=x=>(blob=x,save.call(URL,x));set('branch',5);const d=F.spherize();$('save-urdf').click();await d;for(let i=0;i<100&&!blob;i++)await new Promise(r=>setTimeout(r,20));URL.createObjectURL=save;
out.exported=(await blob.text()).split('<sphere').length-1===F.total();const run=S.run;$('undo').focus();$('undo').dispatchEvent(new KeyboardEvent('keydown',{key:'Enter',bubbles:true}));out.enter=S.run===run;
set('branch',8);await F.spherize();return Object.entries(out).filter(([k,v])=>!v).map(([k])=>k)"""

with tempfile.TemporaryDirectory() as tmp:
    names = subprocess.run([sys.executable, Path(__file__).with_name("make_zips.py"), tmp], check=True, capture_output=True, text=True).stdout.split("\n")
    Files.zips = tmp
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), partial(Files, directory=str(ROOT / "web")))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    b = Browser()
    try:
        b.call("/url", {"url": f"http://127.0.0.1:{srv.server_port}/#dev={DEV}"})
        for _ in range(100):
            if b.js("return !!window.foam && !!(await Promise.race([foam.pool.ready,new Promise(r=>setTimeout(r,200))]))"): break
        print("3D view:", "on" if b.js("return !!foam.view") else "off (no WebGL2 here)")
        for z in sorted(n.split()[0] for n in names if n):
            popup, title, n, dev = b.js(LOAD, z)
            check(z, popup == (z.startswith("bad") or z == "ok_harmless.zip") and (z.startswith("bad") or (n > 10 and dev == DEV)), title if popup else f"{n} spheres on {dev}")
        f = b.js("""const keep=[foam.S.files,foam.S.robot.path],d=document.getElementById('dlg');if(d.open)d.close();foam.S.stats=null;document.getElementById('sample').click();while(!foam.S.stats&&!d.open)await new Promise(r=>setTimeout(r,50));
const r=[d.open,foam.S.robot.name,foam.S.items.length,foam.S.items.every(i=>i.res),foam.total()];await foam.loadZip(await(await fetch('/zips/ok_two_urdfs.zip')).arrayBuffer(),'z');return r""")
        check("the sample FR3 loads and spherizes", f[:4] == [False, "fr3", 17, True] and f[4] > 17, f)
        h = b.js("""const H=document.getElementById('help'),q=()=>document.body.dispatchEvent(new KeyboardEvent('keydown',{key:'?',bubbles:true}));document.getElementById('help-open').click();const a=H.open;H.querySelector('button').click();const c=H.open;q();const k=H.open;H.close();
const named=new Set([...H.querySelectorAll('dt')].map(e=>e.textContent)),missing=[...document.querySelectorAll('section:not(#edit):not(#joint-sec) .slider:not(#scales .slider)>span,#remesh+span')].map(e=>e.textContent).filter(t=>!named.has(t));return [a,c,k,missing]""")
        check("help opens, closes and covers every setting", h == [True, False, True, []], h)
        e = b.js(EDIT); check("edit, undo, redo", abs(e["grown"] - 1.05) < 1e-9 and e["dup"] == e["n"] + 1 and e["del"] == e["n"] and e["undone"] and e["redone"], e)
        r = b.js("""const F=foam,wait=async()=>{for(let i=0;i<300&&!F.srdfReady();i++)await new Promise(r=>setTimeout(r,50));return F.srdfReady()},same=async()=>{const {classify}=await import('/js/srdf.js'),{CpuBackend}=await import('/js/cpu.js');return (await classify(F.pack(F.S.robot,F.S.spheres[1]),{},new CpuBackend())).xml===await F.srdf()};
const a=await wait();const t=performance.now();await F.srdf();const ms=performance.now()-t,whole=await same();F.select('upper_arm',0);F.change(s=>{s[3]*=1.5});F.commit();const stale=F.srdfReady();const c=await wait(),edited=await same();
for(const i of F.S.items)i.key=null;const p=F.spherize();const mid=F.srdf();await p;await mid;const redone=F.srdfReady()&&await same();return [a,ms<50,whole,stale,c,edited,redone]""")
        check("the SRDF is ready in advance and follows edits", r == [True, True, True, False, True, True, True], r)
        c = b.js(CANCEL); check("cancel stops the run and restores the spheres", c == [], c)
        u = b.js(RUNS); check("interrupted runs, undo, export and enter behave", u == [], u)
        x = b.js(EXPORT); zf = zipfile.ZipFile(io.BytesIO(base64.b64decode(x.pop("zip"))))  # a second opinion on our zip writer
        check("exported zip opens in Python", zf.testzip() is None and len(zf.namelist()) == 10, zf.namelist())
        check("exports", x["n"] == x["spheres"] == x["all"] and x["visuals"] == 9 and x["pairs"] > 8 and len(x["files"]) == 2, x)
        w = b.js(COVER); check("spheres cover every triangle", w < 1e-7, f"largest gap {max(w, 0) * 1000:.6f} mm")
        t = b.js(TWINS); check("identical meshes are fitted once", t == [1, True], t)
        if DEV == "gpu":
            k = b.js(KERNELS); check("GPU kernels match the CPU", k["converge"] < 1e-3 and k["triBox"] == 0 and k["srdf"], k)
            c = b.js(CRASH); check("a crashed GPU worker falls back to the CPU", c == ["cpu", True], c)
            f = b.js(FAILOVER); check("a GPU failure falls back to the CPU", f == ["gpu", "cpu", True], f)
    finally:
        b.close()
print("failed:", fails)
sys.exit(bool(fails))
