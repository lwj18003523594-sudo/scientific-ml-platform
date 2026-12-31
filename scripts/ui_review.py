"""Run the UI review with an isolated Streamlit server and a real Chromium renderer."""
from __future__ import annotations
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import urlencode,urlsplit
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
VIEWPORTS = [(1280,800),(1440,900)]

MEASURE = """() => {
 const visible = e => {
   const r=e.getBoundingClientRect(), s=getComputedStyle(e);
   return r.width>1 && r.height>1 && s.visibility==='visible' && s.display!=='none';
 };
 const content=document.querySelector('[data-testid="stMain"]');
 const all=[...document.querySelectorAll('button,select,label,p,span,h1,h2,h3,[class^="mlp-"]')].filter(visible);
 const bad=all.filter(e=>e.clientWidth>1 && e.innerText?.trim() && e.scrollWidth>e.clientWidth+3 &&
   getComputedStyle(e).textOverflow!=='ellipsis' && !['auto','scroll'].includes(getComputedStyle(e).overflowX))
   .map(e=>[e.tagName,e.innerText.trim().slice(0,60),e.scrollWidth-e.clientWidth]);
 const motion=[...new Set([...document.querySelectorAll('*')].filter(visible).flatMap(e=>
  getComputedStyle(e).animationName.split(',').map(x=>x.trim())).filter(x=>x && x!=='none'))];
 return {hscroll:document.documentElement.scrollWidth>innerWidth+1 ||
   !!(content && content.scrollWidth>content.clientWidth+2),bad,motion,
   title:document.querySelector('h1')?.textContent||document.title};
}"""


def shoot(ws,runs,only=None,viewports=VIEWPORTS,schemes=("light",),out=None):
    from playwright.sync_api import sync_playwright
    out=Path(out or "ui_review")
    out.mkdir(exist_ok=True,parents=True)
    cases={k:{"mode":"expert","page":k} for k in "start data train predict explain insight evolution optimize results help".split()}
    cases.update({"novice_"+k:{"mode":"novice","page":k} for k in ("start","data","train","predict")})
    for name,run in (("card_ab","good"),("card_cd","weak"),("card_mid","mid")):
        cases[name]={"mode":"expert","page":"results","run":runs[run]}
    cases["flow_1"]={"mode":"novice","page":"start","flow":1,"sample":"A"}
    cases["flow_2"]={"mode":"novice","page":"start","flow":2,"sample":"B"}
    with socket.socket() as s:
        s.bind(("127.0.0.1",0))
        port=s.getsockname()[1]
    url=f"http://127.0.0.1:{port}/"
    app=[sys.executable,"-Bs","-m","streamlit","run","src/ui/app_v3.py",
         "--server.address=127.0.0.1",f"--server.port={port}","--server.headless=true",
         "--server.fileWatcherType=none","--browser.gatherUsageStats=false"]
    report={"pages":{},"external_requests":[],"console_errors":[],"reduced_motion":{}}
    chrome=os.environ.get("CHROME_BIN") or shutil.which("chromium") or shutil.which("google-chrome")
    mac=Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
    if not chrome and mac.exists():
        chrome=str(mac)
    with (out/"server.log").open("a") as log:
        proc=subprocess.Popen(app,cwd=ROOT,env={**os.environ,"MLP_WORKSPACE":str(ws)},
                              stdout=log,stderr=subprocess.STDOUT)
        try:
            deadline=time.monotonic()+60
            while True:
                try:
                    with urlopen(url+"_stcore/health",timeout=1) as response:
                        if response.status==200:
                            break
                except OSError:
                    if proc.poll() is not None or time.monotonic()>deadline:
                        raise RuntimeError("界面验收服务启动失败，请检查 server.log")
                    time.sleep(.2)
            with sync_playwright() as pw:
                b=pw.chromium.launch(headless=True,executable_path=chrome,
                    args=["--disable-background-networking","--enable-unsafe-swiftshader"])
                for name,query in cases.items():
                    if only and name not in only:
                        continue
                    for scheme in schemes:
                        p=b.new_page(color_scheme=scheme,reduced_motion="reduce")
                        def inspect_request(req):
                            uri=urlsplit(req.url)
                            if uri.scheme in ("http","https","ws","wss") and uri.netloc!=urlsplit(url).netloc:
                                report["external_requests"].append(req.url)
                        p.on("request",inspect_request)
                        p.on("websocket",inspect_request)
                        p.on("pageerror",lambda err:report["console_errors"].append([name,str(err)]))
                        p.on("console",lambda msg:report["console_errors"].append([name,msg.text]) if msg.type=="error" else None)
                        p.goto(url+"?"+urlencode({**query,"theme":scheme}))
                        p.locator(".mlp-brand").first.wait_for(timeout=60000)
                        p.wait_for_timeout(550)
                        p.wait_for_function('!document.querySelector(\'[data-testid="stStatusWidget"]\')',timeout=60000)
                        for w,h in viewports:
                            p.set_viewport_size(dict(width=w,height=h))
                            p.wait_for_timeout(420)
                            key=f"{name}-{scheme}-{w}"
                            errors=p.locator('[data-testid="stException"]').all_inner_texts()
                            report["console_errors"].extend([key,s] for s in errors)
                            data=p.evaluate(MEASURE)
                            data["viewport"]=[w,h]
                            report["reduced_motion"][key]=data.pop("motion")
                            report["pages"][key]=data
                            p.screenshot(path=out/(key+".png"))
                        p.close()
                b.close()
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            (out/("report-"+"-".join(schemes)+".json")).write_text(json.dumps(report,ensure_ascii=False,indent=2))
    return report
