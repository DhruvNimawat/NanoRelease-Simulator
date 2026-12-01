"""Run only as an offline UI wiring check; NOT a real Streamlit/browser run."""
from __future__ import annotations
import io
import runpy
import sys
from pathlib import Path

class FakeBox:
    def __init__(self, host): self.host=host
    def __enter__(self): return self
    def __exit__(self,*args): return False
    def __getattr__(self,name): return getattr(self.host,name)

class FakeUploaded:
    def getvalue(self):
        return b"time_h,release_percent\n0,0\n1,7\n2,13\n4,23\n6,31\n8,39\n12,53\n18,67\n24,76\n"

class FakeStreamlit:
    def __init__(self, upload_mode=False):
        self.sidebar=FakeBox(self)
        self.upload_mode=upload_mode
        self.n_charts=0
        self.n_downloads=0
        self.session_state={}
    def button(self,*args,**kwargs):return False
    def cache_data(self,*args,**kwargs):
        return lambda fn: fn
    def tabs(self,names):
        assert len(names)==6
        return [FakeBox(self) for _ in names]
    def columns(self,x,*args,**kwargs):
        return [FakeBox(self) for _ in range(len(x) if isinstance(x,(list,tuple)) else x)]
    def expander(self,*args,**kwargs):return FakeBox(self)
    def radio(self,label,options,*args,**kwargs):
        return options[1] if self.upload_mode and label=="Input data" else options[0]
    def selectbox(self,label,options,*args,**kwargs):
        return options[kwargs.get("index",0)]
    def slider(self,*args,**kwargs):
        return kwargs.get("value", args[3] if len(args)>3 else args[1])
    def checkbox(self,*args,**kwargs):return kwargs.get("value",False)
    def number_input(self,*args,**kwargs):return kwargs.get("value",1.0)
    def file_uploader(self,*args,**kwargs):
        return FakeUploaded() if self.upload_mode else None
    def plotly_chart(self,fig,*args,**kwargs):
        assert len(fig.data)>=1
        self.n_charts+=1
    def download_button(self,*args,**kwargs):
        self.n_downloads+=1
    def stop(self):raise RuntimeError("UI unexpectedly stopped")
    def __getattr__(self,name):return lambda *args,**kwargs: None

def run_once(upload_mode: bool):
    root=Path(__file__).resolve().parents[1]
    oldpath=sys.path[:]
    sys.path.insert(0,str(root))
    try:
        fake=FakeStreamlit(upload_mode)
        sys.modules["streamlit"]=fake
        runpy.run_path(str(root/"app.py"),run_name="__main__")
        assert fake.n_charts >=4, fake.n_charts
        assert fake.n_downloads >=4, fake.n_downloads
        return fake.n_charts,fake.n_downloads
    finally:
        sys.path[:]=oldpath
        sys.modules.pop("streamlit",None)

if __name__=="__main__":
    print("Historical replay",run_once(False))
    print("Uploaded CSV",run_once(True))
    print("OFFLINE WIRING CHECK PASSED; full browser run still requires Streamlit.")
