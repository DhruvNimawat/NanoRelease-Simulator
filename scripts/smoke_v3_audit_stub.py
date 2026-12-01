"""Offline Streamlit-widget wiring check for the new fixed-prefix tab; not browser QA."""
from pathlib import Path
import runpy,sys
from smoke_ui_stub import FakeStreamlit,FakeBox
class V3Fake(FakeStreamlit):
    def __init__(self):
        super().__init__(upload_mode=False)
        self.fired=False
    def button(self,*args,**kwargs):
        if kwargs.get('key')=='nr_v3_run' and not self.fired:
            self.fired=True
            return True
        return False
    def spinner(self,*args,**kwargs):return FakeBox(self)
    def slider(self,*args,**kwargs):
        return kwargs.get('value', args[3] if len(args)>3 else args[1])

def main():
    root=Path(__file__).resolve().parents[1]
    fake=V3Fake();old=sys.path[:]
    try:
        sys.path.insert(0,str(root))
        sys.modules['streamlit']=fake
        runpy.run_path(str(root/'app.py'),run_name='__main__')
        assert fake.fired
        assert fake.session_state['nr_v3_audit'].shape[0]==372
        assert fake.session_state['nr_v3_scores'].global_profile_id.nunique()==89
        assert fake.n_charts>=7
        assert fake.n_downloads>=7
        print('V3 FIXED-PREFIX OFFLINE UI CHECK PASSED',fake.n_charts,fake.n_downloads)
    finally:
        sys.path[:]=old
        sys.modules.pop('streamlit',None)
if __name__=='__main__':main()
