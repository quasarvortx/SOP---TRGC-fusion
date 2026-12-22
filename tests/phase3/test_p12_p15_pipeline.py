"""Exercise report production from synthetic evaluation outputs only."""
from pathlib import Path
import sys
from types import SimpleNamespace
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "phase3" / "p12_p15"))
import analysis as a
import stages as st

def main():
    rng=np.random.default_rng(42)
    n=48
    labels=np.tile([0,1],n//2)
    z={k:np.concatenate(v) for k,v in {
        'fold':[np.full(n,f) for f in (2,3,4)],
        'label':[labels]*3,
        'subject_id':[np.arange(n)+f*100 for f in (2,3,4)],
        'anchor_valid':[np.r_[np.ones(n-2),0,0]]*3}.items()}
    with TemporaryDirectory() as tmp,patch.object(a,'pooled',return_value=z),patch.object(a,'BOOTSTRAP',12):
        ctx=SimpleNamespace(work=Path(tmp),results=Path(tmp))
        for f in (2,3,4):
            for s in (42,43,44):
                for scope in ('primary','full'):
                    ix=np.arange(n-2 if scope=='primary' else n)
                    for cond in ('random','age_matched'):
                        p=rng.uniform(.01,.99,(4,len(st.MODELS),len(ix)));p[:,0]=p[0,0]
                        st.archive(ctx.work/f'scores_{f}_{s}_{scope}_{cond}.npz',p=p,ix=ix,age=ix,coverage=ix/n,mechanism=rng.uniform(size=(4,len(ix),8)))
        for name in ('p12','p13','p15'):
            result=getattr(a,name)(ctx)
            assert result['status']=='PASS'
            st.save(ctx.results/(name+'.json'),result)
        assert len(st.read(ctx.results/'p12.json')['conditional_recipient_cluster_inference'])==11
        a.draft_report(ctx)
        assert 'Exploratory subgroup interactions' in (ctx.results/'development_report.md').read_text()
    print('Synthetic scoring-output to P12/P13/P15/report integration passed')

if __name__=='__main__':main()
