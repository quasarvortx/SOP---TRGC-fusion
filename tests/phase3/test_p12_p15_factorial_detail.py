from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "phase3" / "p12_p15"))
import analysis, stages as st, factorial_detail as fd
analysis.BOOTSTRAP=10
rng=np.random.default_rng(42)
with TemporaryDirectory() as td:
    root=Path(td);rows=[]
    for f,s in st.GRID:
        keys={k:rng.uniform(size=12) for k in fd.CELLS}
        fn=f'{f}-{s}.npz';st.archive(root/fn,**keys,stay_id=np.arange(12)+f*20,subject_id=np.arange(12)+f*20,label=np.arange(12)%2,anchor_valid=np.ones(12),change_available=np.ones(12),change=np.arange(12),image_age=np.arange(12),post_count=np.arange(12),coverage=np.arange(12)/12)
        rows.append(dict(fold=f,seed=s,npz=fn,sha256=st.sha(root/fn)))
    m=root/'manifest.json'
    st.save(m,dict(scope='retrospective_development_outer',scale='frozen_calibrated_probability',runs=rows,**{k:'synthetic' for k in ('lineage','feature_definitions','checkpoint_lineage','calibrator_lineage','role_membership_proof','loss_definition','parameter_allocation')}))
    assert len(fd.analyze(m,st.sha(m))['comparisons'])==16
print('P14 detail synthetic pass')
