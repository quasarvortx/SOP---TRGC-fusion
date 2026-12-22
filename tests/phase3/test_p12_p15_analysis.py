import itertools
import contextlib
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch
import sqlite3

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "phase3" / "p12_p15"))
import stages as st
import analysis as an

class StageTests(unittest.TestCase):
    def test_rank_uncertainty_with_ties_and_repeats(self):
        y=np.array([0,0,1,1,1]);p=np.array([.3,.4,.4,.8,.3])
        w=np.array([[1,2,1,1,3],[3,2,2,1,1]])
        result=an.discrimination_batches(y,p,w)
        for i,weight in enumerate(w):
            self.assertTrue(np.allclose(result[i],[roc_auc_score(y,p,sample_weight=weight),average_precision_score(y,p,sample_weight=weight)]))

    def test_matching_age_and_subject(self):
        age=np.array([0,0,1.,1.,48.,48.]);sub=np.array(['a','b','a','c','d','e'])
        for matched in (True,False):
            g=st.allowed(sub,age,matched)
            _,j=st.linear_sum_assignment(np.where(g,np.random.default_rng(1).random(g.shape),np.inf))
            self.assertEqual(len(set(j)),6)
            self.assertTrue((sub!=sub[j]).all())
            if matched:self.assertTrue((abs(age-age[j])<=2).all())
        g=st.allowed(sub[:5],age[:5],True)
        self.assertIn(-1,st.maximum_bipartite_matching(st.csr_matrix(g),perm_type='column'))

    def test_closed_cohort_feasibility_and_maps(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); a=SimpleNamespace(base=root,work=root)
            sub=np.array(list('abcdef')*3);ids=np.array([str(i) for i in range(18)])
            z=dict(stay_id=ids,subject_id=sub,label=np.arange(18)%2,anchor_valid=np.ones(18),fold=np.repeat([2,3,4],6))
            rows=[]
            for f in [2,3,4]:
                db=root/'ehr-tensors-v1'/f'fold{f}'/'tensors.sqlite3'
                db.parent.mkdir(parents=True)
                with contextlib.closing(sqlite3.connect(db)) as c:
                    c.execute('CREATE TABLE tensors(ordinal,stay_id,subject_id,label,anchor_valid,cxr_elapsed_num,cxr_elapsed_den,role)')
                    for i in np.where(z['fold']==f)[0]:
                        c.execute('INSERT INTO tensors VALUES(?,?,?,?,?,?,?,?)',(int(i),ids[i],sub[i],int(i%2),1,3600,1,'outer_evaluation'))
                    c.commit()
                rows.append(dict(fold=f,fold_tensor_database_sha256=st.sha(db)))
            st.save(root/'reference_runs.json',{'runs':rows})
            with patch.object(st,'HERE',root),patch.object(st,'pooled',return_value=z),patch.object(st,'DRAWS',3):
                self.assertEqual(st.feasibility(a)['status'],'PASS')
                r=st.create_maps(a);self.assertEqual(len(r['records']),12)
                for x in r['records']:
                    b=st.arrays(root/f"map_{x['fold']}_{x['support']}_{x['condition']}.npz")
                    self.assertEqual(b['donors'].shape,(3,6))
                z['subject_id'][0]='z'
                with self.assertRaisesRegex(ValueError,'REFERENCE_ORDER'):st.feasibility(a)
    def test_same_subject_resampled_together(self):
        ids=np.array([1,1,2,3,4]);fold=np.array([2,2,2,3,3])
        for ix in itertools.islice(an.cluster_indices(ids,fold),20):
            self.assertEqual((ix==0).sum(),(ix==1).sum())
            self.assertEqual((fold[ix]==3).sum(),2)
    def test_holm(self):
        self.assertTrue(np.allclose(an.holm([.03,.01,.5]),[.06,.03,.5]))
    def test_legacy_grid(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);p=root/'INTERNAL_ONLY_clinical_change_metrics.csv'
            p.write_text('variant,fold,seed,brier\n'+''.join(f'{v},{f},{s},{.12 if "c" in v else .1}\n' for f,s in st.GRID for v in ('null','a','q','c','ac','aq','cq','acq')))
            r=an.p14(SimpleNamespace(dl=root))
            self.assertEqual(r['cell_count'],72)
            self.assertTrue(all(abs(x['mean']-.02)<1e-10 for x in r['contrasts']))
    def test_single_class(self):
        vals=an.metrics(np.zeros(5),np.full(5,.2))
        self.assertTrue(np.isnan(vals[:2]).all())
        self.assertAlmostEqual(vals[2],.04)

if __name__=='__main__':
    import itertools
    unittest.main()
