"""Only synthetic CPU guard/evaluator tests; never reads P4 generated patient data."""
import argparse
import copy
import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch
from torch import nn
from p4.evaluation_lock import (create_draft,approve_draft,assert_approved_eval_lock,
                                REFERENCE_RECIPES,verify_seal,eval_code_hash)
from p4.protocol_lock import _sealed as stage_c_seal, EVALUATION_SPEC
from p4.reference_pipeline import ReferenceData, _loss
from p4.evaluate_stage_c import _infer_probabilities, evaluation_paths, run_evaluate

class TestEvaluation(unittest.TestCase):
    def synthetic_stagec(self):
        return stage_c_seal({'evaluation':copy.deepcopy(EVALUATION_SPEC),'approval':{'status':'APPROVED'},
                             'clinical_specification':{'approval_status':'APPROVED'}})
    def test_pending_evaluation_lock_fails(self):
        stagec=self.synthetic_stagec()
        draft=create_draft(stagec)
        self.assertEqual(draft['approval']['status'],'PENDING')
        with self.assertRaises(ValueError):assert_approved_eval_lock(draft,stagec)
        approved=approve_draft(draft,approved_by='Synthetic Approver',
                 approval_reference='synthetic-test-only',approved_at='2026-11-05T00:00:00+05:30')
        self.assertEqual(assert_approved_eval_lock(approved,stagec),approved['seal_sha256'])
        bad=copy.deepcopy(approved);bad['reference_recipes']['frozen_mlp_v2']['lr']=42
        with self.assertRaises(ValueError):verify_seal(bad)
        different=self.synthetic_stagec();different['evaluation']={'x':1}
        with self.assertRaises(ValueError):assert_approved_eval_lock(approved,stage_c_seal(different))
    def test_eval_code_hash_nonempty(self):
        self.assertEqual(len(eval_code_hash()),64)
    def test_reference_feature_mapping(self):
        n=3
        arr={'ehr_at_48':np.zeros((n,128)), 'ehr_at_cxr':np.zeros((n,128)),
             'cxr':np.zeros((n,512)),'cxr_age':np.ones(n),
             'anchor_valid':np.ones(n),'ehr_quality':np.zeros((n,5)),
             'cxr_prediction_entropy':np.array([.1,.2,.3]), 'label':np.array([0,1,0])}
        ds=ReferenceData(arr)
        self.assertIn('cxr_entropy',ds.features)
        self.assertNotIn('quality_proxy_normalized',ds.features)
        self.assertNotIn('cxr_prediction_entropy',ds.features)
    def test_reference_frozen_bce(self):
        y=torch.tensor([0.,1.]);out={'logits':torch.tensor([-.5,.7])}
        loss=_loss('frozen_mlp_v2',out,{},y,torch.tensor(1.))
        self.assertTrue(torch.isfinite(loss))
    def test_inference_runs_only_selected_dataset(self):
        class Linear(nn.Module):
            def forward(self,x):return {'logits':x['z'].reshape(-1)}
        class DS(torch.utils.data.Dataset):
            def __len__(self):return 4
            def __getitem__(self,i):return ({'z':torch.tensor(float(i))},torch.tensor(0.))
        p=_infer_probabilities(Linear(),DS(),torch.device('cpu'),2)
        np.testing.assert_allclose(p,1/(1+np.exp(-np.arange(4))),rtol=1e-6)
    def test_one_time_marker_blocks_access(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'stage_c'/'evaluation').mkdir(parents=True)
            c=SimpleNamespace(root=root)
            args=SimpleNamespace(batch_size=128,bootstrap_replicates=2000,bootstrap_seed=4242)
            with patch('p4.evaluate_stage_c.preflight_all',return_value=(c,{}, {},{}, {})):
                with patch('p4.evaluate_stage_c.inference_all') as infer:
                    with self.assertRaises(FileExistsError):run_evaluate(args)
                    infer.assert_not_called()
    def test_output_only_private_generated_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            c=SimpleNamespace(root=Path(tmp))
            paths=evaluation_paths(c)
            self.assertTrue(paths['summary'].is_relative_to(Path(tmp)))
            self.assertNotEqual(paths['started'],paths['complete'])

    def test_synthetic_one_time_complete_report(self):
        import json
        from p4.evaluation_statistics import ALL_MODELS
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            transform=root/'transforms'
            transform.mkdir()
            (transform/'clinical_change_scaler.json').write_text(json.dumps({'change_magnitude_tertiles':[.4,.8]}))
            context=SimpleNamespace(root=root,protocol=SimpleNamespace(fingerprint='synthetic'))
            n=8
            labels=np.array([1,1,0,0,1,0,1,0])
            arrays={'stay_id':np.asarray([f's{i}' for i in range(n)]),
                    'subject_id':np.asarray(['p','p','q','r','s','t','u','v']),
                    'label':labels,
                    'cxr_age':np.array([2,7,15,28,2,7,15,28]),
                    'clinical_change_magnitude':np.array([0,.3,.6,.9,1.2,.1,.5,.9]),
                    'clinical_change_available':np.ones(n),
                    'quality_proxy_any_available':np.ones(n),
                    'quality_proxy_low_reliability':np.array([0,0,0,0,1,1,1,1])}
            pred={name:np.where(labels==1,.85,.15).astype(float) for name in ALL_MODELS}
            args=SimpleNamespace(batch_size=128,bootstrap_replicates=2000,
                                 bootstrap_seed=4242,device='cpu')
            mocked=({'load_representation_cache':lambda c,*,role: arrays})
            with patch('p4.evaluate_stage_c.preflight_all',return_value=(
                        context,{'manifest_sha256':'stage'}, {'seal_sha256':'eval'}, {},mocked)):
                with patch('p4.evaluate_stage_c.inference_all',return_value=pred):
                    with patch('p4.evaluate_stage_c.eval_code_hash',return_value='synthetic-code'):
                        with contextlib.redirect_stdout(io.StringIO()):
                            run_evaluate(args)
            paths=evaluation_paths(context)
            self.assertTrue(paths['started'].exists())
            self.assertTrue(paths['complete'].exists())
            report=json.loads(paths['summary'].read_text())
            self.assertEqual(report['groups']['overall']['stays'],n)
            self.assertNotIn('s1',json.dumps(report))
            with patch('p4.evaluate_stage_c.preflight_all',return_value=(context,{}, {},{}, {})):
                with self.assertRaises(FileExistsError):run_evaluate(args)
if __name__=='__main__':unittest.main()
