#!/usr/bin/env python3
"""Synthetic-only scientific correctness checks. No clinical data and no I/O outputs."""
from __future__ import annotations
import importlib.util
import os
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, log_loss

# On user's Windows repository, import the original P4 metrics. The fallback
# exists ONLY so the tests can run in a separate clean synthetic environment.
repo = os.environ.get("TRCG_REPO")
if repo and (Path(repo) / "p4" / "evaluation_statistics.py").is_file():
    sys.path.insert(0, repo)
else:
    p4 = types.ModuleType("p4")
    p4.__path__ = []
    stats = types.ModuleType("p4.evaluation_statistics")
    def metric_values(y, p):
        y = np.asarray(y, dtype=int)
        p = np.asarray(p, dtype=float)
        return {"auroc": float(roc_auc_score(y, p)),
                "auprc": float(average_precision_score(y, p)),
                "brier": float(np.mean((y-p)**2)),
                "log_loss": float(log_loss(y, p, labels=[0,1]))}
    stats.metric_values = metric_values
    sys.modules["p4"] = p4
    sys.modules["p4.evaluation_statistics"] = stats

src = Path(__file__).with_name("TRCG_PHASE2_TASK4_STATISTICS_CALIBRATION_V1.py")
spec = importlib.util.spec_from_file_location("task4_phase2_v1", src)
m = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = m
spec.loader.exec_module(m)


def synthetic_runs():
    # Exactly 2944 stays, 2648 grouped patients, 442 positive labels.
    subjects = np.array([f"id{i:05d}" for i in range(2648)] +
                        [f"id{i:05d}" for i in range(296)])
    folds = np.array([2 + (i%3) for i in range(2648)] + [2 + (i%3) for i in range(296)])
    y = np.zeros(2944, dtype=int)
    y[:442] = 1
    stays = np.array([f"stay{i:05d}" for i in range(2944)])
    runs = []
    for fold in m.FOLDS:
        mask = (folds == fold)
        for seed in m.SEEDS:
            for model in m.MODELS:
                # No model selection/data-dependent fit. Synthetic only.
                probs = .08 + .64 * y[mask] + (m.MODELS.index(model) * .018) + (seed - 42)*.001
                runs.append(types.SimpleNamespace(
                    seed=seed, fold=fold, model=model,
                    stays=stays[mask], subjects=subjects[mask], labels=y[mask],
                    calibrated_probabilities=np.clip(probs, .01, .99),
                    raw_probabilities=np.clip(probs+.04, .01, .99),
                ))
    return runs


class Tests(unittest.TestCase):
    def test_holm_monotone_original_order(self):
        a = m.holm_adjust([.04, .01, .02])
        np.testing.assert_allclose(a, [.04, .03, .04], atol=1e-12)

    def test_holm_conservative_ties(self):
        np.testing.assert_allclose(m.holm_adjust([.01, .01, .9]), [.03, .03, .9])

    def test_holm_rejects_invalid(self):
        for values in ([float('nan')], [1.01], [-.01], []):
            with self.assertRaises(ValueError): m.holm_adjust(values)

    def test_subjects_with_repeated_stays_same_fold(self):
        self.assertEqual(len(m.grouped_subjects([2,2,3], ['a','a','b'])), 2)

    def test_crossfold_subject_rejected(self):
        with self.assertRaises(ValueError):
            m.grouped_subjects([2,3], ['same','same'])

    def test_cluster_bootstrap_identical_models_p_one(self):
        runs=synthetic_runs()
        v=m.aligned_runs(runs)
        for model in m.MODELS:
            v['pred']['calibrated'][model]=v['pred']['calibrated']['ehr'].copy()
        r=m.centered_bootstrap_family(v,n=31,seed=7)
        self.assertEqual(len(r),24)
        self.assertTrue(all(row['centered_bootstrap_p_two_sided_approximate']==1.0 for row in r))
        self.assertTrue(all(row['paired_cluster_bootstrap_ci_lower']==0.0 for row in r))

    def test_cluster_bootstrap_deterministic(self):
        runs=synthetic_runs()
        v=m.aligned_runs(runs)
        self.assertEqual(m.centered_bootstrap_family(v,n=25,seed=20),
                         m.centered_bootstrap_family(v,n=25,seed=20))

    def test_calibration_diagnostic_invalid(self):
        with self.assertRaises(ValueError):
            m.calibration_diagnostic([0,0], [.2,.4])

    def test_calibration_diagnostic_slope_near_one_on_generated_data(self):
        rng=np.random.default_rng(17)
        p=rng.uniform(.03,.95,30000)
        y=rng.binomial(1,p)
        c=m.calibration_diagnostic(y,p)
        self.assertLess(abs(c['intercept']), .09)
        self.assertLess(abs(c['slope']-1), .09)

    def test_realistic_54_run_alignment_and_grouped_stays(self):
        runs=synthetic_runs()
        v=m.aligned_runs(runs)
        self.assertEqual((len(v['stays']),len(set(v['subjects'].tolist())),int(v['labels'].sum())),
                         (2944,2648,442))
        self.assertEqual(set(v['pred']), {'calibrated','raw'})
        self.assertEqual(len(runs), 54)

    def test_missing_model_seed_fails_closed(self):
        with self.assertRaises(ValueError): m.aligned_runs(synthetic_runs()[:-1])

    def test_model_probability_misalignment_fails_closed(self):
        runs=synthetic_runs()
        runs[0].labels[0] = 1-runs[0].labels[0]
        with self.assertRaises(ValueError): m.aligned_runs(runs)

    def test_sealed_anchor_detection(self):
        runs=synthetic_runs()
        v=m.aligned_runs(runs)
        seal={"pooled":{model:{scale:m.metric_values(v['labels'],v['pred'][scale][model])
                              for scale in m.SCALES} for model in m.MODELS}}
        self.assertTrue(m.validate_sealed(seal,v))
        seal['pooled']['ehr']['calibrated']['auroc']-=.01
        with self.assertRaises(ValueError): m.validate_sealed(seal,v)

    def test_calibration_cluster_bootstrap_small(self):
        runs=synthetic_runs()
        v=m.aligned_runs(runs)
        result=m.calibration_bootstrap(v, 'ehr', replicates=13, seed=2)
        self.assertEqual(result['valid_replicates'] + result['skipped_replicates'],13)
        self.assertEqual(len(result['slope_ci_95pct']),2)

    def test_summaries_have_complete_schedule(self):
        runs=synthetic_runs()
        v=m.aligned_runs(runs)
        r=m.summaries(runs,v)
        self.assertEqual(len(r['per_fold_seed']),108)
        self.assertEqual(len(r['per_fold_seed_averaged']),36)
        self.assertEqual(len(r['per_seed_pooled']),36)
        self.assertEqual(len(r['pooled_seed_averaged']),12)

    def test_protocol_explicit_and_output_nonoverwrite(self):
        c=m.protocol_config()
        self.assertEqual(c['family_size'],24)
        self.assertEqual(c['bootstrap_replicates'],1999)
        self.assertEqual(c['calibration_bootstrap_replicates'],499)
        self.assertTrue(c['outer_test_previously_inspected'])
        self.assertNotIn('p5/generated',str(m.OUTDIR))


if __name__=='__main__':
    unittest.main(verbosity=2)
