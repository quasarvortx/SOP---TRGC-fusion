import unittest
import numpy as np
from p4.evaluation_statistics import (ALL_MODELS, align_predictions, evaluate_aggregate,
                                      metric_values, subgroup_masks, validate_population)

class EvalStatTests(unittest.TestCase):
    def test_reorder_and_match_labels(self):
        p=align_predictions(['s1','s2'],['p','q'],[1,0],['s2','s1'],['q','p'],[0,1],[0.1,0.9])
        np.testing.assert_allclose(p,[0.9,0.1])
        with self.assertRaises(ValueError):
            align_predictions(['s1','s2'],['p','q'],[1,0],['s2','s1'],['q','WRONG'],[0,1],[0.1,0.9])
    def test_duplicate_and_missing_rejected(self):
        with self.assertRaises(ValueError):validate_population(['x','x'],['p','p'],[1,0])
        with self.assertRaises(ValueError):
            align_predictions(['s1','s2'],['p','q'],[1,0],['s1','s3'],['p','q'],[1,0],[0.2,0.3])
    def test_single_class_not_estimated(self):
        self.assertIsNone(metric_values(np.array([0,0]),np.array([.2,.3]))['auroc'])
    def test_subgroup_partition_boundaries(self):
        fields={'cxr_age':np.array([0,6,12,24,48.]),
                'clinical_change_magnitude':np.array([0,0,.5,1,2.]),
                'clinical_change_available':np.array([0,1,1,1,1]),
                'quality_proxy_any_available':np.array([0,1,1,1,1]),
                'quality_proxy_low_reliability':np.array([0,0,1,0,1])}
        masks=subgroup_masks(fields,[.5,1.])
        self.assertEqual(int(masks['age_0_to_6'].sum()),2)
        self.assertTrue(masks['change_unavailable'][0])
    def test_paired_subject_resampling_and_direction(self):
        subjects=['p','p','q','r','s','t','u','v']
        labels=[1,1,0,0,1,0,1,0]
        p=np.array([.9,.8,.1,.2,.8,.1,.9,.2])
        preds={name:p.copy() for name in ALL_MODELS}
        preds['p4_a']=1-p
        fields={'cxr_age':np.array([3,7,13,30,3,7,13,30]),
                'clinical_change_magnitude':np.array([0,.3,.6,.9,1.2,.1,.5,.9]),
                'clinical_change_available':np.ones(8),
                'quality_proxy_any_available':np.ones(8),
                'quality_proxy_low_reliability':np.array([0,0,0,0,1,1,1,1])}
        a=evaluate_aggregate([str(i) for i in range(8)],subjects,labels,preds,fields,[.4,.8],bootstrap_replicates=50)
        b=evaluate_aggregate([str(i) for i in range(8)],subjects,labels,preds,fields,[.4,.8],bootstrap_replicates=50)
        self.assertEqual(a,b)
        self.assertLess(a['groups']['overall']['paired_differences']['p4_a_minus_p4_null']['auroc'],0)
        self.assertEqual(a['groups']['overall']['subjects'],7)
        self.assertIn('excluded_replicates',a['groups']['overall']['bootstrap'])
    def test_no_missing_models(self):
        with self.assertRaises(ValueError):
            evaluate_aggregate(['x','y'],['p','q'],[0,1],{}, {}, [.1,.2],bootstrap_replicates=2)
if __name__=='__main__': unittest.main()
