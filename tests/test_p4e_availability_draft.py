import unittest
from datetime import datetime
from p4e1.availability_extraction import Stay, classify, partition, legacy_project, timestamp

class TestPolicy(unittest.TestCase):
    def setUp(self):
        self.s = Stay('1','2','3', datetime(2100,1,1), datetime(2100,1,2))
        self.a = {('1','2'): ('3',)}
        self.items = frozenset({'10'})
        self.r = dict(subject_id='1',hadm_id='2',stay_id='3',itemid='10',
                      charttime='2100-01-01 12:00:00',storetime='2100-01-01 13:00:00',value='80',valuenum='80')
    def c(self, table='CHARTEVENTS', **changes):
        return classify(dict(self.r, **changes), table, self.s, self.a, self.items)
    def test_both(self):
        self.assertTrue(self.c().at_cxr)
    def test_admission_equality(self):
        self.assertTrue(self.c(charttime='2100-01-01 00:00:00',storetime='2100-01-01 00:00:00').at_cxr)
    def test_48_boundary(self):
        self.assertTrue(self.c(charttime='2100-01-03 00:00:00',storetime='2100-01-03 00:00:00').at_48h)
        self.assertFalse(self.c(storetime='2100-01-03 00:00:00.000001').at_48h)
    def test_cxr_boundary(self):
        self.assertTrue(self.c(storetime='2100-01-02 00:00:00').at_cxr)
        d=self.c(storetime='2100-01-02 00:00:00.000001'); self.assertTrue(d.at_48h); self.assertFalse(d.at_cxr)
    def test_pre_icu(self):
        self.assertEqual(self.c(charttime='2099-12-31 23:59:59').reason,'chart_outside_window')
    def test_missing_store(self):
        self.assertEqual(self.c(storetime='').reason,'missing_storetime')
    def test_invalid_store(self):
        self.assertEqual(self.c(storetime='not-a-date').reason,'invalid_storetime')
        self.assertIsNone(timestamp('2100-01-01'))
        self.assertIsNone(timestamp('2100-01-01T00:00:00+00:00'))
        self.assertIsNone(timestamp('2100-01-01 00:00:00.0000001'))
    def test_before_chart(self):
        self.assertEqual(self.c(storetime='2100-01-01 11:59:59').reason,'store_before_chart')
    def test_association(self):
        self.assertEqual(self.c(subject_id='9').reason,'subject_mismatch')
        self.assertEqual(self.c(hadm_id='9').reason,'admission_mismatch_or_missing')
        self.assertEqual(self.c(stay_id='9').reason,'stay_mismatch_or_missing')
    def test_lab_recovery(self):
        self.assertTrue(self.c('LABEVENTS',stay_id='').recovered_lab_stay)
        self.assertFalse(self.c(stay_id='').at_48h)
        self.a[('1','2')]=('3','4')
        self.assertEqual(self.c('LABEVENTS',stay_id='').reason,'admission_mapping_not_unique_or_inconsistent')
    def test_late_duplicate(self):
        late=dict(self.r,storetime='2100-01-03 00:00:01',value='120')
        both, anchor, counts=partition([('CHARTEVENTS',late),('CHARTEVENTS',self.r)],self.s,self.a,self.items)
        self.assertEqual(both,[('CHARTEVENTS',self.r)]); self.assertEqual(anchor,both)
        self.assertEqual(sum(counts.values()),2)
    def test_independent_duplicate_sets(self):
        later=dict(self.r,storetime='2100-01-02 00:00:01',value='120')
        both, anchor, counts=partition([('CHARTEVENTS',later),('CHARTEVENTS',self.r)],self.s,self.a,self.items)
        self.assertEqual(len(both),2); self.assertEqual(anchor,[('CHARTEVENTS',self.r)])
    def test_empty(self):
        self.assertEqual(partition([],self.s,self.a,self.items),([],[],{}))
    def test_unmapped(self):
        self.assertFalse(self.c(itemid='11').at_48h)
    def test_legacy_projection(self):
        out=legacy_project('OUTPUTEVENTS',dict(self.r,valueuom='mL'))
        self.assertEqual(out['valuenum'],'mL'); self.assertNotIn('storetime',out)
        self.assertEqual(legacy_project('CHARTEVENTS',self.r)['valuenum'],'80')
    def test_missing_schema(self):
        row=dict(self.r); del row['storetime']
        with self.assertRaises(ValueError): classify(row,'CHARTEVENTS',self.s,self.a,self.items)
    def test_invalid_anchor(self):
        with self.assertRaises(ValueError): Stay('1','2','3',datetime(2100,1,1),datetime(2100,1,4))

if __name__ == '__main__': unittest.main()
