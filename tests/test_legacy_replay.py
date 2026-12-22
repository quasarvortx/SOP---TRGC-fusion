import unittest
import pandas as pd
from io import StringIO
from p4e1.legacy_replay import legacy_validate,legacy_subject,compare_window,FIELDS

class LegacyTests(unittest.TestCase):
    def setUp(self):
        self.stays=pd.DataFrame({'subject_id':[1,1],'hadm_id':[10,11],'stay_id':[100,101],'intime':['2000-01-01 00:00:00','2000-01-05 00:00:00'],'outtime':['2000-01-03 12:00:00','2000-01-07 12:00:00']})
        self.events=pd.DataFrame([[1,10,100,'2000-01-01 01:00:00',7,80,80],[1,10,None,'2000-01-01 02:00:00',7,90,90],[1,10,101,'2000-01-01 03:00:00',7,91,91],[1,99,100,'2000-01-01 04:00:00',7,92,92],[1,10,100,'2000-01-01 01:00:00',7,85,85]],columns=FIELDS)
        self.mapping=pd.DataFrame({'itemid':[7],'variable':['Heart Rate'],'mimic_label':['HR']})
    def test_validate(self):
        a=legacy_validate(self.events,self.stays)
        self.assertEqual(len(a),3);self.assertEqual(set(a.stay_id),{100});self.assertEqual(list(a.value),[80,90,85])
    def test_nonunique(self):
        with self.assertRaises(ValueError):legacy_validate(self.events,pd.concat([self.stays,self.stays]))
    def test_authentic_pipeline(self):
        a=legacy_subject(self.events.to_csv(index=False),self.stays,self.mapping,validated=True)
        b=legacy_subject(self.events.to_csv(index=False),self.stays,self.mapping,validated=False)
        self.assertEqual(list(a[100]['Heart Rate']),[85,90]);self.assertEqual(list(b[100]['Heart Rate']),[85,90,91,92]);self.assertIn(101,b);self.assertNotIn(101,a)
    def test_window(self):
        a=pd.DataFrame({'Hours':[0.,48.,49.],'x':[1.,None,3.]})
        self.assertTrue(compare_window(a,a.iloc[:2])['exact'])
        b=a.copy();b.loc[1,'x']=4.
        r=compare_window(a,b);self.assertFalse(r['exact']);self.assertEqual(r['missingness_mismatches'],1)
    def test_order(self):
        a=pd.DataFrame({'Hours':[1.,2.],'x':[1.,2.]})
        self.assertEqual(compare_window(a,a.iloc[::-1])['time_mismatches'],2)
    def test_no_tolerance(self):
        a=pd.DataFrame({'Hours':[1.],'x':[1.]});b=a.copy();b.loc[0,'x']+=1e-12
        self.assertFalse(compare_window(a,b)['exact'])
    def test_schema_and_length(self):
        a=pd.DataFrame({'Hours':[1.],'x':[1.]})
        self.assertFalse(compare_window(a,a.rename(columns={'x':'y'}))['exact']);self.assertFalse(compare_window(a,a.iloc[:0])['exact'])
