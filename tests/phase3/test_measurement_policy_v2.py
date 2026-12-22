import unittest
from itertools import permutations
from datetime import datetime,timedelta,timezone
from dataclasses import replace
from scripts.phase3.preprocessing.measurement_policy_v2 import *
T=datetime(2026,1,1,12); A=T-timedelta(hours=2); C=T+timedelta(hours=1)
def row(v, *, s='ART',m='arterial',d='a',r=T,u='mmHg'):
    return Observation('SYNTH','BP',T,r,s,m,d,v,u)
def resolve(rows):return resolve_group(rows,admission=A,cutoff=C,canonical_unit='mmHg')
class DuplicateTests(unittest.TestCase):
    def test_cross_method_conflicts_all_orders(self):
        rows=[row(90),row(80,s='CUFF',m='noninvasive',d='b',r=C),row(90,s='ART2',d='c')]
        outcomes=[resolve(p) for p in permutations(rows)]
        self.assertTrue(all(a==outcomes[0] for a in outcomes))
        self.assertEqual(outcomes[0].reason,'UNRESOLVED_CONFLICT_MASKED')
        self.assertIsNone(outcomes[0].value)
        self.assertEqual(outcomes[0].distinct_values,2)
    def test_agreement_across_sources(self):
        a=resolve([row(80),row(80,s='CUFF',m='noninvasive',d='b')])
        self.assertEqual(a.value,80)
        self.assertEqual(len(a.provenance),2)
    def test_same_method_and_same_item_conflict(self):
        for rr in ([row(80),row(90)],[row(80),row(90,s='ART2')]):
            self.assertIsNone(resolve(rr).value)
    def test_time_conditions(self):
        r=resolve([row(80),row(99,r=C+timedelta(seconds=1)),row(99,r=None),row(99,r=T-timedelta(seconds=1))])
        self.assertEqual((r.value,r.eligible_rows,r.timing_excluded),(80,1,3))
        self.assertEqual(resolve([row(80,r=C)]).value,80)
    def test_pre_admission(self):
        q=replace(row(80),measured_at=A-timedelta(seconds=1))
        self.assertEqual(resolve([q]).timing_excluded,1)
    def test_invalid_values_and_unvalidated_units(self):
        r=resolve([row(80),row(91,u=None),row(float('nan')),row(True),row(None)])
        self.assertEqual((r.value,r.invalid_rows),(80,4))
    def test_group_safety(self):
        with self.assertRaises(ValueError):resolve([row(80),replace(row(80),stay='OTHER')])
        with self.assertRaises(ValueError):resolve([row(80),replace(row(80),variable='OTHER')])
        with self.assertRaises(ValueError):resolve([row(80),replace(row(80),measured_at=C)])
    def test_mixed_clock(self):
        with self.assertRaises(ValueError):resolve([row(80,r=T.replace(tzinfo=timezone.utc))])
class UnitTests(unittest.TestCase):
    def test_explicit_conversion(self):
        a=fio2(40,'%',source='x');b=fio2(.4,'fraction',source='x')
        self.assertEqual(a.value,b.value);self.assertTrue(a.percent_conversion);self.assertFalse(b.percent_conversion)
    def test_missing_unverified_dictionary(self):
        for u in (None,'None',''):
            self.assertEqual(fio2(40,u,source='CHARTEVENTS:223835',dictionary_unit='%').outcome,'UNRESOLVED_UNIT')
    def test_verified_dictionary_and_conflict(self):
        self.assertEqual(fio2(40,None,source='x',dictionary_unit='%',dictionary_verified=True).value,.4)
        self.assertEqual(fio2(40,'%',source='x',dictionary_unit='fraction',dictionary_verified=True).outcome,'UNIT_CONFLICT')
    def test_magnitude_isolated(self):
        for x,v in ((40,.4),(.4,.4)):
            a=fio2(x,None,source='CHARTEVENTS:223835',dictionary_unit='None',magnitude_sensitivity=True)
            self.assertEqual((a.value,a.unit_basis),(v,'MAGNITUDE_SENSITIVITY_ONLY'))
            self.assertIsNone(fio2(x,None,source='OTHER',magnitude_sensitivity=True).value)
            self.assertIsNone(fio2(x,'bad',source='CHARTEVENTS:223835',magnitude_sensitivity=True).value)
        self.assertIsNone(fio2(5,None,source='CHARTEVENTS:223835',magnitude_sensitivity=True).value)
    def test_clip_and_discard_events(self):
        a=fio2(20,'%',source='x');b=fio2(19,'%',source='x');c=fio2(105,'%',source='x')
        self.assertEqual((a.outcome,a.value,a.percent_conversion),('CLIPPED',.21,True))
        self.assertEqual((b.outcome,b.value,b.percent_conversion),('MASKED_OUTLIER',None,True))
        self.assertEqual((c.outcome,c.value),('CLIPPED',1.0))
    def test_invalid_numeric(self):
        for v in ('bad',float('nan'),True, float('inf')):
            self.assertEqual(fio2(v,'%',source='x').outcome,'NONNUMERIC')
if __name__=='__main__':unittest.main(verbosity=2)
