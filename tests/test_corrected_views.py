import unittest, tempfile, gzip, csv
from pathlib import Path
from datetime import datetime,timedelta
import pandas as pd
from p1r.ehr import VARIABLES,build_stay,fit_preprocessor
from p4e1.availability_extraction import Stay
from p4e1.corrected_views import build_corrected_views,compare_cleaned,exact_cxr_time
from p4e1.streaming import stream_table,read_subject

class CorrectedTests(unittest.TestCase):
    def setUp(self):
        self.start=datetime(2000,1,1);self.anchor=self.start+timedelta(hours=12,microseconds=500000)
        self.stay=Stay('1','10','100',self.start,self.anchor);self.admissions={('1','10'):('100',),('1','11'):('101',)}
        self.map=pd.DataFrame({'itemid':list(range(1,18)),'variable':VARIABLES,'mimic_label':VARIABLES})
        self.ids={v:str(i+1) for i,v in enumerate(VARIABLES)}
    def row(self,chart=1,store=2,value='80',variable='Heart Rate',table='CHARTEVENTS',**changes):
        def ts(h):return (self.start+timedelta(hours=h)).isoformat(sep=' ')
        r={'subject_id':'1','hadm_id':'10','stay_id':'100','itemid':self.ids[variable],'charttime':ts(chart),'storetime':ts(store),'value':value,'valuenum':value,'valueuom':'mL'};r.update(changes);return table,r
    def run_views(self,*rows):return build_corrected_views(rows,self.stay,self.admissions,self.map)
    def test_late_duplicate(self):
        x=self.run_views(self.row(value='80'),self.row(store=49,value='99'))
        self.assertEqual(x['ehr_at_48h'].cleaned['Heart Rate'].tolist(),[80]);self.assertEqual(x['audit']['reasons']['late_storetime'],1)
    def test_independent_duplicate_winner(self):
        x=self.run_views(self.row(value='80'),self.row(store=20,value='99'))
        self.assertEqual(x['ehr_at_48h'].cleaned['Heart Rate'].tolist(),[99]);self.assertEqual(x['ehr_at_cxr'].cleaned['Heart Rate'].tolist(),[80])
    def test_fractional_anchor_boundary(self):
        x=self.run_views(self.row(chart=12,storetime='2000-01-01 12:00:00.500000',value='80'),self.row(chart=12,storetime='2000-01-01 12:00:00.500001',value='99'))
        self.assertEqual(x['ehr_at_cxr'].cleaned['Heart Rate'].tolist(),[80]);self.assertEqual(x['ehr_at_48h'].cleaned['Heart Rate'].tolist(),[99])
    def test_final_boundary(self):
        x=self.run_views(self.row(chart=48,store=48),self.row(chart=48,storetime='2000-01-03 00:00:00.000001',value='99'))
        self.assertEqual(x['ehr_at_48h'].raw.Hours.tolist(),[48]);self.assertEqual(x['ehr_at_48h'].cleaned['Heart Rate'].tolist(),[80]);self.assertFalse(x['audit']['anchor_valid_candidate'])
    def test_lab_recovery(self):
        x=self.run_views(self.row(table='LABEVENTS',stay_id=''));self.assertEqual(x['audit']['recovered_lab'],{'48h':1,'cxr':1})
    def test_conflict(self):
        x=self.run_views(self.row(hadm_id='11'),self.row(stay_id='101'));self.assertTrue(x['audit']['training_blocked_empty_48h']);self.assertEqual(sum(x['audit']['reasons'].values()),2)
    def test_no_observed(self):
        x=self.run_views(self.row(value='900'));v=x['ehr_at_48h'];self.assertEqual(v.audit['episode_rows'],1);self.assertEqual(v.audit['observed_cells'],0);self.assertTrue(x['audit']['training_blocked_empty_48h']);self.assertFalse(v.audit['zero_eligible_rows'])
    def test_empty(self):
        x=self.run_views();self.assertTrue(x['audit']['training_blocked_empty_48h']);self.assertEqual(x['ehr_at_48h'].raw.columns.tolist(),['Hours',*sorted(VARIABLES)])
    def test_na(self):
        x=self.run_views(self.row(value='NA'));self.assertEqual(x['ehr_at_48h'].audit['projected_nonnull_rows'],0);self.assertTrue(x['audit']['training_blocked_empty_48h'])
    def test_categorical_and_numeric(self):
        x=self.run_views(self.row(),self.row(variable='Glascow coma scale eye opening',value='4 Spontaneously'))
        v=x['ehr_at_48h'].cleaned;self.assertEqual(v['Heart Rate'].tolist(),[80]);self.assertEqual(v['Glascow coma scale eye opening'].tolist(),['4 Spontaneously'])
    def test_aggregate_comparison(self):
        a=self.run_views(self.row(value='80'),self.row(chart=3,store=4,value='90'))['ehr_at_48h'].cleaned
        b=self.run_views(self.row(value='99'),self.row(chart=4,store=5,value='90'))['ehr_at_48h'].cleaned
        self.assertEqual(compare_cleaned(a,b),dict(removed_cells=1,added_cells=1,changed_common_cells=1,unchanged_common_cells=0,removed_times=1,added_times=1))
    def test_exact_cxr_parser(self):
        self.assertEqual(exact_cxr_time('20000101','120000.5'),self.anchor)
        self.assertEqual(exact_cxr_time('20000101','1234.000001'),datetime(2000,1,1,0,12,34,1))
        for t in ['120000.1234567','250000','12:00:00','NaN']:
            with self.assertRaises(ValueError):exact_cxr_time('20000101',t)
    def test_table_order(self):
        with self.assertRaises(ValueError):self.run_views(self.row(table='LABEVENTS'),self.row())
    def test_fit_and_tensor(self):
        a=self.run_views(self.row(chart=1,store=2,value='80'),self.row(chart=3,store=20,value='100'))
        b=self.run_views(self.row(value='200'))
        data={'fit':a['ehr_at_48h'].raw,'monitor':b['ehr_at_48h'].raw,'anchor':a['ehr_at_cxr'].raw}
        m=pd.DataFrame({'stay_id':[100,101],'split':['train','monitor'],'ehr_path':['fit','monitor']})
        fit=fit_preprocessor(m,episode_loader=data.__getitem__);self.assertEqual(fit['numeric_stats']['Heart Rate']['mean'],90)
        row=pd.Series(dict(stay_id=100,subject_id=1,label=0,cxr_hour=12,cxr_age=36,cxr_path='synthetic',ehr_path='fit'))
        t=build_stay(row,fit,episode_loader=data.__getitem__);idx=VARIABLES.index('Heart Rate');self.assertEqual(t['values'][:,idx].tolist(),[-1.,1.]);self.assertAlmostEqual(float(t['delta'][1,idx]),2/48)
        row['ehr_path']='anchor';t=build_stay(row,fit,episode_loader=data.__getitem__);self.assertEqual(t['values'][:,idx].tolist(),[-1.])
    def test_stream_roundtrip_and_cap(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);sp=p/'sp';sp.mkdir();q=p/'raw.csv.gz';rows=[self.row()[1],self.row(value='a,"b"\nc')[1],self.row(subject_id='2')[1]]
            with gzip.open(q,'wt',newline='',encoding='utf-8') as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
            r=stream_table(q,'CHARTEVENTS',{'1'},set(self.ids.values()),sp,1,100000);self.assertEqual((r['rows_scanned'],r['selected_rows']),(3,2));self.assertEqual(r['bytes_written'],(sp/'1.csv').stat().st_size)
            actual=list(read_subject(sp/'1.csv'));self.assertEqual(actual[1][1]['value'],'a,"b"\nc');self.assertEqual(actual[0][1]['storetime'],rows[0]['storetime']);self.assertEqual(actual[0][0],'CHARTEVENTS')
            with self.assertRaises(RuntimeError):stream_table(q,'CHARTEVENTS',{'1'},set(self.ids.values()),sp,1,0)
