#!/usr/bin/env python3
"""P6B3 synthetic-only adapter. No clinical execution CLI, no manifest write,
no raw-event path or model loading. Requires separately reviewed future driver.
Only genuine authenticated R2/P1R source is projected; no dummy CXR in adapter.
"""
from __future__ import annotations
import argparse, ast, csv, datetime as dt, gzip, hashlib, importlib.util, json, sys, tempfile, traceback, zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import pandas as pd
import numpy as np

PROTOCOL_SHA='1c09c31f654508eea0ac663125f1127d35b7a00ea8be0aa59f98f9e796aff245'
COHORT_SHA='12a93d42f7de22888ae6e1b89fdc9971aa2db23aa6aaf18bdee02ad8d0e18b67'
STATS_SHA='9d8e7d86620ca982e91662a9929e045e38fd9b121198223dc0e9156bf38fee5f'
STAGE='setup'

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def need(x,tag):
    if not x:raise RuntimeError(tag)
def pin(p,h):
    need(Path(p).is_file() and not Path(p).is_symlink() and sha(p)==h,'pin:'+Path(p).name)
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def canon(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def module(name,p):
    spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m

def function_ast(path,name):
    tree=ast.parse(Path(path).read_text(encoding='utf-8-sig'))
    nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name]
    need(len(nodes)==1,'function_shape');return nodes[0]
def compile_projected(node,globals_,name):
    # Called only with authenticated source and a fixed verified AST edit.
    node.name=name
    scope=dict(globals_);exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),'<pinned_projection>','exec',flags=__future_annotations_flag()),scope)
    return scope[name]
def __future_annotations_flag():
    import __future__
    return __future__.annotations.compiler_flag

@dataclass(frozen=True)
class EHRStay:
    subject_id:str
    hadm_id:str
    stay_id:str
    intime:dt.datetime
    def __post_init__(self):
        from p4e1.availability_extraction import identifier
        need(all(identifier(x) for x in (self.subject_id,self.hadm_id,self.stay_id)),'invalid_identity')
        need(isinstance(self.intime,dt.datetime) and self.intime.tzinfo is None,'invalid_intime')
    @property
    def cutoff(self):return self.intime+dt.timedelta(hours=48)

@dataclass(frozen=True)
class EHRDecision:
    reason:str
    at_48h:bool=False
    recovered_lab_stay:bool=False

def classifier(availability):
    """Use unchanged authenticated R2 decision prefix; remove only anchor branch.
    Normalize two eligible reason codes into eligible_48h (no anchor exists).
    """
    node=function_ast(availability.__file__,'classify')
    need(ast.dump(node.body[-2],include_attributes=False)==ast.dump(ast.parse('at_cxr = store <= stay.cxr_time').body[0],include_attributes=False),'classifier_anchor_assignment')
    expected=ast.parse("return Decision('eligible_both' if at_cxr else 'eligible_48h_only', True, at_cxr, recovered)").body[0]
    need(ast.dump(node.body[-1],include_attributes=False)==ast.dump(expected,include_attributes=False),'classifier_anchor_return')
    node.body[-2:]=ast.parse("return EHRDecision('eligible_48h', True, recovered)").body
    for n in ast.walk(node):
        if isinstance(n,ast.Name) and n.id=='Decision':n.id='EHRDecision'
    for a in node.args.args:
        if a.arg=='stay':a.annotation=ast.Name(id='EHRStay',ctx=ast.Load())
    node.returns=ast.Name(id='EHRDecision',ctx=ast.Load())
    need(not any(isinstance(n,ast.Attribute) and n.attr=='cxr_time' for n in ast.walk(node)),'anchor_dependency')
    return compile_projected(node,{**vars(availability),'EHRDecision':EHRDecision,'EHRStay':EHRStay},'classify_48h')

def tensor_builder(ehr):
    """Exact build_stay body except its three returned CXR metadata fields."""
    node=function_ast(ehr.__file__,'build_stay');ret=node.body[-1]
    need(isinstance(ret,ast.Return) and isinstance(ret.value,ast.Dict),'tensor_return_shape')
    keys=ret.value.keys;values=ret.value.values
    remove={'cxr_hour','cxr_age','cxr_path'}
    need({k.value for k in keys if isinstance(k,ast.Constant)}>=remove,'tensor_metadata_keys')
    pairs=[(k,v) for k,v in zip(keys,values) if not(isinstance(k,ast.Constant) and k.value in remove)]
    ret.value.keys=[k for k,v in pairs];ret.value.values=[v for k,v in pairs]
    need(not any(isinstance(n,ast.Constant) and isinstance(n.value,str) and n.value in remove for n in ast.walk(node)),'tensor_anchor_dependency')
    return compile_projected(node,vars(ehr),'build_ehr_only_stay')

def admissions_index(stays):
    """Full administrative inventory; never index only retained candidates."""
    from p4e1.availability_extraction import identifier
    cols=['subject_id','hadm_id','stay_id']
    need(set(cols)<=set(stays.columns) and stays.stay_id.is_unique,'inventory_schema')
    need(all(identifier(v) for r in stays[cols].itertuples(index=False,name=None) for v in r),'inventory_identity')
    return {k:tuple(f.stay_id) for k,f in stays.groupby(['subject_id','hadm_id'],sort=False)}

def candidate_manifest(test_list,all_stays,exact_ap_ids,development_subjects,cohort,expected=None):
    """Pure manifest projection, no IO. Caller must authenticate complete metadata
    and exact AP set using P6B1 algorithm; expected pins enforced by future driver.
    """
    from p4e1.availability_extraction import timestamp
    need(list(test_list.columns)==['stay','period_length','stay_id','y_true'] and test_list.stay_id.is_unique,'list_schema')
    full=admissions_index(all_stays)
    t=test_list.merge(all_stays,on='stay_id',how='left',validate='one_to_one')
    need(t.subject_id.notna().all() and t.stay.str.split('_').str[0].eq(t.subject_id).all(),'list_identity')
    need(not(set(t.subject_id)&set(development_subjects)),'development_overlap')
    y=pd.to_numeric(t.y_true,errors='coerce');source=pd.to_numeric(t.mortality_inhospital,errors='coerce')
    need(y.isin([0,1]).all() and y.eq(source).all(),'label_lineage')
    need(set(exact_ap_ids)<=set(t.stay_id),'ap_set_scope')
    t['y_true']=y.astype(int);rows=[];exclude=Counter();ambiguity=Counter()
    for r in t.loc[~t.stay_id.isin(exact_ap_ids)].sort_values('stay_id').itertuples(index=False):
        decision=cohort.classify_outcome(intime=r.intime,outtime=r.outtime,dischtime=r.dischtime,deathtime=r.deathtime,dod_raw=r.dod,source_label=int(r.y_true),cutoff_hours=48.)
        exclude.update(decision['exclusion_reasons']);ambiguity.update(decision['ambiguities'])
        if not decision['eligible']:continue
        s=EHRStay(r.subject_id,r.hadm_id,r.stay_id,timestamp(r.intime))
        need(full[(s.subject_id,s.hadm_id)]==(s.stay_id,),'admission_not_unique')
        rows.append({'stay_id':s.stay_id,'subject_id':s.subject_id,'hadm_id':s.hadm_id,'intime':s.intime.isoformat(sep=' '),'label':int(r.y_true),'primary': 'date_only_dod_not_orderable_at_prediction' not in decision['ambiguities']})
    def inventory(rs):return {'stays':len(rs),'subjects':len({r['subject_id'] for r in rs}),'deaths':sum(r['label'] for r in rs),'membership_sha256':canon(sorted((r['stay_id'],r['subject_id'],r['label']) for r in rs))}
    audit={'primary':inventory([r for r in rows if r['primary']]),'sensitivity':inventory(rows),'excluded_nonexclusive':dict(exclude),'ambiguities_nonexclusive':dict(ambiguity)}
    if expected is not None:
        need(all(audit[k]==expected[k] for k in ('primary','sensitivity')),'membership_pin')
    return rows,full,audit

def view_48h(rows,stay,admissions,mapping,classify):
    from p4e1.availability_extraction import TABLES
    from p4e1.corrected_views import _frame
    items=frozenset(str(int(x)) for x in mapping.itemid)
    need(admissions.get((stay.subject_id,stay.hadm_id))==(stay.stay_id,),'admission_not_unique')
    final=[];counts=Counter();recovered=0;previous=-1
    for table,row in rows:
        need(table in TABLES,'table');order=TABLES.index(table);need(order>=previous,'table_order');previous=order
        d=classify(row,table,stay,admissions,items);counts[d.reason]+=1
        if d.at_48h:final.append((table,row));recovered+=int(d.recovered_lab_stay)
    view=_frame(final,stay,stay.cutoff,mapping)
    return view,{'reasons':dict(counts),'recovered_lab':recovered,'blocked_empty':view.audit['zero_observed_cells']}

def require_usable(view):
    need(view.audit['episode_rows']>0 and view.audit['observed_cells']>0 and not view.audit['zero_observed_cells'],'empty_episode_requires_review')


def self_test(exact,cohort,episode,tensor):
    import p4e1.availability_extraction as av
    from p4e1.corrected_views import build_corrected_views
    from p4e1.streaming import stream_table,read_subject
    import p1r.ehr as ehr
    import torch
    classify=classifier(av);build=tensor_builder(ehr);checks={};start=dt.datetime(2100,1,1)
    s=EHRStay('1','10','100',start);adm={('1','10'):('100',)}
    mapping=pd.DataFrame({'itemid':range(1,18),'variable':ehr.VARIABLES,'mimic_label':ehr.VARIABLES});ids={v:str(i+1) for i,v in enumerate(ehr.VARIABLES)};items=frozenset(ids.values())
    def row(chart=1,store=2,value='80',variable='Heart Rate',table='CHARTEVENTS',**kw):
        def ts(h):return (start+dt.timedelta(hours=h)).isoformat(sep=' ')
        r={'subject_id':'1','hadm_id':'10','stay_id':'100','itemid':ids[variable],'charttime':ts(chart),'storetime':ts(store),'value':value,'valuenum':value,'valueuom':'mL'};r.update(kw);return table,r
    def reject(fn):
        try:fn()
        except (ValueError,RuntimeError,KeyError):return
        raise AssertionError('negative_gate_failed')
    def normalized(d):return ('eligible_48h' if d.at_48h else d.reason,d.at_48h,d.recovered_lab_stay)
    def actual(d):return (d.reason,d.at_48h,d.recovered_lab_stay)
    cases=[row(),row(chart=0,store=0),row(chart=48,store=48),row(chart=48,storetime='2100-01-03 00:00:00.000001'),row(chart=-1),row(chart=49,store=49),row(store=0),row(storetime=''),row(storetime='2100-01-01'),row(storetime='2100-01-01 02:00:00.0000001'),row(charttime='bad'),row(subject_id='2'),row(hadm_id='11'),row(stay_id='101'),row(itemid='999'),row(value=''),row(table='LABEVENTS',stay_id=''),row(stay_id=''),row(value='NA'),row(value='900'),row(table='OUTPUTEVENTS'),row(table='OUTPUTEVENTS',stay_id='')]
    # Independent anchors in reference are synthetic only, never passed to adapter.
    n=0
    for hrs in (0,12,48):
        paired=av.Stay('1','10','100',start,start+dt.timedelta(hours=hrs))
        for t,r in cases:
            for a in (adm,{}, {('1','10'):('100','101')}):
                need(actual(classify(r,t,s,a,items))==normalized(av.classify(r,t,paired,a,items)),'classifier_parity');n+=1
        # Cross product of chart/store times around endpoints and anchor.
        for c in (-1,0,1,12,47,48,49):
            for st in (-1,0,1,12,47,48,49):
                t,r=row(chart=c,store=st);need(actual(classify(r,t,s,adm,items))==normalized(av.classify(r,t,paired,adm,items)),'time_parity');n+=1
    checks['classifier_parity']=True
    casesets=[[],[row(value='900')],[row(value='NA')],[row(value='80'),row(store=49,value='99')],[row(value='80'),row(store=20,value='99')],[row(chart=48,store=48),row(chart=48,storetime='2100-01-03 00:00:00.000001',value='99')],[row(),row(variable='Glascow coma scale eye opening',value='4 Spontaneously')],[row(value='80'),row(table='LABEVENTS',stay_id='',chart=3,store=4,value='100')],[row(hadm_id='11'),row(stay_id='101')],[row(chart=1,store=2,value='80'),row(chart=2,store=3,value='900')],[row(table='OUTPUTEVENTS',chart=2,store=3),row(chart=4,store=5,value='100'),row(table='LABEVENTS',stay_id='',chart=6,store=7,value='90')]]
    count=0;good=[];empty_count=0
    for rs in casesets:
        v,a=view_48h(rs,s,adm,mapping,classify)
        for hrs in (0,12,48):
            original=build_corrected_views(rs,av.Stay('1','10','100',start,start+dt.timedelta(hours=hrs)),adm,mapping)
            ref=original['ehr_at_48h'];pd.testing.assert_frame_equal(v.raw,ref.raw,check_exact=True);pd.testing.assert_frame_equal(v.cleaned,ref.cleaned,check_exact=True);need(v.audit==ref.audit,'cleaning_audit_parity')
            rr=Counter(original['audit']['reasons']);rr['eligible_48h']=rr.pop('eligible_both',0)+rr.pop('eligible_48h_only',0)
            need(Counter(a['reasons'])==rr and a['recovered_lab']==original['audit']['recovered_lab'].get('48h',0),'reason_audit_parity');count+=1
        blob=episode.checked_payload(v);pd.testing.assert_frame_equal(episode.unpack_frame(blob),v.raw,check_exact=True)
        if a['blocked_empty']:reject(lambda:require_usable(v));empty_count+=1
        else:require_usable(v);good.append(v)
    need(empty_count==4 and len(good)==7,'empty_inventory');checks['view_parity']=True;checks['empty_view_gate']=True;checks['payload_roundtrip']=True
    reject(lambda:view_48h([row(table='LABEVENTS'),row()],s,adm,mapping,classify));reject(lambda:view_48h([],s,{('1','10'):('100','101')},mapping,classify));reject(lambda:classify({},'CHARTEVENTS',s,adm,items));checks['invalid_schema_order_admission_rejected']=True
    # Authentic fit only on fabricated source, never actual fit or inference.
    data={'fit':good[3].raw,'monitor':good[-1].raw};m=pd.DataFrame({'stay_id':[100,101],'split':['train','monitor'],'ehr_path':['fit','monitor']});fitted=ehr.fit_preprocessor(m,episode_loader=data.__getitem__)
    fields=['times','normalized_time','values','categories','mask','delta'];tc=0
    for v in good:
        identity=pd.Series(dict(stay_id=100,subject_id=1,label=0,ehr_path='fixture'))
        original=identity.copy();original['cxr_hour']=12.;original['cxr_age']=36.;original['cxr_path']='synthetic_reference_only'
        a=build(identity,fitted,episode_loader=lambda _:v.raw);b=ehr.build_stay(original,fitted,episode_loader=lambda _:v.raw)
        need(set(a)==set(b)-{'cxr_hour','cxr_age','cxr_path'},'tensor_schema')
        for k in fields:need(torch.equal(a[k],b[k]) and a[k].dtype==b[k].dtype,'tensor_parity');tc+=1
        tensor.validate_tensor(a,v.audit['observed_cells']);need(int(a['mask'].sum())==v.audit['observed_cells'],'observed_cells');need(all(a[k]==b[k] for k in ('stay_id','subject_id','label','pipeline_version')),'tensor_identity')
    checks['tensor_array_parity']=True;checks['original_tensor_validation']=True
    # Real streaming functions on fabricated gzip files, original order, multiline field.
    with tempfile.TemporaryDirectory(prefix='P6B3_SYNTHETIC_') as td:
        p=Path(td);sp=p/'sp';sp.mkdir();raw=p/'fake.csv.gz';rs=[row()[1],row(value='a,"b"\nc')[1],row(subject_id='2')[1]]
        with gzip.open(raw,'wt',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
        q=stream_table(raw,'CHARTEVENTS',{'1'},set(items),sp,1,100000);need(q['rows_scanned']==3 and q['selected_rows']==2,'stream_counts');loaded=list(read_subject(sp/'1.csv'));need(loaded==[('CHARTEVENTS',dict(r,valueuom='')) for r in rs[:2]],'stream_roundtrip');reject(lambda:stream_table(raw,'CHARTEVENTS',{'1'},set(items),sp,1,0))
    checks['synthetic_stream_and_cap']=True
    # Manifest with true no-AP, paired, ambiguous, terminal, and noncandidate admission conflict.
    def st(i,sub,hadm,**kw):
        r=dict(stay_id=str(i),subject_id=str(sub),hadm_id=str(hadm),intime='2100-01-01 00:00:00',outtime='2100-01-04 00:00:00',dischtime='2100-01-05 00:00:00',deathtime='',dod='',mortality_inhospital='0');r.update(kw);return r
    ss=pd.DataFrame([st(100,1,10),st(200,2,20,dod='2100-01-03'),st(300,3,30,mortality_inhospital='1'),st(400,4,40,outtime='2100-01-03 00:00:00'),st(500,5,50,mortality_inhospital='1'),st(600,6,60)])
    lf=pd.DataFrame([dict(stay=f'{r.subject_id}_episode1.csv',period_length='48',stay_id=r.stay_id,y_true=r.mortality_inhospital) for r in ss.iloc[:5].itertuples(index=False)])
    # Use original exact AP set reconstruction (not paired complement).
    # exact is the authenticated original time module; ap_sets passed through main namespace.
    g={'3':[(exact.exact_decimal_cxr('21000103','0'),exact.exact_decimal_cxr('21000103','0'),'r')],'5':[(exact.exact_decimal_cxr('21000103','000000.0000001'),exact.exact_decimal_cxr('21000103','0'),'r')]}
    t=lf.merge(ss,on='stay_id');ap,legacy,*_=READINESS.ap_sets(t,g,{'r'},exact);need(ap=={'300'} and legacy=={'300','500'},'exact_ap_membership')
    rows,_,audit=candidate_manifest(lf,ss,ap,{'9'},cohort);need(audit['primary']['stays']==2 and audit['primary']['deaths']==1 and audit['sensitivity']['stays']==3 and audit['sensitivity']['deaths']==1,'manifest_counts')
    need(candidate_manifest(lf.iloc[::-1],ss.iloc[::-1],ap,{'9'},cohort,audit)[2]==audit,'manifest_order')
    reject(lambda:candidate_manifest(lf,ss,ap,{'1'},cohort));reject(lambda:candidate_manifest(lf.assign(y_true='1'),ss,ap,{'9'},cohort));reject(lambda:candidate_manifest(lf,pd.concat([ss,pd.DataFrame([st(101,1,10)])]),ap,{'9'},cohort));reject(lambda:candidate_manifest(lf,ss,ap,{'9'},cohort,{'primary':{},'sensitivity':{}}))
    checks['manifest_membership_and_negative_gates']=True
    checks['exact_ap_cutoff']=True
    return checks,{'classifier_comparisons':n,'view_comparisons':count,'payload_roundtrips':len(casesets),'empty_cases_blocked':empty_count,'tensor_array_comparisons':tc}


def main():
    global STAGE,READINESS
    p=argparse.ArgumentParser(allow_abbrev=False);p.add_argument('--repo',type=Path,required=True);p.add_argument('--extractor',type=Path,required=True);p.add_argument('--inputs',type=Path,required=True);p.add_argument('--self-test',action='store_true');a=p.parse_args();need(a.self_test,'synthetic_only')
    d=a.inputs;protocol=d/'TRCG_P6B2_GENUINE_NO_AP_PROTOCOL_PENDING_V1.json';pin(protocol,PROTOCOL_SHA);config=read(protocol);need(not config['executable'] and not any(config['authorization'].values()),'protocol_non_executable')
    for n,h in config['evidence_sha256'].items():pin(d/n,h)
    pin(a.repo/'p1r/cohort.py',COHORT_SHA);pin(d/'TRCG_PHASE2_TASK4_STATISTICS_CALIBRATION_V1.py',STATS_SHA)
    for rel,h in config['extraction']['source_pins'].items():
        root,sub=rel.split('/',1);pin((a.extractor if root=='MedModExtractor' else a.repo)/sub,h)
    for n,h in {'util.py':'825ecad2aab06ce1e5c74eae19d7827ec1012e63a98dcd0e5090d1832a0fcb79','__init__.py':'cc1b2d424a3044e881b703316aae11777630138973d19f282eeed079c16c275b'}.items():pin(a.extractor/'mimic3benchmark'/n,h)
    READINESS=module('_p6b3_readiness',d/'TRCG_P6B1_READINESS_RECONCILIATION_V1.py')
    for n,h in READINESS.PINS.items():pin(d/n,h)
    readiness=read(d/'task1_p6b1_readiness_reconciliation_v1.json');need(readiness['status']=='METADATA_AND_ARTIFACT_CHECKS_COMPLETE' and not readiness['blockers'] and all(r['pass'] for r in readiness['frozen_chains']),'readiness')
    need(readiness['metadata_audit']['candidate_membership_sha256']=={'conservative':config['population']['primary']['membership_sha256'],'eligible':config['population']['sensitivity']['membership_sha256']},'membership')
    old=module('_p6b3_stats',d/'TRCG_PHASE2_TASK4_STATISTICS_CALIBRATION_V1.py');old.verify_protected(a.repo)
    episode=module('_p6b3_episode',d/'TRCG_P4E4B1_EPISODE_GENERATOR_DRAFT_V1.py');exact=module('_p6b3_exact',d/'TRCG_P4E4A_CORRECTED_EXTRACTION_AUDIT_V3.py')
    tensor=module('_p6b3_tensor',d/'TRCG_P4E4B2B_EHR_TENSOR_GENERATOR_V1.py')
    STAGE='synthetic'
    # Only unpack authenticated R2 source into a new temporary source directory.
    with tempfile.TemporaryDirectory(prefix='P6B3_R2_SOURCE_') as td:
        with zipfile.ZipFile(d/'TRCG_P4E4_R2_SYNTHETIC_IMPLEMENTATION_V1.zip') as z:
            need(set(z.namelist())==set(episode.DRAFT_PINS),'r2_zip_inventory')
            for n,h in episode.DRAFT_PINS.items():
                data=z.read(n);need(hashlib.sha256(data).hexdigest()==h,'r2_member_hash');path=Path(td)/n;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(data)
        sys.path[:0]=[td,str(a.extractor),str(a.repo)];sys.dont_write_bytecode=True
        cohort=module('_p6b3_cohort',a.repo/'p1r/cohort.py')
        import p4e1.availability_extraction as av
        import p4e1.corrected_views as cv
        import p4e1.streaming as stream
        import p4e1.legacy_replay as legacy
        import p1r.ehr as ehr
        import mimic3benchmark.preprocessing as prep
        import mimic3benchmark.subject as subject
        import mimic3benchmark.util as util
        for m,expected in [(av,Path(td)/'p4e1/availability_extraction.py'),(cv,Path(td)/'p4e1/corrected_views.py'),(stream,Path(td)/'p4e1/streaming.py'),(legacy,Path(td)/'p4e1/legacy_replay.py'),(ehr,a.repo/'p1r/ehr.py'),(prep,a.extractor/'mimic3benchmark/preprocessing.py'),(subject,a.extractor/'mimic3benchmark/subject.py'),(util,a.extractor/'mimic3benchmark/util.py')]:
            need(Path(m.__file__).resolve()==expected.resolve(),'module_origin')
        checks,counts=self_test(exact,cohort,episode,tensor)
    old.verify_protected(a.repo)
    print(json.dumps({'artifact_type':'TRCG_P6B3_WINDOWS_SYNTHETIC_VERIFICATION_V1','status':'PASS','source_sha256':sha(__file__),'protocol_sha256':PROTOCOL_SHA,'readiness_sha256':sha(d/'task1_p6b1_readiness_reconciliation_v1.json'),'checks':checks,'counts':counts,'original_p5_protected_pins_verified':True,'no_clinical_payload_access_or_model_execution':True,'no_clinical_manifest_or_cache_write':True,'no_execution_authorization':True,'runtime':{'python':sys.version.split()[0],'pandas':pd.__version__,'numpy':np.__version__}},sort_keys=True,indent=2,allow_nan=False))

if __name__=='__main__':
    try:main()
    except Exception as e:
        print(json.dumps({'status':'STOPPED','stage':STAGE,'exception':type(e).__name__,'gate':str(e) if type(e) is RuntimeError and len(str(e))<100 and not any(c.isspace() for c in str(e)) else None,'frames':[{'file':Path(f.filename).name,'line':f.lineno,'function':f.name} for f in traceback.extract_tb(e.__traceback__)][-8:]}),file=sys.stderr);sys.exit(1)
