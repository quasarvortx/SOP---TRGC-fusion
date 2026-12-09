#!/usr/bin/env python3
"""Read-only historical paired holdout metadata preflight. No model or episode decoding.
Only aggregate counts and cryptographic digests leave the local process.
"""
from __future__ import annotations
import argparse, hashlib, json, os, sys, math, traceback, importlib.util, tempfile
from pathlib import Path
from fractions import Fraction
import pandas as pd
PROTOCOL='4ad291da9fb4293a50acbb02f524f663e2c5e669dd6d026cf781c32ac403eae6'
PROTOCOL_FILE='TRCG_P7B_HISTORICAL_PAIRED_PROTOCOL_PENDING_V1.json'
GRID={(f,s) for f in (2,3,4) for s in (42,43,44)}
STAGE='setup'
def need(ok,tag):
    if not ok: raise RuntimeError(tag)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''): h.update(b)
    return h.hexdigest()
def pin(p,h):
    need(Path(p).is_file() and not Path(p).is_symlink() and sha(p)==h,'pin:'+Path(p).name)
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def canon(o):return hashlib.sha256(json.dumps(o,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def load(n,p):
    s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);sys.modules[n]=m;s.loader.exec_module(m);return m
def inventory(r):
    x={(a['fold'],a['seed']):a for a in r};need(len(r)==9 and set(x)==GRID,'grid');return x
def counts(rows):return {'stays':len(rows),'subjects':len({r['subject_id'] for r in rows}),'deaths':sum(r['label'] for r in rows)}
def isolate(train,val,test):need(not (train&val or train&test or val&test),'subject_overlap')
def record_sealed(x):return x.get('seal_sha256')==canon({k:v for k,v in x.items() if k!='seal_sha256'})
def marker_ok(m,q):return m.get('status')=='COMPLETE' and all(m.get(k)==q[k] for k in ('best_sha256','best_epoch','epochs_completed','contract_sha256')) and canon(m['contract'])==q['contract_sha256']
def membership_digest(rows):return canon(sorted(rows,key=lambda r:r['stay_id']))
def build_rows(saved, audit, stays, anchors, reports, exact, image_hash):
    by=stays.set_index('stay_id');adm={k:tuple(f.stay_id) for k,f in stays.groupby(['subject_id','hadm_id'],sort=False)}
    ambiguous=set(audit.loc[audit.eligible & audit.ambiguities.fillna('').map(lambda x:'date_only_dod_not_orderable_at_prediction' in x.split(';')),'stay_id'])
    rows=[]
    for r in saved.itertuples(index=False):
        t=by.loc[r.stay_id];need(t.subject_id==r.subject_id and bool(t.hadm_id) and adm[(r.subject_id,t.hadm_id)]==(r.stay_id,), 'admission_binding')
        need(int(t.mortality_inhospital)==int(r.label) and exact.exact_iso(t.intime)==exact.exact_iso(r.icu_intime),'identity_label_time')
        study_id=str(r.study_id)
        need(study_id in reports,'report_linkage')
        elapsed=anchors[r.stay_id].difference_seconds(exact.exact_iso(r.icu_intime));need(0<=elapsed<=172800,'elapsed')
        rows.append({'stay_id':r.stay_id,'subject_id':r.subject_id,'hadm_id':t.hadm_id,'split':r.split,'label':int(r.label),'primary':r.stay_id not in ambiguous,'intime':r.icu_intime,'cxr_path':r.cxr_path,'dicom_id':r.dicom_id,'study_id':study_id,'cxr_elapsed_num':elapsed.numerator,'cxr_elapsed_den':elapsed.denominator,'cxr_grid_bound':anchors[r.stay_id].grid_bound().isoformat(sep=' '),'image_sha256':image_hash(r.cxr_path)})
    return rows

def synthetic(exact,cohort):
    def reject(fn):
        try:fn()
        except (RuntimeError,exact.MetadataGateError):return True
        raise AssertionError('negative_gate')
    isolate({'a'},{'b'},{'c'});need(reject(lambda:isolate({'a'},{'b'},{'a'})),'isolation_test')
    t=exact.exact_decimal_cxr('20200103','000000.0000001');u=exact.exact_decimal_cxr('20200103','000000');need(t>u and t.grid_bound()==u.grid_bound(),'precision_test')
    base={'stay_id':'1','subject_id':'a','split':'test','label':1,'icu_intime':'2020-01-01 00:00:00','cxr_datetime':'2020-01-02 00:00:00','cxr_path':'d.jpg','study_id':'s','dicom_id':'d'}
    s=pd.DataFrame([base]);m=pd.DataFrame([{'subject_id':'a','dicom_id':'d','study_id':'s','ViewPosition':'AP','StudyDate':'20200102','StudyTime':'000000.1234567'}]);a,_=exact.exact_anchors(s,m)
    need(a['1'].difference_seconds(exact.exact_iso(base['icu_intime']))==Fraction(864001234567,10000000),'anchor_exact')
    bad=m.copy();bad.loc[0,'StudyDate']='20200103';bad.loc[0,'StudyTime']='000000.0000001';need(reject(lambda:exact.exact_anchors(s,bad)),'outside_cutoff')
    st=pd.DataFrame([{'stay_id':'1','subject_id':'a','hadm_id':'h','intime':base['icu_intime'],'mortality_inhospital':'1'}]);au=pd.DataFrame([{'stay_id':'1','eligible':True,'ambiguities':'date_only_dod_not_orderable_at_prediction'}]);rows=build_rows(s,au,st,a,{'s'},exact,lambda _: '0'*64);need(not rows[0]['primary'] and counts(rows)=={'stays':1,'subjects':1,'deaths':1},'ambiguity_manifest')
    st2=pd.concat([st,st.assign(stay_id='2')]);need(reject(lambda:build_rows(s,au,st2,a,{'s'},exact,lambda _:'0'*64)),'admission_test');need(reject(lambda:build_rows(s,au,st,a,set(),exact,lambda _:'0'*64)),'report_test')
    # Regression: pandas infers numeric manifest IDs, while report IDs are strings.
    numeric=s.assign(study_id=12345678);numeric_rows=build_rows(numeric,au,st,a,{'12345678'},exact,lambda _:'0'*64);need(numeric_rows[0]['study_id']=='12345678','numeric_report_id_test');need(reject(lambda:build_rows(numeric,au,st,a,{'12345679'},exact,lambda _:'0'*64)),'numeric_missing_report_test')
    decision=cohort.classify_outcome(intime='2020-01-01',outtime='2020-01-04',dischtime='2020-01-05',deathtime=None,dod_raw='2020-01-03',source_label=1);need(decision['eligible'] and 'date_only_dod_not_orderable_at_prediction' in decision['ambiguities'],'actual_outcome_rule')
    c={'roles':['fit','monitor']};q={'best_sha256':'a','best_epoch':1,'epochs_completed':2,'contract_sha256':canon(c)};mark={**q,'status':'COMPLETE','contract':c};need(marker_ok(mark,q) and not marker_ok({**mark,'contract':{'roles':['test']}},q),'marker_test')
    seal={'a':1};seal['seal_sha256']=canon(seal);need(record_sealed(seal) and not record_sealed({**seal,'a':2}),'seal_test')
    need(membership_digest(rows)==membership_digest(rows[::-1]),'digest_test')
    return {k:True for k in ('subject_isolation','exact_fractional_time','selected_AP_cutoff','ambiguity_and_outcome_rule','full_admission_inventory_guard','report_linkage_guard','numeric_report_id_regression','checkpoint_contract_guard','calibrator_seal_guard','membership_digest')}

def main():
    global STAGE
    p=argparse.ArgumentParser(allow_abbrev=False);p.add_argument('--inputs',type=Path,required=True);p.add_argument('--repo',type=Path);p.add_argument('--extractor',type=Path);p.add_argument('--ehr-root',type=Path);p.add_argument('--metadata',type=Path);p.add_argument('--report-labels',type=Path);p.add_argument('--paired-root',type=Path);p.add_argument('--synthetic-only',action='store_true');p.add_argument('--local-cohort-source',type=Path);a=p.parse_args();d=a.inputs.resolve(strict=True);sys.dont_write_bytecode=True
    pin(d/PROTOCOL_FILE,PROTOCOL);cfg=read(d/PROTOCOL_FILE);need(not cfg['executable'] and not any(cfg['authorization'].values()),'nonexecutable_protocol');pins={d/k:h for k,h in cfg['evidence_sha256'].items()};pins[d/PROTOCOL_FILE]=PROTOCOL
    # Additional inputs previously authenticated by the calibration and readiness runners.
    pins.update({d/k:h for k,h in EXTRA.items()})
    for f,h in pins.items():pin(f,h)
    exact=load('_p7b1_exact',d/'TRCG_P4E4A_CORRECTED_EXTRACTION_AUDIT_V3.py');ready=load('_p7b1_ready',d/'TRCG_P6B1_READINESS_RECONCILIATION_V1.py');mem=load('_p7b1_membership',d/'TRCG_PHASE2_TASK1_MEMBERSHIP_V1.py')
    cp=a.local_cohort_source if a.synthetic_only else a.repo/'p1r/cohort.py';pin(cp,ready.COHORT);cohort=load('_p7b1_cohort',cp)
    STAGE='synthetic';checks=synthetic(exact,cohort)
    if a.synthetic_only:
        print(json.dumps({'status':'PASS','checks':checks,'protocol_sha256':PROTOCOL,'source_sha256':sha(__file__)},indent=2));return
    need(a.local_cohort_source is None and all(x is not None for x in (a.repo,a.extractor,a.ehr_root,a.metadata,a.report_labels,a.paired_root)),'arguments')
    repo=a.repo.resolve(strict=True);a.repo=repo;os.chdir(repo);sys.path.insert(0,str(repo));prior=load('_p7b1_prior',d/'TRCG_PHASE2_TASK1_REPLAY_PREFLIGHT_V1.py');sched=read(d/'TRCG_P4E5_TRAINING_SCHEDULE_PENDING_V3.json')
    pins.update({repo/k:h for k,h in {**prior.SOURCE_PINS,**sched['reviewed_source_hashes'],**mem.ANCHORS}.items()});pins.update({(a.extractor/k.split('/',1)[1] if k.startswith('MedModExtractor/') else repo/k.split('/',1)[1]):h for k,h in cfg['extraction']['source_pins'].items()});pins[a.extractor/'mimic3benchmark/resources/itemid_to_variable_map.csv']=cfg['extraction']['raw_pins']['itemid_to_variable_map.csv'];pins.update({a.ehr_root/'root/all_stays.csv':ready.STAYS,a.metadata:ready.META,a.report_labels:ready.REPORT})
    for k,(h,n) in ready.LISTS.items():pins[a.ehr_root/'in-hospital-mortality'/f'{k}_listfile.csv']=h
    for k,h in PAIRED.items():pins[a.paired_root/f'paired_{k}.csv']=h
    for f,h in pins.items():pin(f,h)
    old=load('_p7b1_old',d/'TRCG_PHASE2_TASK4_STATISTICS_CALIBRATION_V1.py');old.verify_protected(repo)
    STAGE='membership';stays=pd.read_csv(a.ehr_root/'root/all_stays.csv',dtype=str,keep_default_na=False);need(len(stays)==77547 and stays.stay_id.is_unique,'stay_inventory')
    historical=pd.read_csv(repo/'cache/trcg_manifest.csv',dtype={'stay_id':str,'subject_id':str,'study_id':str});saved=pd.read_csv(repo/'p1r/artifacts/cache/trcg_manifest.csv',dtype={'stay_id':str,'subject_id':str,'study_id':str});repaired,audit,summary=cohort.repair_manifest(historical,stays)
    fields=['stay_id','subject_id','split','label','dicom_id','study_id','cxr_path'];need(repaired[fields].astype(str).reset_index(drop=True).equals(saved[fields].astype(str).reset_index(drop=True)) and summary['excluded_stays']==55 and len(saved)==6622,'repaired_manifest')
    dev=saved[saved.split.eq('train')];val=saved[saved.split.eq('val')];test=saved[saved.split.eq('test')];need(len(dev)==4908 and dev.subject_id.nunique()==4406 and int(dev.label.sum())==736,'development');isolate(set(dev.subject_id),set(val.subject_id),set(test.subject_id));need(saved.stay_id.is_unique,'duplicate_stay')
    for k,(h,n) in ready.LISTS.items():
        l=pd.read_csv(a.ehr_root/'in-hospital-mortality'/f'{k}_listfile.csv',dtype=str,keep_default_na=False);need(len(l)==n and l.stay_id.is_unique,'benchmark_list');j=l.merge(stays[['stay_id','subject_id','mortality_inhospital']],on='stay_id',validate='one_to_one');need(len(j)==n and j.stay.str.split('_').str[0].eq(j.subject_id).all() and j.y_true.astype(int).eq(j.mortality_inhospital.astype(int)).all(),'benchmark_identity');sub=saved[saved.split.eq(k)];b=j.set_index('stay_id');need(set(sub.stay_id)<=set(j.stay_id),'benchmark_membership');need(all(b.loc[r.stay_id,'subject_id']==r.subject_id and int(b.loc[r.stay_id,'y_true'])==int(r.label) for r in sub.itertuples(index=False)),'benchmark_label');paired=pd.read_csv(a.paired_root/f'paired_{k}.csv',dtype=str,usecols=['stay_id']);need(paired.stay_id.is_unique and set(paired.stay_id)==set(historical.loc[historical.split.eq(k),'stay_id']),'historical_paired_membership')
    hold=pd.concat([val,test],ignore_index=True);md=exact.metadata_rows(a.metadata,set(hold.subject_id));anchors,anchor_audit=exact.exact_anchors(hold,md);reports=set(pd.read_csv(a.report_labels,usecols=['study_id'],dtype=str,keep_default_na=False).study_id);images={}
    def image_hash(p):
        q=Path(p);need(q.is_file() and not q.is_symlink(),'image_missing_or_symlink');h=sha(q);need(images.setdefault(q,h)==h,'image_changed');return h
    STAGE='report_linkage_reconciliation';missing=~hold.study_id.astype(str).isin(reports);report_audit={'validation_stays':len(val),'test_stays':len(test),'validation_missing_report':int((missing & hold.split.eq('val')).sum()),'test_missing_report':int((missing & hold.split.eq('test')).sum()),'identifier_comparison':'exact string equality'};print('P7B1_REPORT_LINKAGE '+json.dumps(report_audit,sort_keys=True),file=sys.stderr,flush=True);need(not missing.any(),'report_linkage_missing_after_string_normalization')
    STAGE='image_hashes_and_population';rows=build_rows(hold,audit,stays,anchors,reports,exact,image_hash);groups={'validation':[r for r in rows if r['split']=='val'],'test_union':[r for r in rows if r['split']=='test'],'test_conservative_primary':[r for r in rows if r['split']=='test' and r['primary']]};pop={k:counts(v) for k,v in groups.items()};need(pop==cfg['populations_expected_not_yet_authenticated'] and all(r['primary'] for r in groups['validation']),'population_counts');need(sum(not r['primary'] for r in rows)==1,'ambiguity_count')
    STAGE='frozen_model_inventory';manifest,ledger,ledger_sha,pf,_=old.official_preflight(repo,repo/'p1r/artifacts');from p5.production_runtime import build_authorized_runtime,require_context
    from p5.production_execution import _compat_context,_verify_upstream_wrapper
    from p4.v2_artifacts import stage_paths
    from p4.v2_protocol import canonical_hash
    tensor=inventory(read(d/'task1_p4e4b2b_ehr_tensors_v1.json')['runs']);cx=inventory(read(d/'task1_p4e4b3_model_context_preflight_v1.json')['runs']);rep=inventory(read(d/'task1_p4e4b4_cxr_provenance_replay_v1.json')['runs']);s1=inventory(read(d/'task1_p4e5d_stage1_pilot_f2_s42_v1.json')['runs']+read(d/'task1_p4e5d_stage1_remaining_v1.json')['runs']);s2=inventory(read(d/'task1_p4e6_fusion_pilot_f2_s42_v1.json')['runs']+read(d/'task1_p4e6_fusion_remaining_v1.json')['runs']);grid=inventory(cfg['frozen_grid']);cal=inventory(read(d/'task1_p4e7a_calibration_v1.json')['runs']);root=repo/'p4e1/generated/corrected-availability-v1';runs=[]
    for f,s in sorted(GRID):
        STAGE=f'frozen_f{f}_s{s}';key=(f,s);tr=tensor[key];cr=cx[key];g=grid[key];rt=build_authorized_runtime(manifest,ledger,ledger_sha,preflight=pf,outer_fold=f,seed=s);ctx=require_context(rt);compat=_compat_context(ctx);pin(ctx.role_manifest_path,tr['original_role_manifest_sha256']);pins[ctx.role_manifest_path]=tr['original_role_manifest_sha256'];fr=pd.read_csv(ctx.role_manifest_path,dtype={'stay_id':str,'subject_id':str});need(fr[['stay_id','subject_id','label','cxr_path']].astype(str).reset_index(drop=True).equals(dev[['stay_id','subject_id','label','cxr_path']].astype(str).reset_index(drop=True)) and fr.groupby('subject_id').role.nunique().max()==1,'role_identity');need(set(fr.role)=={'fit','monitor','calibration','outer_evaluation'} and not(set(fr.subject_id)&(set(val.subject_id)|set(test.subject_id))),'role_isolation');need(ctx.split_fingerprint==tr['original_split_fingerprint'] and canonical_hash(fr[['stay_id','subject_id','label','role','cxr_path']].astype(str).to_dict('records'))==tr['ordered_role_identity_sha256'],'role_binding')
        _verify_upstream_wrapper(rt,ctx,compat,'cxr_encoder');paths=stage_paths(compat,'cxr_encoder');need(cr['cxr_checkpoint_sha256']==rep[key]['cxr_checkpoint_sha256']==g['models']['cxr']['checkpoint_sha256'],'cxr_checkpoint_binding');pins.update({paths.best:cr['cxr_checkpoint_sha256'],paths.complete:cr['cxr_checkpoint_completion_sha256'],paths.root/'p5.complete.json':cr['cxr_checkpoint_wrapper_sha256']});
        for path in (paths.best,paths.complete,paths.root/'p5.complete.json'):pin(path,pins[path])
        sub=Path(f'fold{f}/seed{s}');pr=root/'ehr-tensors-v1'/sub;pin(pr/'ehr_preprocessor.json',tr['preprocessor_file_sha256']);need(read(pr/'binding.json')==tr,'tensor_binding');pins[pr/'ehr_preprocessor.json']=tr['preprocessor_file_sha256'];pins[pr/'binding.json']=sha(pr/'binding.json')
        bundle=root/'stage3-calibration-v1'/sub/'calibrators.json';pin(bundle,g['calibrator_bundle_sha256']);pins[bundle]=g['calibrator_bundle_sha256'];z=read(bundle);need(record_sealed(z) and set(z['calibrators'])==set(g['models']) and z['corrected_split_fingerprint']==tr['corrected_split_fingerprint'],'calibrator_bundle');
        for name,q in g['models'].items():
            rec=z['calibrators'][name];need(record_sealed(rec) and rec['seal_sha256']==q['calibrator_seal_sha256'] and rec['metadata']['raw_checkpoint_sha256']==q['checkpoint_sha256'] and all(rec['metadata'].get(k) is False for k in ('outer_evaluation_accessed','historical_validation_accessed','historical_test_accessed')) and rec['slope']>0 and math.isfinite(rec['slope']) and math.isfinite(rec['intercept']),'calibrator_record')
        for name,q in {**s1[key].get('models',{}),'ehr':s1[key]['ehr'],'alignment':s1[key]['alignment'],**s2[key]['models']}.items():
            parent=root/('stage1-training-v1' if name in ('ehr','alignment') else 'stage2-fusion-v1')/sub/name;pin(parent/'best.pt',q['best_sha256']);m=read(parent/'complete.json');need(marker_ok(m,q),'training_marker');need(m['contract']['roles']==['fit','monitor'],'training_scope');pins[parent/'best.pt']=q['best_sha256'];pins[parent/'complete.json']=sha(parent/'complete.json');need(name=='alignment' or q['best_sha256']==g['models'][name]['checkpoint_sha256'],'training_grid')
        runs.append({'fold':f,'seed':s,'role_manifest_sha256':tr['original_role_manifest_sha256'],'cxr_checkpoint_sha256':cr['cxr_checkpoint_sha256'],'alignment_sha256':s1[key]['alignment']['best_sha256'],'preprocessor_sha256':tr['preprocessor_file_sha256'],'calibrator_bundle_sha256':g['calibrator_bundle_sha256'],'base_checkpoint_hashes_verified':9,'supervised_role_subject_overlap_holdout':0,'role_counts':{str(k):int(v) for k,v in fr.role.value_counts().items()}})
        print(f'P7B1_CONTEXT_VERIFIED fold={f} seed={s}',file=sys.stderr,flush=True)
    STAGE='final_integrity'
    for f,h in {**pins,**images}.items():pin(f,h)
    old.verify_protected(repo)
    result={'artifact_type':'TRCG_P7B1_HISTORICAL_METADATA_PREFLIGHT_V2','status':'PASS','source_sha256':sha(__file__),'protocol_sha256':PROTOCOL,'synthetic_checks':checks,'population':pop,'membership_sha256':{k:membership_digest(v) for k,v in groups.items()},'metadata_anchor_audit':anchor_audit,'report_linkage_audit':report_audit,'unique_image_files_hashed':len(images),'image_identity_chain_sha256':canon(sorted((r['stay_id'],r['image_sha256']) for r in rows)),'admission_bindings':len(rows),'runs':runs,'frozen_base_checkpoint_bindings':81,'alignment_bindings':9,'frozen_calibrator_records':81,'original_p5_protected_pins_verified':True,'supervised_fit_monitor_subject_overlap_holdout':0,'pretraining_provenance':'Pinned P5 training source specifies verified ImageNet ResNet34 initialization, not independent original pretraining dataset audit; serialized provenance to be checked before later inference.','limitations':['Present-day image hashes do not prove historical availability.','Metadata candidate membership hashes only, not an execution manifest.','No image decoding, checkpoint deserialization, raw event scan, episode generation, inference, fitting or test evaluation.'],'aggregate_only':True,'no_execution_authorization':True}
    print(json.dumps(result,sort_keys=True,indent=2,allow_nan=False))

# Pins are populated from previously authenticated source artifacts, not runtime discovery.
EXTRA={'TRCG_P4E4A_CORRECTED_EXTRACTION_AUDIT_V3.py': '3de7974e6cece456674cc5b6f44821f5581139101db67f08840abb86a8db944d', 'TRCG_P6B1_READINESS_RECONCILIATION_V1.py': '71e4c68c021786baee96cfbc4347b93c9adae4120431cc57a0ddd83d50d6c024', 'TRCG_PHASE2_TASK4_STATISTICS_CALIBRATION_V1.py': '9d8e7d86620ca982e91662a9929e045e38fd9b121198223dc0e9156bf38fee5f', 'TRCG_PHASE2_TASK1_REPLAY_PREFLIGHT_V1.py': '1baadf838e58fe9a5ac586c384b11a94486f748240397f7641b6e715729e5c54', 'task1_p4e4b2b_ehr_tensors_v1.json': '2a369f5a8899fd05fc2a488a00c41bcec69a629082afa89f81d69c4bb609f8ff', 'task1_p4e4b3_model_context_preflight_v1.json': 'b7c2c9e437079b64e82cc9b7b54c72c619e0470a517603ff88e94ec8cbc5dc2f', 'task1_p4e5d_stage1_pilot_f2_s42_v1.json': '0d307d2a4a49890e11b9ce0e5e30dfdb7cd1c0e978a95bcb0ca934d7cc2f42c5', 'task1_p4e5d_stage1_remaining_v1.json': 'c9c8a4702a20cf6b3753e16edcc9ac321764144b887106d544dc36a1bd5152ba', 'task1_p4e6_fusion_pilot_f2_s42_v1.json': '1372cbc4d11e653f54ef07e4bf4134b3a9a22e846e5bb73d4ad4bc4f3e8b5342', 'task1_p4e6_fusion_remaining_v1.json': '6d7d4c7158feabb463bdb2fb1b42739d41e520b80c4de76b8753a8966c4a8471'}
PAIRED={'train':'5c3544c811bad8ae69d993778c8151fa069a61046d3c88f1264c7964d3e77f70','val':'59ff673a61aae9e432a6c94b5d1e8d98431fafc23fd7ba2c652e240d50a16cbb','test':'846ba4d1c7fd9e27784d9cbbc8801be497709ce8e799db4fdfebcb7a6d49b1d5'}
if __name__=='__main__':
    try:main()
    except Exception as e:
        print(json.dumps({'status':'STOPPED','stage':STAGE,'exception':type(e).__name__,'gate':str(e) if type(e) is RuntimeError and len(str(e))<100 and all(c.isalnum() or c in '_.:-' for c in str(e)) else None,'frames':[{'file':Path(f.filename).name,'function':f.name,'line':f.lineno} for f in traceback.extract_tb(e.__traceback__)][-6:]}),file=sys.stderr);sys.exit(1)
