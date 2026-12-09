#!/usr/bin/env python3
"""Read-only validation verification; new seal only. No model execution or fit."""
import argparse, hashlib, json, math, os, sys, tempfile, traceback
from pathlib import Path
import numpy as np
from scipy.special import expit
PINS={'TRCG_P7B5_HISTORICAL_VALIDATION_INFERENCE_RUNNER_V1.py': 'b0243bf43272808374e2067636fc76888e855e6345b52614177eb9d6de23dfdd', 'task1_p7b5_historical_validation_inference_v1.json': 'cc0547b9323141c8946eacc516dfcfce7524901ed5fd404ba31c00def0045a82', 'task1_p7b5_windows_verification_v1.json': '9643b6ee36f63a946919f57cad50dd35cc0e074b53c060a848df39e1a3766ee6', 'task1_p7b2_historical_episodes_v1.json': 'e1fca8afcbd37ef311d48eb7f075548fc352182ce6e661c9f8cbd37f356546b4', 'task1_p7b3_historical_ehr_tensors_v1.json': 'a5dc5b0d7685ba398c324d8fca8e7907adb78bd2f99db9791afff8d24e1abe1b', 'task1_p7b4_historical_validation_cxr_v1.json': '4755454b588ed4dcac5907726ae4fd27da18f62c8b0f5b32e19b88bff3a0f63f', 'TRCG_P7B_HISTORICAL_PAIRED_PROTOCOL_PENDING_V1.json': '4ad291da9fb4293a50acbb02f524f663e2c5e669dd6d026cf781c32ac403eae6', 'task1_p7b1_historical_metadata_preflight_v2.json': '9b6616ac8a179dc4d480c02f1a8633e3ae62dc0e4085ed0e65e8ad17360e98de', 'TRCG_PHASE2_TASK4_STATISTICS_CALIBRATION_V1.py': '9d8e7d86620ca982e91662a9929e045e38fd9b121198223dc0e9156bf38fee5f', 'TRCG_P7B5_VALIDATION_INFERENCE_AUTHORIZATION_V1.json': '63b6c90140501e03d297a3e9d5a26d535c2202a72dd13adf21c79f857e54d5b2'}
FROZEN={'p5/protocol/p5-clean-v6-training-path-fixed.APPROVED.json': 'ed93c7ae86208f8781da3019e44037b2c5a751f30dafba6dfd17b2eb489d90cc', 'p5/protocol/examined_folds.v2.REVIEWED.json': '74bec9eedf2ac1b6acf255cfd784be782bf8592436454348212248c19be7fc62', 'p5/generated/p5-clean-v4-pretraining-verified/sealed_evaluation/evaluation.complete.json': '1e8d08d6305557d507e82508e4c9b5472c5e85aa59dc2b9a481cd1293397c045', 'professor_tasks/generated/task3_evaluation_release/evaluation.claim.json': '610d3c6f5b7e485a47a248fe9974ba27d7135f2dc180e9dd36ff5f801d0bcc5d', 'professor_tasks/generated/task3_recovery_release/recovery.claim.json': '46aa26969ba3ac1a2342b56217d2a5ef03cd49844bf779e22576fb5011550660', 'professor_tasks/generated/task3_recovery_release/release.complete/aggregate.json': '0ac8ef1335fda51bce7907711b89cfaf46e08db459581f1e6c09813805ef0e3a', 'professor_tasks/remaining_tasks_2026/task4_case_strata.py': '8d88b79ae338522dc3ea0a3d0d0e4c2a053436b2cb448e39608eae7eb0528796'}
P='TRCG_P7B_HISTORICAL_PAIRED_PROTOCOL_PENDING_V1.json'
R='task1_p7b5_historical_validation_inference_v1.json'
V='task1_p7b5_windows_verification_v1.json'
A='TRCG_P7B5_VALIDATION_INFERENCE_AUTHORIZATION_V1.json'
S='TRCG_P7B5_HISTORICAL_VALIDATION_INFERENCE_RUNNER_V1.py'
E='task1_p7b2_historical_episodes_v1.json'
T='task1_p7b3_historical_ehr_tensors_v1.json'
C='task1_p7b4_historical_validation_cxr_v1.json'
GRID=[(f,s) for f in (2,3,4) for s in (42,43,44)]
MODELS=('ehr','cxr','frozen_mlp','safe_trcg','p4_null_w','p4_a_w','p5_null_u','attention','medfuse_style')
ALL=MODELS+('late_fusion',)
SCALES=('raw','context_calibrated','final_calibrated')
STAGE='setup'
def need(ok,gate):
    if not ok: raise RuntimeError(gate)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def canon(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False).encode()).hexdigest()
def seal(x):return {**x,'seal_sha256':canon({k:v for k,v in x.items() if k!='seal_sha256'})}
def verify_seal(x):need(x==seal(x),'canonical_seal')
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def pin(p,h):need(p.is_file() and not p.is_symlink() and p.resolve()==p and sha(p)==h,'pin:'+p.name)
def grid(x):
    m={(r['fold'],r['seed']):r for r in x};need(len(x)==len(m)==9 and set(m)==set(GRID),'grid');return m
def subhash(a):return canon(sorted(set(map(str,a))))
def rawhash(a):return hashlib.sha256(np.ascontiguousarray(a,dtype='<f8').tobytes()).hexdigest()
def logit(p):
    q=np.clip(p,1e-6,1-1e-6);return np.log(q)-np.log1p(-q)
def prob(a,n):return a.shape==(n,) and a.dtype==np.float64 and np.isfinite(a).all() and ((a>=0)&(a<=1)).all()
def load_npz(path):
    with np.load(path,allow_pickle=False) as z:
        need(len(z.files)==len(set(z.files)),'duplicate_npz_key');return {k:z[k].copy() for k in z.files}
def manifest(m,ep,r):
    verify_seal(m);rows=m['rows'];need(m['artifact_type']=='TRCG_P7B2_PRIVATE_SPLIT_MANIFEST_V1' and m['split']=='val' and m['protocol_sha256']==PINS[P] and m['preflight_sha256']==ep['preflight_sha256'] and m['seal_sha256']==ep['splits']['val']['manifest_seal_sha256'],'manifest_contract');need(rows==sorted(rows,key=lambda x:x['stay_id']) and len(rows)==len({x['stay_id'] for x in rows})==487 and all(x['split']=='val' and x['primary'] is True and type(x['label']) is int and x['label'] in (0,1) and all(isinstance(x[k],str) and x[k].isdigit() for k in ('stay_id','subject_id','hadm_id')) for x in rows),'manifest_rows');need(canon(rows)==r['validation_membership_sha256'] and subhash(x['subject_id'] for x in rows)==r['validation_subject_sha256'] and len({x['subject_id'] for x in rows})==417 and sum(x['label'] for x in rows)==70,'manifest_population');return rows
def payload(x,ids,anchor,scales):
    n=len(anchor);need(set(x)==set(ids)|{'anchor_valid'}|{f'{s}__{k}' for s in scales for k in ALL},'payload_keys');need(all(x[k].dtype==v.dtype and np.array_equal(x[k],v) for k,v in ids.items()) and x['anchor_valid'].dtype==np.float32 and np.array_equal(x['anchor_valid'],anchor),'payload_identity')
    for s in scales:
        need(all(prob(x[f'{s}__{k}'],n) for k in ALL),'probability_contract');need(np.array_equal(x[f'{s}__late_fusion'],(x[f'{s}__ehr']+x[f'{s}__cxr'])/2),'late_fusion')
def mean_check(items,ens,ids,anchor):
    need(set(items)==set(GRID),'context_grid');payload(ens,ids,anchor,SCALES)
    for x in items.values():payload(x,ids,anchor,SCALES[:2])
    for s in SCALES[:2]:
        for k in MODELS:need(np.array_equal(ens[f'{s}__{k}'],np.mean(np.stack([items[g][f'{s}__{k}'] for g in GRID]),axis=0,dtype=np.float64)),'ensemble_mean')
def expected_meta(k,raw,ids,bindings,membership,manifest_hash):
    z=logit(raw);order=np.lexsort((ids['stay_id'],ids['subject_id']));y=ids['label'][order];u=ids['subject_id'][order];v=ids['stay_id'][order];x=z[order];rows=[{'subject_id':str(a),'stay_id':str(b),'label':int(c),'raw_logit':float(d),'role':'calibration'} for a,b,c,d in zip(u,v,y,x)];h=canon(bindings[k]);return {'raw_checkpoint_sha256':h,'role_manifest_sha256':manifest_hash,'split_fingerprint':membership,'configuration_sha256':PINS[P],'code_sha256':PINS[S],'calibration_subject_hash':subhash(u),'ordered_calibration_records_sha256':canon(rows),'ordered_calibration_labels_sha256':canon(y.astype(int).tolist()),'record_count':len(y),'subject_count':len(set(u)),'objective':'unweighted_binary_log_loss','sample_weighting':'equal_total_weight_per_subject','fit_role':'historical_validation','outer_evaluation_accessed':False,'historical_validation_accessed':True,'historical_test_accessed':False,'optimizer_internal_role_alias':'calibration','raw_checkpoint_sha256_semantics':'canonical_nine_context_ensemble_binding_not_single_checkpoint','ensemble_binding_sha256':h,'raw_ensemble_probability_sha256':rawhash(raw),'input_transform':'logit_of_raw_probability_mean_clipped_1e-6','validation_membership_sha256':membership,'validation_model_selection':False,'development_calibrators_refit':False}
def verify_cal(k,rec,summary,ens,ids,bindings,membership,manifest_hash):
    verify_seal(rec);need(set(rec)=={'calibrator_version','method','slope','intercept','metadata','optimization','seal_sha256'} and rec['calibrator_version']=='p5-positive-affine-platt-v1' and rec['method']=='positive_slope_affine_platt','calibrator_schema');raw=ens[f'raw__{k}'];md=expected_meta(k,raw,ids,bindings,membership,manifest_hash);need(rec['metadata']==md,'fit_metadata');a,b=rec['slope'],rec['intercept'];o=rec['optimization'];need(math.isfinite(a) and math.isfinite(b) and a>=1e-8 and o['converged'] is True and o['optimizer']=='scipy_lbfgsb' and o['max_iterations']==1000 and o['tolerance']==1e-12 and 0<=o['iterations']<=1000 and o['function_evaluations']>=1,'optimizer_contract');need(summary=={'slope':a,'intercept':b,'optimization':o,'seal_sha256':rec['seal_sha256'],'ensemble_binding_sha256':md['ensemble_binding_sha256'],'raw_ensemble_probability_sha256':md['raw_ensemble_probability_sha256']},'calibrator_summary');z=a*logit(raw)+b;need(np.array_equal(expit(z),ens[f'final_calibrated__{k}']),'final_probability');order=np.lexsort((ids['stay_id'],ids['subject_id']));u=ids['subject_id'][order];y=ids['label'][order];z=z[order];_,inv,c=np.unique(u,return_inverse=True,return_counts=True);w=1.0/c[inv];objective=float(np.dot(w,np.logaddexp(0.,z)-y*z)/w.sum());need(math.isclose(objective,o['objective_value'],rel_tol=0,abs_tol=1e-12),'objective_reproduction');return abs(objective-o['objective_value'])
def aggregate(d):
    cfg,r,v,ep,t,c,pre=map(read,(d/P,d/R,d/V,d/E,d/T,d/C,d/'task1_p7b1_historical_metadata_preflight_v2.json'));need(cfg['executable'] is False and not any(cfg['authorization'].values()),'protocol_nonexecutable');need(v['status']=='PASS' and len(v['checks'])==17 and all(x is True for x in v['checks'].values()) and v['source_sha256']==PINS[S] and v['protocol_sha256']==PINS[P] and v['tensor_result_sha256']==PINS[T] and v['cxr_result_sha256']==PINS[C] and v['no_clinical_payload_decode_checkpoint_deserialization_or_model_execution'] is True and v['original_p5_protected_pins_verified'] is True,'windows_verification');need(r['status']=='VALIDATION_INFERENCE_CALIBRATION_COMPLETE' and all(r[k]==PINS[f] for k,f in [('source_sha256',S),('protocol_sha256',P),('episode_result_sha256',E),('tensor_result_sha256',T),('cxr_result_sha256',C),('verification_sha256',V),('authorization_sha256',A)]),'p7b5_bindings');need(r['validation_population']==ep['population']['validation']==t['population']['validation']==c['validation_population']=={'stays':487,'subjects':417,'deaths':70} and r['validation_membership_sha256']==ep['membership_sha256']['validation']==c['validation_membership_sha256'] and r['validation_manifest_file_sha256']==ep['splits']['val']['manifest_file_sha256'],'population_bindings');need(all(r[k]==v for k,v in dict(validation_contexts=9,logical_context_stays=4383,base_model_context_stay_predictions=39447,derived_late_context_stay_predictions=4383,logical_model_family_stay_predictions=43830,invalid_anchor_context_bypasses=63,final_calibration_fits=9,test_inference_rows=0).items()) and r['aggregate_only'] is True and r['original_p5_protected_pins_verified'] is True and r['p7b6_final_seal_pending'] is True and r['no_test_payload_access_image_decode_training_preprocessor_fit_development_calibrator_refit_or_model_selection'] is True and r['model_families']==list(ALL) and r['scales']==list(SCALES),'completion_contract');a=read(d/A);need(a==dict(artifact_type='TRCG_P7B5_VALIDATION_INFERENCE_AUTHORIZATION_V1',runner_sha256=PINS[S],protocol_sha256=PINS[P],tensor_result_sha256=PINS[T],cxr_result_sha256=PINS[C],verification_sha256=PINS[V],validation_inference=True,model_deserialization=True,validation_final_ensemble_calibration_fit=True,test_payload_access=False,test_inference=False,image_decode=False,training=False,preprocessor_fit=False,development_calibrator_refit=False,model_selection=False,test_evaluation=False),'prior_authorization');fg,pg,tg,cg,rg=map(grid,(cfg['frozen_grid'],pre['runs'],t['bindings'],c['runs'],r['runs']));bindings={k:[] for k in MODELS};need(set(r['final_calibrators'])==set(MODELS),'model_inventory')
    for f,s in GRID:
        g=(f,s);q=rg[g];need(q['calibrator_bundle_sha256']==fg[g]['calibrator_bundle_sha256']==tg[g]['calibrator_bundle_sha256'] and q['stays']==487 and q['subjects']==417 and q['deaths']==70 and q['valid_anchors']==480 and q['base_model_count']==9 and q['derived_model_count']==1 and 0<=q['cxr_entropy_max_abs_error']<=5e-5,'context_summary')
        for k in MODELS:bindings[k].append(dict(fold=f,seed=s,checkpoint_sha256=fg[g]['models'][k]['checkpoint_sha256'],alignment_sha256=pg[g]['alignment_sha256'],preprocessor_sha256=tg[g]['preprocessor_sha256'],development_calibrator_seal_sha256=fg[g]['models'][k]['calibrator_seal_sha256'],validation_cxr_sha256=cg[g]['representation_sha256'],validation_tensor_database_sha256=t['splits']['val'][str(f)]['database_sha256']))
    for k in MODELS:
        q=r['final_calibrators'][k];need(q['ensemble_binding_sha256']==canon(bindings[k]) and math.isfinite(q['slope']) and q['slope']>=1e-8 and math.isfinite(q['intercept']) and q['optimization']['converged'] is True,'aggregate_calibrator_binding')
    return cfg,r,ep,t,c,bindings

def reject(fn):
    try:fn()
    except (RuntimeError,ValueError):return True
    raise RuntimeError('synthetic_gate_not_enforced')
def synthetic():
    import copy
    ids={'stay_id':np.array(['1','2','3','4']), 'subject_id':np.array(['1','1','2','3']), 'label':np.array([0,1,0,1],dtype=np.int64)};anchor=np.array([1,0,1,1],np.float32);items={}
    for i,g in enumerate(GRID):
        x={**ids,'anchor_valid':anchor}
        for s in SCALES[:2]:
            for j,k in enumerate(MODELS):x[f'{s}__{k}']=np.array([.12,.47,.31,.68],np.float64)+i*.001+j*.002
            x[f'{s}__late_fusion']=(x[f'{s}__ehr']+x[f'{s}__cxr'])/2
        items[g]=x
    ens={**ids,'anchor_valid':anchor};bindings={k:[{'fold':f,'seed':s} for f,s in GRID] for k in MODELS};records={};summaries={}
    for s in SCALES[:2]:
        for k in MODELS:ens[f'{s}__{k}']=np.mean(np.stack([items[g][f'{s}__{k}'] for g in GRID]),axis=0,dtype=np.float64)
        ens[f'{s}__late_fusion']=(ens[f'{s}__ehr']+ens[f'{s}__cxr'])/2
    for k in MODELS:
        raw=ens[f'raw__{k}'];a,b=.9,-.4;z=a*logit(raw)+b;ens[f'final_calibrated__{k}']=expit(z);w=np.array([.5,.5,1,1]);obj=float(np.dot(w,np.logaddexp(0.,z)-ids['label']*z)/w.sum());md=expected_meta(k,raw,ids,bindings,'m','h');opt=dict(optimizer='scipy_lbfgsb',converged=True,iterations=1,function_evaluations=2,objective_value=obj,max_iterations=1000,tolerance=1e-12);rec=seal(dict(calibrator_version='p5-positive-affine-platt-v1',method='positive_slope_affine_platt',slope=a,intercept=b,metadata=md,optimization=opt));records[k]=rec;summaries[k]=dict(slope=a,intercept=b,optimization=opt,seal_sha256=rec['seal_sha256'],ensemble_binding_sha256=md['ensemble_binding_sha256'],raw_ensemble_probability_sha256=md['raw_ensemble_probability_sha256'])
    ens['final_calibrated__late_fusion']=(ens['final_calibrated__ehr']+ens['final_calibrated__cxr'])/2
    mean_check(items,ens,ids,anchor)
    for k in MODELS:verify_cal(k,records[k],summaries[k],ens,ids,bindings,'m','h')
    checks={'nine_context_mean_and_late_fusion':True,'nine_calibrator_application_and_objective':True};bad=copy.deepcopy(ens);bad['subject_id'][0]='9';checks['identity_rejected']=reject(lambda:mean_check(items,bad,ids,anchor));bad=copy.deepcopy(ens);bad['raw__attention'][0]+=.01;checks['mean_mismatch_rejected']=reject(lambda:mean_check(items,bad,ids,anchor));bad=copy.deepcopy(ens);bad['final_calibrated__late_fusion'][0]+=.01;checks['late_mismatch_rejected']=reject(lambda:mean_check(items,bad,ids,anchor));bad=copy.deepcopy(ens);bad['final_calibrated__attention'][0]+=.01;checks['final_probability_mismatch_rejected']=reject(lambda:verify_cal('attention',records['attention'],summaries['attention'],bad,ids,bindings,'m','h'));bad=copy.deepcopy(records['ehr']);bad['metadata']['historical_test_accessed']=True;checks['seal_corruption_rejected']=reject(lambda:verify_seal(bad));bad=seal(bad);checks['resealed_scope_mismatch_rejected']=reject(lambda:verify_cal('ehr',bad,summaries['ehr'],ens,ids,bindings,'m','h'));bad=copy.deepcopy(records['ehr']);bad['optimization']['objective_value']+=.01;bad=seal(bad);summ=copy.deepcopy(summaries['ehr']);summ.update(optimization=bad['optimization'],seal_sha256=bad['seal_sha256']);checks['objective_mismatch_rejected']=reject(lambda:verify_cal('ehr',bad,summ,ens,ids,bindings,'m','h'))
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'x.npz';np.savez_compressed(path,**ens);x=load_npz(path);mean_check(items,x,ids,anchor);checks['private_npz_roundtrip']=True
    return checks

def protected(repo):
    for rel,h in FROZEN.items():pin(repo/rel,h)
def no_test(root):
    for x in ('cxr-representations-v1/test','cxr-representations-v1/test.partial','test-inference-v1','test-inference-v1.partial','test-evaluation-v1','test-evaluation-v1.partial'):
        need(not (root/x).exists(),'test_artifact_already_present')
def fresh(root):
    for x in ('validation-seal-v1','validation-seal-v1.partial'):need(not (root/x).exists(),'seal_exists')
def auth(v):return dict(artifact_type='TRCG_P7B6_VALIDATION_SEAL_AUTHORIZATION_V1',runner_sha256=sha(Path(__file__)),protocol_sha256=PINS[P],validation_result_sha256=PINS[R],verification_sha256=sha(v),validation_prediction_read=True,validation_seal_write=True,test_payload_access=False,model_inference=False,training=False,calibration_fit=False,model_selection=False,test_evaluation=False)
def execute(repo,d,cfg,r,ep,t,c,bindings,verification,authorization):
    global STAGE
    root=repo/'p4e1/generated/historical-paired-evaluation-v1';folder=root/'validation-inference-v1';dest=root/'validation-seal-v1';partial=root/'validation-seal-v1.partial';no_test(root);fresh(root);need(folder.is_dir() and folder.resolve()==folder and not (root/'validation-inference-v1.partial').exists(),'validation_directory');pins={};
    def bind(path,h):pin(path,h);pins[path]=h
    STAGE='validation_identity';mp=root/'episodes-v1/val/manifest.json';bind(mp,r['validation_manifest_file_sha256']);rows=manifest(read(mp),ep,r);ids={k:np.asarray([x[k] for x in rows],dtype=np.int64 if k=='label' else str) for k in ('stay_id','subject_id','label')};need(canon(sorted((x['stay_id'],x['image_sha256']) for x in rows))==c['validation_image_chain_sha256'],'image_identity')
    for path,q in [(root/'episodes-v1/completion.json',ep),(root/'tensors-v1/completion.json',t),(root/'cxr-representations-v1/val/completion.json',c),(folder/'completion.json',r)]:
        bind(path,sha(path));need(read(path)==q,'completion_marker')
    # Bind validation-only upstream artifact bytes; do not decode tensor or CXR payloads.
    import sqlite3
    from contextlib import closing
    anchor=None
    for f in (2,3,4):
        q=t['splits']['val'][str(f)];base=root/'tensors-v1/val'/f'fold{f}';db=base/'tensors.sqlite3';bind(db,q['database_sha256']);bind(base/'binding.json',q['binding_file_sha256']);need(db.stat().st_size==q['database_bytes'],'tensor_size')
        with closing(sqlite3.connect(db.as_uri()+'?mode=ro&immutable=1',uri=True)) as conn:
            z=conn.execute('SELECT stay_id,subject_id,label,primary_member,cxr_elapsed_num,cxr_elapsed_den,anchor_valid FROM tensors ORDER BY ordinal').fetchall()
        need([v[:6] for v in z]==[(x['stay_id'],x['subject_id'],x['label'],1,str(x['cxr_elapsed_num']),str(x['cxr_elapsed_den'])) for x in rows] and all(v[-1] in (0,1) for v in z),'tensor_identity');a=np.array([v[-1] for v in z],np.float32);need(a.sum()==480 and (anchor is None or np.array_equal(anchor,a)),'anchor_identity');anchor=a
    for g,q in grid(c['runs']).items():
        f,s=g;base=root/'cxr-representations-v1/val'/f'fold{f}'/f'seed{s}';bind(base/'binding.json',q['binding_file_sha256']);bind(base/'representations.npz',q['representation_sha256']);need((base/'representations.npz').stat().st_size==q['representation_bytes'],'cxr_size')
    STAGE='validation_payloads';runs=grid(r['runs']);expected={'completion.json','validation_ensemble.npz','final_calibrators.json'}|{f'fold{f}_seed{s}.npz' for f,s in GRID};need({x.name for x in folder.iterdir()}==expected,'validation_inventory');items={}
    for f,s in GRID:
        q=runs[f,s];path=folder/f'fold{f}_seed{s}.npz';bind(path,q['prediction_payload_sha256']);need(path.stat().st_size==q['prediction_payload_bytes'],'prediction_size');items[f,s]=load_npz(path)
    path=folder/'validation_ensemble.npz';bind(path,r['validation_ensemble_payload_sha256']);need(path.stat().st_size==r['validation_ensemble_payload_bytes'],'ensemble_size');ens=load_npz(path);mean_check(items,ens,ids,anchor)
    STAGE='calibrator_records';bp=folder/'final_calibrators.json';bind(bp,r['final_calibrator_bundle_sha256']);b=read(bp);verify_seal(b);need(b['seal_sha256']==r['final_calibrator_bundle_seal_sha256'] and b['artifact_type']=='TRCG_P7B5_HISTORICAL_VALIDATION_FINAL_CALIBRATORS_V1' and b['protocol_sha256']==PINS[P] and b['runner_sha256']==PINS[S] and b['validation_membership_sha256']==r['validation_membership_sha256'] and b['validation_manifest_file_sha256']==r['validation_manifest_file_sha256'] and b['validation_subject_sha256']==r['validation_subject_sha256'] and b['validation_population']==r['validation_population'] and b['validation_ensemble_payload_sha256']==r['validation_ensemble_payload_sha256'] and b['context_payloads']==r['runs'] and b['ensemble_bindings']==bindings and b['no_test_access'] is True and b['no_model_selection'] is True and b['p7b6_final_seal_pending'] is True and set(b['calibrators'])==set(MODELS),'bundle_contract');errors={k:verify_cal(k,b['calibrators'][k],r['final_calibrators'][k],ens,ids,bindings,r['validation_membership_sha256'],r['validation_manifest_file_sha256']) for k in MODELS}
    STAGE='final_seal';protected(repo);no_test(root);fresh(root)
    for p,h in pins.items():pin(p,h)
    for k,h in {**PINS,**cfg['evidence_sha256']}.items():pin(d/k,h)
    need(read(authorization)==auth(verification),'authorization_changed');report=seal(dict(artifact_type='TRCG_P7B6_HISTORICAL_VALIDATION_SEAL_V1',status='VALIDATION_SEALED',source_sha256=sha(Path(__file__)),protocol_sha256=PINS[P],validation_result_sha256=PINS[R],validation_verification_sha256=PINS[V],validation_authorization_sha256=PINS[A],verification_sha256=sha(verification),authorization_sha256=sha(authorization),validation_population=r['validation_population'],validation_membership_sha256=r['validation_membership_sha256'],validation_manifest_file_sha256=r['validation_manifest_file_sha256'],validation_subject_sha256=r['validation_subject_sha256'],validation_labels_sha256=canon(ids['label'].tolist()),validation_contexts=9,context_prediction_payloads_verified=9,validation_ensemble_payload_sha256=r['validation_ensemble_payload_sha256'],final_calibrator_bundle_sha256=r['final_calibrator_bundle_sha256'],final_calibrator_bundle_seal_sha256=r['final_calibrator_bundle_seal_sha256'],final_calibrator_seals={k:b['calibrators'][k]['seal_sha256'] for k in MODELS},final_calibrator_records_verified=9,ensemble_probability_vectors_verified=30,maximum_objective_abs_error=max(errors.values()),local_artifact_sha256={p.relative_to(root).as_posix():h for p,h in pins.items()},original_p5_protected_pins_verified=True,no_test_payload_access_model_inference_training_calibration_fit_or_model_selection=True,test_inference_rows=0,test_execution_authorized=False,aggregate_only=True));partial.mkdir();sp=partial/'completion.json'
    with sp.open('x',encoding='utf-8',newline='\n') as f:json.dump(report,f,sort_keys=True,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    verify_seal(read(sp));need(read(sp)==report,'seal_roundtrip');no_test(root);need(not dest.exists(),'seal_exists');os.rename(partial,dest);return {**report,'completion_file_sha256':sha(dest/'completion.json')}

def main():
    global STAGE
    p=argparse.ArgumentParser(allow_abbrev=False);p.add_argument('--inputs',type=Path);p.add_argument('--repo',type=Path);m=p.add_mutually_exclusive_group(required=True);m.add_argument('--local-synthetic',action='store_true');m.add_argument('--self-test',action='store_true');m.add_argument('--execute-seal',action='store_true');p.add_argument('--verification',type=Path);p.add_argument('--authorization',type=Path);p.add_argument('--approve-local-validation-seal',action='store_true');a=p.parse_args();STAGE='synthetic';checks=synthetic()
    if a.local_synthetic:print(json.dumps({'status':'PASS','checks':checks},sort_keys=True));return
    STAGE='upstream';d=a.inputs.resolve(strict=True);repo=a.repo.resolve(strict=True)
    for k,h in PINS.items():pin(d/k,h)
    cfg,r,ep,t,c,b=aggregate(d)
    for k,h in cfg['evidence_sha256'].items():pin(d/k,h)
    protected(repo);root=repo/'p4e1/generated/historical-paired-evaluation-v1';no_test(root);fresh(root);checks.update(upstream_aggregate_and_authorization=True,protected_p5_pins=True,no_existing_seal_or_test_inference=True);v=dict(artifact_type='TRCG_P7B6_WINDOWS_VERIFICATION_V1',status='PASS',source_sha256=sha(Path(__file__)),protocol_sha256=PINS[P],validation_result_sha256=PINS[R],checks=checks,no_private_prediction_payload_access_or_model_execution=True)
    if a.self_test:print(json.dumps(v,sort_keys=True,indent=2));return
    STAGE='authorization';need(a.approve_local_validation_seal and a.verification and a.authorization and read(a.verification)==v and read(a.authorization)==auth(a.verification),'authorization_required');print(json.dumps(execute(repo,d,cfg,r,ep,t,c,b,a.verification,a.authorization),sort_keys=True,indent=2,allow_nan=False))
if __name__=='__main__':
    try:main()
    except Exception as e:
        msg=str(e);safe=isinstance(e,RuntimeError) and len(msg)<120 and all(c.isalnum() or c in '_.:-' for c in msg);print(json.dumps({'status':'STOPPED','stage':STAGE,'exception':type(e).__name__,'gate':msg if safe else None,'frames':[{'file':Path(f.filename).name,'function':f.name,'line':f.lineno} for f in traceback.extract_tb(e.__traceback__)][-6:]}),file=sys.stderr);sys.exit(1)
