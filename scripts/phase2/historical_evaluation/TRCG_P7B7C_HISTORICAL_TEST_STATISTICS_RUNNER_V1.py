#!/usr/bin/env python3
"""P7B7C: statistics only, frozen historical test predictions; never fit predictive models/calibrators. Aggregate output only."""
from __future__ import annotations
import argparse, copy, hashlib, importlib.util, json, math, os, sqlite3, sys, tempfile, traceback
from pathlib import Path
from collections import Counter
from contextlib import closing
import numpy as np
from scipy.special import expit
PINS={'TRCG_P7B_HISTORICAL_PAIRED_PROTOCOL_PENDING_V1.json': '4ad291da9fb4293a50acbb02f524f663e2c5e669dd6d026cf781c32ac403eae6', 'TRCG_PHASE2_TASK4_STATISTICS_CALIBRATION_V1.py': '9d8e7d86620ca982e91662a9929e045e38fd9b121198223dc0e9156bf38fee5f', 'TRCG_P4E7C_CORRECTED_STATISTICS_V1.py': 'a1d5a174e961b445b811d21f06beead39849b0b67bedd59331b2feaaa2ac9a6b', 'task1_p7b1_historical_metadata_preflight_v2.json': '9b6616ac8a179dc4d480c02f1a8633e3ae62dc0e4085ed0e65e8ad17360e98de', 'TRCG_P7B7B_HISTORICAL_TEST_INFERENCE_RUNNER_V1.py': '6d47b2fd7740b7b3da8198d2c78e95558af2b5dbe3fb5f66ffe77a197f3db2ba', 'TRCG_P7B6_HISTORICAL_VALIDATION_SEAL_RUNNER_V1.py': 'e21db987222318afb789387cbb7d3f224c5d03b05ab0da6e3e3215e6402a9225', 'task1_p7b2_historical_episodes_v1.json': 'e1fca8afcbd37ef311d48eb7f075548fc352182ce6e661c9f8cbd37f356546b4', 'task1_p7b3_historical_ehr_tensors_v1.json': 'a5dc5b0d7685ba398c324d8fca8e7907adb78bd2f99db9791afff8d24e1abe1b', 'task1_p7b4_historical_validation_cxr_v1.json': '4755454b588ed4dcac5907726ae4fd27da18f62c8b0f5b32e19b88bff3a0f63f', 'task1_p7b5_historical_validation_inference_v1.json': 'cc0547b9323141c8946eacc516dfcfce7524901ed5fd404ba31c00def0045a82', 'task1_p7b6_historical_validation_seal_v1.json': '1dc13390bbb10b5faa1beb72dc37d83637c215959a64019b8833c9d4e593c5fe', 'task1_p7b6_windows_verification_v1.json': 'c8a1d5e35830ccd06cbd412265c82342e10b7852f9f259a10624d54b48884dcc', 'task1_p7b7a_historical_test_cxr_v1.json': '7a58cacdd338f68d03ce554ab20c94231031ae20cf63b5501bb586d03513d6b5', 'task1_p7b7a_windows_verification_v1.json': '2e13f7734e20a43c8ae1c2964197aeacf9b07b9167999712b3f4a48a505aad44', 'task1_p7b7b_historical_test_inference_v1.json': 'dfab2663b113c41ca1ead37ac77d6bab86df10256a08a60c83cd74e28e996f1a', 'task1_p7b7b_windows_verification_v1.json': '3cbe0b911cda3cf0a61f6f55cce2ac41ee248cce60fff4f225ab29584a30580e', 'TRCG_P7B7B_TEST_INFERENCE_AUTHORIZATION_V1.json': 'e3cbd184f59bcb2a7ee7aa814665d07893a4c822de11ddb76ef7751c5a778673', 'TRCG_P7B7A_TEST_CXR_AUTHORIZATION_V1.json': '60d09dfd412e8e20854bae4be0c2e52aac557bc0fe321687aaf0613c47b20073', 'TRCG_P7B6_VALIDATION_SEAL_AUTHORIZATION_V1.json': '3814d762f04a21c40a9184177a9326156e6356195e5af0b79247e892cfc94441', 'TRCG_P7B5_VALIDATION_INFERENCE_AUTHORIZATION_V1.json': '63b6c90140501e03d297a3e9d5a26d535c2202a72dd13adf21c79f857e54d5b2'}
P='TRCG_P7B_HISTORICAL_PAIRED_PROTOCOL_PENDING_V1.json'
R='task1_p7b7b_historical_test_inference_v1.json'
V='task1_p7b7b_windows_verification_v1.json'
A='TRCG_P7B7B_TEST_INFERENCE_AUTHORIZATION_V1.json'
S='TRCG_P7B7B_HISTORICAL_TEST_INFERENCE_RUNNER_V1.py'
E='task1_p7b2_historical_episodes_v1.json'
T='task1_p7b3_historical_ehr_tensors_v1.json'
C='task1_p7b7a_historical_test_cxr_v1.json'
Z='task1_p7b6_historical_validation_seal_v1.json'
VAL='task1_p7b5_historical_validation_inference_v1.json'
OLD='TRCG_PHASE2_TASK4_STATISTICS_CALIBRATION_V1.py'
CORR='TRCG_P4E7C_CORRECTED_STATISTICS_V1.py'
METRIC_PIN='8f7192ed31a46a96c808db5c70c845de9aeaaa9189f9e5dbe4614867f4a452f3'
GRID=[(f,s) for f in (2,3,4) for s in (42,43,44)]
MODELS=('ehr','cxr','frozen_mlp','safe_trcg','p4_null_w','p4_a_w','p5_null_u','attention','medfuse_style')
ALL=MODELS+('late_fusion',)
SCALES=('raw','context_calibrated','final_calibrated')
METRICS=('auroc','auprc','brier','log_loss')
COMPARATORS=('ehr','cxr','frozen_mlp','p4_null_w','p4_a_w','p5_null_u','attention','medfuse_style','late_fusion')
B=1999; SEED=20261208
STAGE='setup'
def need(ok,gate):
    if not ok: raise RuntimeError(gate)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def canon(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def pin(p,h):need(p.is_file() and not p.is_symlink() and p.resolve()==p and sha(p)==h,'pin:'+p.name)
def seal(x):return {**x,'seal_sha256':canon({k:v for k,v in x.items() if k!='seal_sha256'})}
def verify_seal(x):need(x==seal(x),'canonical_seal')
def load(name,p):
    spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
def grid(rows):
    g={(x['fold'],x['seed']):x for x in rows};need(len(rows)==len(g)==9 and set(g)==set(GRID),'context_grid');return g
def population(rows):return dict(stays=len(rows),subjects=len({r['subject_id'] for r in rows}),deaths=sum(r['label'] for r in rows))
def manifest(m,split,e):
    verify_seal(m);need(m['artifact_type']=='TRCG_P7B2_PRIVATE_SPLIT_MANIFEST_V1' and m['split']==split and m['protocol_sha256']==PINS[P] and m['preflight_sha256']==e['preflight_sha256'] and m['seal_sha256']==e['splits'][split]['manifest_seal_sha256'],'manifest_contract');rows=m['rows'];need(rows==sorted(rows,key=lambda x:x['stay_id']) and len(rows)==len({r['stay_id'] for r in rows}) and all(r['split']==split and type(r['primary']) is bool and type(r['label']) is int and r['label'] in (0,1) and all(isinstance(r[k],str) and r[k].isdigit() for k in ('stay_id','subject_id','hadm_id')) for r in rows),'manifest_identity');g='test_union' if split=='test' else 'validation';need(canon(rows)==e['membership_sha256'][g] and population(rows)==e['population'][g],'manifest_population');pr=[r for r in rows if r['primary']];need((canon(pr)==e['membership_sha256']['test_conservative_primary'] and population(pr)==e['population']['test_conservative_primary']) if split=='test' else len(pr)==len(rows),'primary_membership');return rows
def load_npz(p):
    with np.load(p,allow_pickle=False) as z:
        need(len(z.files)==len(set(z.files)),'duplicate_npz_key');return {k:z[k].copy() for k in z.files}
def ids(rows):return {k:np.asarray([r[k] for r in rows],dtype=np.int64 if k=='label' else str) for k in ('stay_id','subject_id','label')}
def probability(p,n):return p.shape==(n,) and p.dtype==np.float64 and np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
def payload(x,identity,anchor,scales,primary=None):
    n=len(anchor);keys=set(identity)|{'anchor_valid'}|{f'{s}__{k}' for s in scales for k in ALL}
    if primary is not None:keys.add('primary_member')
    need(set(x)==keys and all(x[k].dtype==v.dtype and np.array_equal(x[k],v) for k,v in identity.items()) and x['anchor_valid'].dtype==np.float32 and np.array_equal(x['anchor_valid'],anchor),'prediction_identity')
    if primary is not None:need(x['primary_member'].dtype==np.bool_ and np.array_equal(x['primary_member'],primary),'primary_prediction_membership')
    for s in scales:
        need(all(probability(x[f'{s}__{k}'],n) for k in ALL),'probability_contract');need(np.array_equal(x[f'{s}__late_fusion'],(x[f'{s}__ehr']+x[f'{s}__cxr'])/2),'late_fusion')
def logit(p):
    q=np.clip(p,1e-6,1-1e-6);return np.log(q)-np.log1p(-q)
def reconstruct(items,ens,identity,anchor,primary,records):
    need(set(items)==set(GRID) and set(records)==set(MODELS),'ensemble_grid');payload(ens,identity,anchor,SCALES,primary)
    for x in items.values():payload(x,identity,anchor,SCALES[:2])
    for s in SCALES[:2]:
        for k in MODELS:need(np.array_equal(ens[f'{s}__{k}'],np.mean(np.stack([items[g][f'{s}__{k}'] for g in GRID]),axis=0,dtype=np.float64)),'ensemble_mean')
    for k in MODELS:
        rec=records[k];verify_seal(rec);a,b=rec['slope'],rec['intercept'];need(math.isfinite(a) and a>=1e-8 and math.isfinite(b),'calibrator_parameter');need(np.array_equal(ens[f'final_calibrated__{k}'],expit(a*logit(ens[f'raw__{k}'])+b)),'final_probability')
def bootstrap(y,subjects,preds,old,n=B,seed=SEED):
    # Original centered bootstrap, one historical test population (not nine folds of subjects).
    need(len(y)==len(subjects) and np.unique(y).size==2 and set(preds)==set(ALL),'bootstrap_inputs')
    groups=old.grouped_subjects(np.zeros(len(y),dtype=int),subjects);clusters=[np.asarray(v,dtype=int) for k,v in sorted(groups.items())];rng=np.random.default_rng(seed)
    points={m:old.metric_values(y,preds[m]) for m in ALL};draws=[];invalid=0
    for _ in range(n):
        idx=np.concatenate([clusters[int(i)] for i in rng.integers(0,len(clusters),size=len(clusters))]);yb=y[idx]
        if np.unique(yb).size!=2:invalid+=1;continue
        draws.append([[v[k] for k in METRICS] for v in (old.metric_values(yb,preds[m][idx]) for m in ALL)])
    valid=n-invalid;need(valid>=int(n*.95) and valid>0,'bootstrap_validity');d=np.asarray(draws,dtype=float);need(d.shape==(valid,10,4) and np.isfinite(d).all(),'bootstrap_finite')
    ci={m:{k:{'estimate':points[m][k],'ci_lower':float(np.quantile(d[:,i,j],.025)),'ci_upper':float(np.quantile(d[:,i,j],.975))} for j,k in enumerate(METRICS)} for i,m in enumerate(ALL)}
    a=ALL.index('safe_trcg');out=[]
    for m in COMPARATORS:
        b=ALL.index(m)
        for j,k in enumerate(METRICS):
            delta=float(points['safe_trcg'][k]-points[m][k]);v=d[:,a,j]-d[:,b,j];q=np.quantile(v,[.025,.975]);ex=int(np.count_nonzero(np.abs(v-delta)>=abs(delta)-1e-12));out.append(dict(model_a='safe_trcg',model_b=m,metric=k,observed_model_a_minus_b=delta,paired_cluster_bootstrap_ci_lower=float(q[0]),paired_cluster_bootstrap_ci_upper=float(q[1]),centered_bootstrap_p_two_sided_approximate=(ex+1)/(valid+1),centered_exceedance_draws=ex,valid_replicates=valid,invalid_single_class_replicates=invalid))
    pk='centered_bootstrap_p_two_sided_approximate';joint=old.holm_adjust([r[pk] for r in out]);need(len(out)==36,'comparison_inventory')
    for name,start,end in [('primary_4',0,4),('secondary_32',4,36)]:
        adj=old.holm_adjust([r[pk] for r in out[start:end]])
        for i,r in enumerate(out[start:end]):r.update(family=name,holm_adjusted_p=float(adj[i]),holm_significant_at_0_05=bool(adj[i]<=.05),joint_36_holm_sensitivity_p=float(joint[start+i]),joint_36_significant_at_0_05=bool(joint[start+i]<=.05))
    return ci,out,dict(requested=n,valid=valid,invalid_single_class=invalid,seed=seed,clusters=len(clusters))
def analyze(ens,items,old,corr,n=B):
    results={};var={};primary=ens['primary_member'];need(primary.any() and (~primary).any(),'sensitivity_subset')
    for name,mask in [('primary',primary),('sensitivity_union',np.ones(len(primary),bool))]:
        y=ens['label'][mask];u=ens['subject_id'][mask];metrics={};diagnostics={};context={};variability={}
        for s in SCALES:
            metrics[s]={};diagnostics[s]={}
            for m in ALL:
                p=ens[f'{s}__{m}'][mask];metrics[s][m]=old.metric_values(y,p);dg=old.calibration_diagnostic(y,p);dg.update(corr.reliability(y,p));diagnostics[s][m]=dg
        for g in GRID:context[f'fold{g[0]}_seed{g[1]}']={s:{m:old.metric_values(y,items[g][f'{s}__{m}'][mask]) for m in ALL} for s in SCALES[:2]}
        for s in SCALES[:2]:variability[s]={m:{k:old._summary([v[s][m][k] for v in context.values()]) for k in METRICS} for m in ALL}
        results[name]=dict(population=dict(stays=len(y),subjects=len(set(u)),deaths=int(y.sum()),invalid_anchors=int((ens['anchor_valid'][mask]==0).sum())),metrics=metrics,calibration_diagnostics=diagnostics,context_metrics=context,context_variability=variability)
    y=ens['label'][primary];u=ens['subject_id'][primary];p={m:ens[f'final_calibrated__{m}'][primary] for m in ALL};ci,comparisons,bs=bootstrap(y,u,p,old,n)
    sensitivity_delta={s:{m:{k:results['sensitivity_union']['metrics'][s][m][k]-results['primary']['metrics'][s][m][k] for k in METRICS} for m in ALL} for s in SCALES}
    return dict(populations=results,primary_final_calibrated_metric_intervals=ci,paired_comparisons=comparisons,bootstrap=bs,ambiguity_sensitivity_union_minus_primary=sensitivity_delta)
def reject(fn):
    try:fn()
    except (ValueError,RuntimeError,ArithmeticError):return True
    raise RuntimeError('synthetic_negative_gate')
def synthetic(old,corr):
    rng=np.random.default_rng(312);n=90;identity={'stay_id':np.array([str(i+100) for i in range(n)]),'subject_id':np.array([str(i//2+200) for i in range(n)]),'label':np.tile(np.array([0,1,0],np.int64),30)};anchor=np.ones(n,np.float32);anchor[0]=0;primary=np.ones(n,bool);primary[1]=False;items={};records={}
    for g in GRID:
        x={**identity,'anchor_valid':anchor}
        for s in SCALES[:2]:
            for j,m in enumerate(MODELS):x[f'{s}__{m}']=expit(rng.normal(-1+.35*identity['label'],.8,n)+j*.01).astype(np.float64)
            x[f'{s}__late_fusion']=(x[f'{s}__ehr']+x[f'{s}__cxr'])/2
        items[g]=x
    ens={**identity,'anchor_valid':anchor,'primary_member':primary}
    for s in SCALES[:2]:
        for m in MODELS:ens[f'{s}__{m}']=np.mean(np.stack([items[g][f'{s}__{m}'] for g in GRID]),axis=0,dtype=np.float64)
        ens[f'{s}__late_fusion']=(ens[f'{s}__ehr']+ens[f'{s}__cxr'])/2
    for j,m in enumerate(MODELS):
        records[m]=seal(dict(slope=.9+j*.01,intercept=-.1));r=records[m];ens[f'final_calibrated__{m}']=expit(r['slope']*logit(ens[f'raw__{m}'])+r['intercept'])
    ens['final_calibrated__late_fusion']=(ens['final_calibrated__ehr']+ens['final_calibrated__cxr'])/2
    reconstruct(items,ens,identity,anchor,primary,records);checks={'nine_context_three_scale_reconstruction':True}
    for key,field in [('identity_mismatch_rejected','stay_id'),('primary_flag_mismatch_rejected','primary_member'),('anchor_mismatch_rejected','anchor_valid'),('mean_mismatch_rejected','raw__frozen_mlp'),('late_mismatch_rejected','raw__late_fusion'),('final_mismatch_rejected','final_calibrated__safe_trcg')]:
        bad=copy.deepcopy(ens);bad[field][0]=bad[field][1] if field=='stay_id' else (not bool(bad[field][0]) if field in ('primary_member','anchor_valid') else .999);checks[key]=reject(lambda:reconstruct(items,bad,identity,anchor,primary,records))
    bad=copy.deepcopy(records);bad['ehr']['slope']=.1;checks['tampered_calibrator_rejected']=reject(lambda:reconstruct(items,ens,identity,anchor,primary,bad))
    a=analyze(ens,items,old,corr,n=41);need(len(a['paired_comparisons'])==36 and a['populations']['primary']['population']['stays']==89 and a['populations']['sensitivity_union']['population']['stays']==90,'synthetic_population');checks['sensitivity_and_comparison_inventory']=True
    # Independently compare with the original centered-bootstrap implementation on the same one-stratum population.
    y=identity['label'][primary];u=identity['subject_id'][primary];pred={m:ens[f'final_calibrated__{m}'][primary] for m in ALL};orig_models,orig_pairs=old.MODELS,old.COMPARISONS
    try:
        old.MODELS=ALL;old.COMPARISONS=tuple(('safe_trcg',m) for m in COMPARATORS);original=old.centered_bootstrap_family(dict(labels=y,subjects=u,folds=np.zeros(len(y),int),pred={'calibrated':pred}),n=41,seed=SEED)
    finally:old.MODELS,old.COMPARISONS=orig_models,orig_pairs
    need(all(all(r[k]==v for k,v in q.items()) for r,q in zip(a['paired_comparisons'],original,strict=True)),'original_bootstrap_parity');checks['original_centered_bootstrap_exact_parity']=True
    need(np.allclose(old.holm_adjust([.01,.04,.03,.002]),[.03,.06,.06,.008]),'holm_fixture');checks['holm_known_fixture']=True
    need(all(sum(b['count'] for b in q['bins'])==89 for q in a['populations']['primary']['calibration_diagnostics']['final_calibrated'].values()),'reliability_inventory');checks['reliability_bin_inventory']=True
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/'invented.npz';np.savez_compressed(p,**ens);reconstruct(items,load_npz(p),identity,anchor,primary,records)
    checks['private_npz_roundtrip']=True
    return checks

def auth(verification):
    return dict(artifact_type='TRCG_P7B7C_TEST_STATISTICS_AUTHORIZATION_V1',runner_sha256=sha(Path(__file__)),protocol_sha256=PINS[P],test_inference_result_sha256=PINS[R],validation_seal_result_sha256=PINS[Z],verification_sha256=sha(verification),test_prediction_access=True,test_statistics=True,diagnostic_calibration_regression=True,model_deserialization=False,model_inference=False,image_decode=False,training=False,preprocessor_fit=False,predictive_calibration_fit=False,model_selection=False)

def metadata(d,repo,old):
    pins={d/k:h for k,h in PINS.items()};[pin(p,h) for p,h in pins.items()];cfg,r,v,e,t,c,z,val=map(read,[d/k for k in (P,R,V,E,T,C,Z,VAL)])
    need(cfg['executable'] is False and not any(cfg['authorization'].values()) and cfg['models']==list(ALL) and cfg['statistics']['bootstrap_replicates']==B and cfg['statistics']['bootstrap_seed']==SEED and cfg['statistics']['metrics']==list(METRICS),'protocol')
    for k,h in cfg['evidence_sha256'].items():pin(d/k,h);pins[d/k]=h
    for k,f in [('source_sha256',S),('protocol_sha256',P),('episode_result_sha256',E),('tensor_result_sha256',T),('test_cxr_result_sha256',C),('validation_seal_result_sha256',Z),('verification_sha256',V),('authorization_sha256',A)]:need(r[k]==PINS[f],'inference_binding')
    for k in ('source_sha256','protocol_sha256','tensor_result_sha256','test_cxr_result_sha256','validation_seal_result_sha256','validation_seal_sha256'):need(v[k]==r[k],'verification_binding')
    need(v['status']=='PASS' and len(v['checks'])==21 and all(x is True for x in v['checks'].values()) and v['no_test_payload_decode_checkpoint_deserialization_or_model_execution'] is True and v['original_p5_protected_pins_verified'] is True,'prior_verification')
    expected_auth=dict(artifact_type='TRCG_P7B7B_TEST_INFERENCE_AUTHORIZATION_V1',runner_sha256=PINS[S],protocol_sha256=PINS[P],tensor_result_sha256=PINS[T],test_cxr_result_sha256=PINS[C],validation_seal_result_sha256=PINS[Z],validation_seal_sha256=z['seal_sha256'],verification_sha256=PINS[V],test_payload_access=True,test_inference=True,model_deserialization=True,final_calibrator_application=True,image_decode=False,training=False,preprocessor_fit=False,calibration_fit=False,model_selection=False,test_evaluation=False);need(read(d/A)==expected_auth,'prior_authorization')
    need(r['status']=='TEST_INFERENCE_COMPLETE' and r['statistics_pending'] is True and r['aggregate_only'] is True and r['original_p5_protected_pins_verified'] is True and r['no_image_decode_training_preprocessor_fit_calibration_fit_model_selection_or_performance_evaluation'] is True and r['model_families']==list(ALL) and r['scales']==list(SCALES),'inference_contract')
    need(all(r[k]==v for k,v in dict(test_contexts=9,logical_context_stays=11043,base_model_context_stay_predictions=99387,derived_late_context_stay_predictions=11043,logical_model_family_stay_predictions=110430,invalid_anchor_context_bypasses=153,final_calibrators_applied=9,new_calibration_fits=0,test_performance_evaluations=0).items()),'inference_counts')
    need(r['test_population']==c['test_population']==e['population']['test_union']==t['population']['test_union']==dict(stays=1227,subjects=1114,deaths=176) and r['test_primary_population']==c['test_primary_population']==e['population']['test_conservative_primary']==t['population']['test_conservative_primary']==dict(stays=1226,subjects=1113,deaths=175),'populations')
    need(r['test_membership_sha256']==c['test_membership_sha256']==e['membership_sha256']['test_union']==t['membership_sha256']['test_union'] and r['test_primary_membership_sha256']==c['test_primary_membership_sha256']==e['membership_sha256']['test_conservative_primary']==t['membership_sha256']['test_conservative_primary'] and r['test_manifest_file_sha256']==e['splits']['test']['manifest_file_sha256'],'membership_bindings')
    rg,fg,tg=grid(r['runs']),grid(cfg['frozen_grid']),grid(t['bindings']);need(all(rg[g]['calibrator_bundle_sha256']==fg[g]['calibrator_bundle_sha256']==tg[g]['calibrator_bundle_sha256'] and rg[g]['stays']==1227 and rg[g]['subjects']==1114 and rg[g]['deaths']==176 and rg[g]['valid_anchors']==1210 and rg[g]['base_model_count']==9 and rg[g]['derived_model_count']==1 and 0<=rg[g]['cxr_entropy_max_abs_error']<=5e-5 for g in GRID),'context_counts')
    need(z['status']=='VALIDATION_SEALED' and z['test_execution_authorized'] is False and z['test_inference_rows']==0 and z['no_test_payload_access_model_inference_training_calibration_fit_or_model_selection'] is True and z['final_calibrator_records_verified']==9 and z['context_prediction_payloads_verified']==9 and z['ensemble_probability_vectors_verified']==30 and z['maximum_objective_abs_error']<=1e-12 and r['validation_seal_sha256']==z['seal_sha256'] and r['validation_completion_file_sha256']==z['completion_file_sha256'] and r['final_calibrator_bundle_sha256']==z['final_calibrator_bundle_sha256']==val['final_calibrator_bundle_sha256'] and r['final_calibrator_seals']==z['final_calibrator_seals']=={k:q['seal_sha256'] for k,q in val['final_calibrators'].items()},'validation_seal')
    root=repo/'p4e1/generated/historical-paired-evaluation-v1';need(root.resolve()==root and root.is_dir(),'root');marker=root/'validation-seal-v1/completion.json';pin(marker,z['completion_file_sha256']);pins[marker]=z['completion_file_sha256'];mark=read(marker);need(mark=={k:v for k,v in z.items() if k!='completion_file_sha256'},'seal_marker');verify_seal(mark)
    need(len(z['local_artifact_sha256'])==40,'sealed_inventory')
    for rel,h in z['local_artifact_sha256'].items():
        path=root/rel;need(path.is_relative_to(root) and path.resolve()==path and 'test' not in Path(rel).parts,'sealed_path');pin(path,h);pins[path]=h
    for rel in ('test-evaluation-v1','test-evaluation-v1.partial','test-inference-v1.partial','cxr-representations-v1/test.partial'):
        need(not (root/rel).exists(),'existing_output_or_partial')
    folder=root/'test-inference-v1';need(folder.resolve()==folder and folder.is_dir(),'test_folder');need({p.name for p in folder.iterdir()}=={'completion.json','test_ensemble.npz'}|{f'fold{f}_seed{s}.npz' for f,s in GRID},'test_folder_inventory')
    marker=folder/'completion.json';need(marker.resolve()==marker and read(marker)==r,'inference_completion_marker');pins[marker]=sha(marker)
    mpath=repo/'p4/evaluation_statistics.py';pin(mpath,METRIC_PIN);pins[mpath]=METRIC_PIN;old.verify_protected(repo)
    return root,pins,cfg,r,e,t,c,z,val

def execute(d,repo,u,old,corr,verification,authorization):
    global STAGE
    root,pins,cfg,r,e,t,c,z,val=u;folder=root/'test-inference-v1';dest=root/'test-evaluation-v1';partial=root/'test-evaluation-v1.partial'
    def bind(path,h):pin(path,h);pins[path]=h
    STAGE='test_manifest';mp=root/'episodes-v1/test/manifest.json';bind(mp,r['test_manifest_file_sha256']);rows=manifest(read(mp),'test',e);vr=manifest(read(root/'episodes-v1/val/manifest.json'),'val',e);need(not ({x['subject_id'] for x in rows}&{x['subject_id'] for x in vr}),'validation_test_overlap');need(canon(sorted((x['stay_id'],x['image_sha256']) for x in rows))==c['test_image_chain_sha256'],'test_image_chain');identity=ids(rows);primary=np.asarray([x['primary'] for x in rows],bool);need(int((~primary).sum())==1 and int(identity['label'][~primary].sum())==1,'ambiguous_positive')
    # Anchor flags authenticated from the actual tensor stores, using only identity metadata columns.
    STAGE='anchor_metadata';anchor=None
    for f in (2,3,4):
        q=t['splits']['test'][str(f)];db=root/f'tensors-v1/test/fold{f}/tensors.sqlite3';bind(db,q['database_sha256']);bind(db.parent/'binding.json',q['binding_file_sha256']);need(db.stat().st_size==q['database_bytes'],'tensor_size')
        with closing(sqlite3.connect(db.as_uri()+'?mode=ro',uri=True)) as con:
            meta=con.execute('SELECT stay_id,subject_id,label,primary_member,cxr_elapsed_num,cxr_elapsed_den,anchor_valid FROM tensors ORDER BY ordinal').fetchall()
        need(len(meta)==len(rows) and all(x[:6]==(v['stay_id'],v['subject_id'],v['label'],int(v['primary']),str(v['cxr_elapsed_num']),str(v['cxr_elapsed_den'])) and x[6] in (0,1) for x,v in zip(meta,rows,strict=True)),'tensor_identity');a=np.asarray([x[6] for x in meta],np.float32);need(int(a.sum())==1210 and int(a[primary].sum())==1209,'anchor_inventory');need(anchor is None or np.array_equal(anchor,a),'anchor_fold_identity');anchor=a
    # The already-sealed predictions are the only quantitative clinical payloads loaded.
    STAGE='frozen_predictions';items={}
    for g,q in grid(r['runs']).items():
        p=folder/f'fold{g[0]}_seed{g[1]}.npz';bind(p,q['prediction_payload_sha256']);need(p.stat().st_size==q['prediction_payload_bytes'],'prediction_size');items[g]=load_npz(p)
    p=folder/'test_ensemble.npz';bind(p,r['test_ensemble_payload_sha256']);need(p.stat().st_size==r['test_ensemble_payload_bytes'],'ensemble_size');ens=load_npz(p)
    bp=root/'validation-inference-v1/final_calibrators.json';bind(bp,r['final_calibrator_bundle_sha256']);bundle=read(bp);verify_seal(bundle);need(bundle['seal_sha256']==z['final_calibrator_bundle_seal_sha256'] and bundle['validation_membership_sha256']==z['validation_membership_sha256'] and bundle['validation_population']==z['validation_population'] and bundle['no_test_access'] is True and bundle['no_model_selection'] is True and set(bundle['calibrators'])==set(MODELS),'calibrator_bundle')
    records=bundle['calibrators']
    for k,rec in records.items():
        verify_seal(rec);md=rec['metadata'];summary=val['final_calibrators'][k];need(rec['seal_sha256']==z['final_calibrator_seals'][k] and summary==dict(slope=rec['slope'],intercept=rec['intercept'],optimization=rec['optimization'],seal_sha256=rec['seal_sha256'],ensemble_binding_sha256=md['ensemble_binding_sha256'],raw_ensemble_probability_sha256=md['raw_ensemble_probability_sha256']) and md['fit_role']=='historical_validation' and md['historical_test_accessed'] is False and md['historical_validation_accessed'] is True and md['sample_weighting']=='equal_total_weight_per_subject' and md['input_transform']=='logit_of_raw_probability_mean_clipped_1e-6','calibrator_identity')
    reconstruct(items,ens,identity,anchor,primary,records)
    STAGE='statistics';print('P7B7C_PREDICTIONS_AUTHENTICATED',file=sys.stderr,flush=True);analysis=analyze(ens,items,old,corr)
    need(len(analysis['paired_comparisons'])==36 and len(analysis['primary_final_calibrated_metric_intervals'])==10 and analysis['bootstrap']['requested']==B,'statistics_inventory')
    for key,expected in [('primary',r['test_primary_population']),('sensitivity_union',r['test_population'])]:need(analysis['populations'][key]['population']=={**expected,'invalid_anchors':17},'analysis_population')
    STAGE='final_protection';[pin(p,h) for p,h in pins.items()];old.verify_protected(repo);need(read(authorization)==auth(verification),'authorization_changed');need(not dest.exists() and not partial.exists(),'output_exists')
    report=seal(dict(artifact_type='TRCG_P7B7C_HISTORICAL_TEST_STATISTICS_V1',status='TEST_STATISTICS_COMPLETE',source_sha256=sha(Path(__file__)),protocol_sha256=PINS[P],test_inference_result_sha256=PINS[R],validation_seal_result_sha256=PINS[Z],validation_seal_sha256=z['seal_sha256'],test_ensemble_payload_sha256=r['test_ensemble_payload_sha256'],test_membership_sha256=r['test_membership_sha256'],test_primary_membership_sha256=r['test_primary_membership_sha256'],final_calibrator_bundle_sha256=r['final_calibrator_bundle_sha256'],final_calibrator_seals=r['final_calibrator_seals'],verification_sha256=sha(verification),authorization_sha256=sha(authorization),model_families=list(ALL),scales=list(SCALES),primary_scale='final_calibrated',context_prediction_payloads_verified=9,ensemble_probability_vectors_verified=30,final_calibrators_verified=9,primary_comparisons=4,secondary_comparisons=32,bootstrap_replicates=B,bootstrap_seed=SEED,bootstrap_method='unstratified historical-test patient cluster resampling, repeated clusters retain all stays, common draws across models and metrics, original centered approximate test and percentile intervals',sensitivity_method='descriptive same-prediction union-minus-primary, no additional hypothesis tests',diagnostics_method='original unpenalized diagnostic slope/intercept and CITL, ten equal-width reliability bins, not predictive calibration',context_variability_method='nine individual raw and context-calibrated contexts, sample SD descriptive; no per-context final ensemble calibration',classification=cfg['classification'],aggregate_only=True,original_p5_protected_pins_verified=True,no_model_deserialization_inference_training_preprocessor_fit_predictive_calibration_fit_or_model_selection=True,**analysis))
    partial.mkdir();p=partial/'completion.json'
    with p.open('x',encoding='utf-8',newline='\n') as f:json.dump(report,f,sort_keys=True,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    need(read(p)==report,'completion_roundtrip');need(not dest.exists(),'destination_exists');os.rename(partial,dest);return {**report,'completion_file_sha256':sha(dest/'completion.json')}

def main():
    global STAGE
    p=argparse.ArgumentParser(allow_abbrev=False);p.add_argument('--inputs',type=Path,required=True);p.add_argument('--repo',type=Path);g=p.add_mutually_exclusive_group(required=True);g.add_argument('--local-synthetic',action='store_true');g.add_argument('--self-test',action='store_true');g.add_argument('--execute-statistics',action='store_true');p.add_argument('--verification',type=Path);p.add_argument('--authorization',type=Path);p.add_argument('--approve-local-test-statistics',action='store_true');a=p.parse_args();d=a.inputs.resolve(strict=True);sys.dont_write_bytecode=True
    for k in (OLD,CORR):pin(d/k,PINS[k])
    old=load('_p7b7c_old',d/OLD);corr=load('_p7b7c_corr',d/CORR)
    if a.local_synthetic:
        # Only the production metric module is not supplied in the transfer archive.
        # The reference metric fixture allows original bootstrap/diagnostic/Holm code to run locally.
        from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss,log_loss
        old.metric_values=lambda y,p:dict(auroc=float(roc_auc_score(y,p)),auprc=float(average_precision_score(y,p)),brier=float(brier_score_loss(y,p)),log_loss=float(log_loss(y,p,labels=[0,1])))
        STAGE='local_synthetic';print(json.dumps(dict(status='PASS',checks=synthetic(old,corr),metric_source='sklearn synthetic reference only'),sort_keys=True));return
    need(a.repo is not None,'repo_required');repo=a.repo.resolve(strict=True);sys.path.insert(0,str(repo));STAGE='metadata';u=metadata(d,repo,old)
    import p4.evaluation_statistics as ms
    need(Path(ms.__file__).resolve()==repo/'p4/evaluation_statistics.py','metric_import')
    STAGE='synthetic';checks=synthetic(old,corr);checks.update(prior_inference_and_authorization=True,validation_seal_and_40_artifact_hashes=True,protocol_and_protected_p5_pins=True,original_metric_source=True,no_existing_statistics=True)
    ver=dict(artifact_type='TRCG_P7B7C_WINDOWS_VERIFICATION_V1',status='PASS',source_sha256=sha(Path(__file__)),protocol_sha256=PINS[P],test_inference_result_sha256=PINS[R],validation_seal_result_sha256=PINS[Z],checks=checks,no_test_prediction_payload_decode_or_model_execution=True,original_p5_protected_pins_verified=True)
    if a.self_test:print(json.dumps(ver,sort_keys=True,indent=2,allow_nan=False));return
    STAGE='authorization';need(a.approve_local_test_statistics and a.verification and a.authorization,'authorization_required');need(read(a.verification)==ver and read(a.authorization)==auth(a.verification),'authorization_binding');u[1][a.verification.resolve()]=sha(a.verification);u[1][a.authorization.resolve()]=sha(a.authorization)
    print(json.dumps(execute(d,repo,u,old,corr,a.verification,a.authorization),sort_keys=True,indent=2,allow_nan=False))
if __name__=='__main__':
    try:main()
    except Exception as e:
        msg=str(e);safe=type(e) in (RuntimeError,ValueError) and len(msg)<100 and all(c.isalnum() or c in '_.:-' for c in msg);print(json.dumps({'status':'STOPPED','stage':STAGE,'exception':type(e).__name__,'gate':msg if safe else None,'frames':[{'file':Path(f.filename).name,'function':f.name,'line':f.lineno} for f in traceback.extract_tb(e.__traceback__)][-6:]}),file=sys.stderr);sys.exit(1)
