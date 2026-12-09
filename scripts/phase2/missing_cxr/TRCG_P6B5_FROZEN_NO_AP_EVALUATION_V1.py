#!/usr/bin/env python3
"""P6B5, approved P6B2: retrospective no-recorded-AP frozen EHR evaluation.
No fitting, raw scans, paired holdout episodes, or modification of upstream artifacts.
Synthetic mode does not read clinical tensor payloads or deserialize clinical weights.
"""
from __future__ import annotations
import argparse, hashlib, json, os, sys, tempfile, traceback, time
from pathlib import Path
from contextlib import closing
from collections import defaultdict
import numpy as np
import torch
from torch.utils.data import Dataset,DataLoader

PINS = {
 'TRCG_P6B4B_EHR_TENSOR_RUNNER_V1.py':'b9b67189e616f321af7ec8730d69fc7961272f87d4e15141c73e7ef0ac653002',
 'task1_p6b4b_tensors_v1.json':'0cc302a87cfb31c622c7b483df70e7dfdd09bc9cae2947b9585c12ae24db3970',
 'task1_p6b4b_windows_verification_v1.json':'fc1362170c85064c6f93796decf2dfba836112e0e1cb9ef61f9fdd92d916b79d',
 'TRCG_P4E7B_OUTER_EVALUATION_V1.py':'91ba9f21ae6ce042647119d870008b695f8028784fc9549cc37009233a94ca0b',
 'TRCG_P4E5_TRAINING_SCHEDULE_PENDING_V3.json':'95be5423dc63e2472ae3fe36c3c2795574688844dad230a4628428ecda70f9be',
 'TRCG_PHASE2_TASK1_REPLAY_PREFLIGHT_V1.py':'1baadf838e58fe9a5ac586c384b11a94486f748240397f7641b6e715729e5c54',
}
PROTOCOL='1c09c31f654508eea0ac663125f1127d35b7a00ea8be0aa59f98f9e796aff245'
TENSORS=PINS['task1_p6b4b_tensors_v1.json']; TENSOR_VERIFY=PINS['task1_p6b4b_windows_verification_v1.json']
GRID=[(f,s) for f in (2,3,4) for s in (42,43,44)]
FIELDS=('times','values','categories','mask','delta'); SCALES=('raw','calibrated'); METRICS=('auroc','auprc','brier','log_loss')
BOOTSTRAP_SEED=20261206; REPS=1999; STAGE='setup'

def need(ok,tag):
    if not ok:raise RuntimeError(tag)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def canon(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def pin(p,h):need(Path(p).is_file() and not Path(p).is_symlink() and sha(p)==h,'pin:'+Path(p).name)
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def lock_protocol():return {'bootstrap_seed':BOOTSTRAP_SEED,'replicates':REPS,'bootstrap':'unstratified subject cluster resampling with replacement, retain all stays including repeated clusters; percentile 95% intervals; same draws for both scales within population; separate population-specific RNGs with same fixed seed; reject single-class draws, cap at 10x attempts','cpu_fp32_batch_size':16,'cpu_threads':8,'ensemble':'equal mean of nine probabilities after context-specific raw sigmoid or frozen Platt','primary':'conservative 4039','sensitivity':'4040 union','fallback':'same EHR vector, no separate inference or significance test','metrics':list(METRICS),'no_training_or_refit':True}
class NoAPDataset(Dataset):
    def __init__(self,c,rows,t):
        need(c.execute('PRAGMA integrity_check').fetchone()==('ok',),'tensor_integrity');self.rows=[];self.identity=[];self.cells=0;self.length=0
        for i,q in enumerate(c.execute('SELECT ordinal,stay_id,subject_id,label,primary_member,observed_cells,episode_rows,ehr48,ehr48_sha FROM tensors ORDER BY ordinal')):
            need(i<len(rows),'extra_tensor');j,sid,sub,y,primary,n,k,b,h=q;r=rows[i]
            need((j,sid,sub,y,primary)==(i,r['stay_id'],r['subject_id'],r['label'],int(r['primary'])),'tensor_identity');need(n>0 and k>0 and hashlib.sha256(b).hexdigest()==h,'tensor_digest_or_empty')
            a=t.unpack_tensor(b,n);need(len(a['times'])==k,'tensor_length');self.rows.append(a);self.identity.append((sid,sub,y,primary));self.cells+=n;self.length+=k
        need(len(self.rows)==len(rows) and len(rows)>0,'tensor_inventory')
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):
        a=self.rows[i];sid,_,y,_=self.identity[i]
        return {k:torch.as_tensor(a[k],dtype=torch.long if k=='categories' else torch.float32) for k in FIELDS},torch.tensor(float(y)),sid
@torch.inference_mode()
def forward(model,ds,collate):
    need(not model.training and not any(p.requires_grad for p in model.parameters()),'not_frozen');out=[];offset=0
    for e,y,ids in DataLoader(ds,batch_size=16,shuffle=False,collate_fn=collate,num_workers=0):
        n=len(ids);need(list(ids)==[r[0] for r in ds.identity[offset:offset+n]] and np.array_equal(y.numpy(),[r[2] for r in ds.identity[offset:offset+n]]),'forward_order')
        z=model(e).float().cpu().numpy().reshape(-1);need(len(z)==n and np.isfinite(z).all(),'logits');out.append(z);offset+=n
    need(offset==len(ds),'forward_count');return np.concatenate(out)
def probabilities(z,r,raw_fn,platt):
    need(r['slope']>0 and np.isfinite([r['slope'],r['intercept']]).all(),'platt_parameters');p={'raw':raw_fn(z),'calibrated':platt(r['slope'],r['intercept'],r['metadata'],r['optimization']).predict_proba(z)}
    need(all(x.shape==z.shape and np.isfinite(x).all() and ((x>=0)&(x<=1)).all() for x in p.values()),'probability_bounds');return p
def ensemble(items):
    need(set(items)==set(GRID),'model_grid');ref=items[GRID[0]]['identity'];n=len(ref)
    need(all(x['identity']==ref and all(x[s].shape==(n,) and np.isfinite(x[s]).all() and ((x[s]>=0)&(x[s]<=1)).all() for s in SCALES) for x in items.values()),'ensemble_identity')
    return {s:np.mean(np.stack([items[k][s] for k in GRID]),axis=0,dtype=np.float64) for s in SCALES}
def measures(y,p,metric):
    m=metric(y,p);need(set(m)==set(METRICS) and all(np.isfinite(v) for v in m.values()),'metrics');return {k:float(m[k]) for k in METRICS}
def bootstrap(y,subjects,probs,metric,reps=REPS,seed=BOOTSTRAP_SEED):
    groups=defaultdict(list)
    for i,s in enumerate(subjects):groups[str(s)].append(i)
    g=[np.asarray(groups[k],dtype=np.int64) for k in sorted(groups)];need(len(g)>1 and len(np.unique(y))==2,'bootstrap_population');rng=np.random.default_rng(seed);values={s:[] for s in SCALES};attempts=0
    # Flatten variable-size clusters vectorially; repeated draws retain multiplicity.
    lengths=np.asarray([len(x) for x in g]);starts=np.r_[0,np.cumsum(lengths)[:-1]];flat=np.concatenate(g)
    while len(values['raw'])<reps and attempts<10*reps:
        attempts+=1;draw=rng.integers(0,len(g),size=len(g));sizes=lengths[draw];idx=flat[np.repeat(starts[draw]-np.r_[0,np.cumsum(sizes)[:-1]],sizes)+np.arange(sizes.sum())]
        if len(np.unique(y[idx]))<2:continue
        for s in SCALES:values[s].append([measures(y[idx],probs[s][idx],metric)[k] for k in METRICS])
    need(all(len(v)==reps for v in values.values()),'bootstrap_incomplete')
    return {'valid_replicates':reps,'attempts':attempts,'single_class_rejections':attempts-reps,'seed':seed,'ci':{s:{k:[float(a),float(b)] for k,(a,b) in zip(METRICS,np.quantile(values[s],[.025,.975],axis=0).T)} for s in SCALES}}
def summary(items,metric,reps=REPS,progress=True):
    p=ensemble(items);identity=items[GRID[0]]['identity'];y=np.array([r[2] for r in identity]);sub=np.array([r[1] for r in identity]);primary=np.array([r[3] for r in identity],dtype=bool);results={}
    for name,mask in [('primary',primary),('sensitivity',np.ones(len(y),bool))]:
        pp={s:p[s][mask] for s in SCALES};fallback={s:pp[s].copy() for s in SCALES};need(all(np.array_equal(pp[s],fallback[s]) for s in SCALES),'fallback_mismatch');m={s:measures(y[mask],pp[s],metric) for s in SCALES};runs={f'{f}:{seed}':{s:measures(y[mask],items[f,seed][s][mask],metric) for s in SCALES} for f,seed in GRID}
        variability={s:{k:{'mean':float(np.mean(v)),'sample_sd':float(np.std(v,ddof=1)),'min':float(min(v)),'max':float(max(v))} for k in METRICS for v in [[r[s][k] for r in runs.values()]]} for s in SCALES}
        results[name]={'population':{'stays':int(mask.sum()),'subjects':len(set(sub[mask])),'deaths':int(y[mask].sum())},'ehr_only':m,'fallback':{s:measures(y[mask],fallback[s],metric) for s in SCALES},'exact_fallback_probability_equality':True,'per_context':runs,'context_metric_variability':variability,'bootstrap':bootstrap(y[mask],sub[mask],pp,metric,reps=reps)}
        if progress:print('P6B5_BOOTSTRAP_COMPLETE '+name,file=sys.stderr,flush=True)
    return results,p

def synthetic(t,b,outer,s1,EHR,collate,raw_fn,platt,metric):
    import sqlite3
    from p5.hashing import seal_record
    torch.set_num_threads(1);torch.manual_seed(610)
    rows=[dict(stay_id=str(i+1),subject_id=str(i//2+10),label=i%2,primary=i!=5,hadm_id=str(i+20)) for i in range(6)]
    with tempfile.TemporaryDirectory() as td:
        path=Path(td)/'fixture.sqlite3'
        with closing(sqlite3.connect(path)) as c:
            c.execute(b.SCHEMA)
            for i,r in enumerate(rows):
                n=i+1;x=np.zeros((n,17),np.float32);m=x.copy();m[:,8]=1;x[:,8]=i+1;times=np.arange(n,dtype=np.float32);a=dict(times=times,normalized_time=times/np.float32(48),values=x,mask=m,delta=np.zeros_like(x),categories=np.zeros((n,17),np.int64));blob,h=t.pack_tensor(a,n);c.execute('INSERT INTO tensors VALUES(?,?,?,?,?,?,?,?,?)',(i,r['stay_id'],r['subject_id'],r['label'],int(r['primary']),n,n,blob,h))
            c.commit();ds=NoAPDataset(c,rows,t)
            def reject(fn):
                try:fn()
                except RuntimeError:return
                raise AssertionError('negative_fixture_accepted')
            reject(lambda:NoAPDataset(c,rows[::-1],t));c.execute("UPDATE tensors SET ehr48_sha='bad' WHERE ordinal=0");reject(lambda:NoAPDataset(c,rows,t))
        model=EHR({}).cpu().eval();contract={'fixture':True};q={'contract_sha256':canon(contract),'best_epoch':1,'epochs_completed':1};root=Path(td)/'checkpoint';root.mkdir();torch.save({'contract_sha256':q['contract_sha256'],'best_epoch':1,'state':model.state_dict()},root/'best.pt');q['best_sha256']=sha(root/'best.pt');b.write(root/'complete.json',{'status':'COMPLETE','contract':contract,**q});restored=EHR({});outer.load_best(s1,root,q,restored,contract,{})
        z=forward(restored,ds,collate);need(np.isfinite(z).all() and len(z)==6,'synthetic_forward');need(np.array_equal(z,forward(restored,ds,collate)),'synthetic_repeat')
        record=seal_record({'slope':0.6,'intercept':-1.,'metadata':{},'optimization':{}});p=probabilities(z,record,raw_fn,platt);need(np.allclose(p['calibrated'],1/(1+np.exp(-(.6*z.astype(float)-1.))),atol=1e-14,rtol=1e-14),'synthetic_platt');items={k:{'identity':ds.identity,**probabilities(z+j/10,record,raw_fn,platt)} for j,k in enumerate(GRID)};e=ensemble(items);need(np.array_equal(e['calibrated'],np.mean(np.stack([items[k]['calibrated'] for k in GRID]),axis=0)),'synthetic_ensemble');bad={**items,GRID[-1]:{**items[GRID[-1]],'identity':ds.identity[::-1]}};reject(lambda:ensemble(bad));y=np.array([r[2] for r in ds.identity]);sub=np.array([r[1] for r in ds.identity]);r=bootstrap(y,sub,e,metric,reps=19);need(r==bootstrap(y,sub,e,metric,reps=19) and r['valid_replicates']==19,'synthetic_bootstrap');payload={'raw':e['raw'],'calibrated':e['calibrated']};outer.save_private(Path(td)/'fixture.npz',payload)
    results,_=summary(items,metric,reps=19,progress=False)
    need(results['primary']['population']=={'stays':5,'subjects':3,'deaths':2} and results['sensitivity']['population']=={'stays':6,'subjects':3,'deaths':3} and all(r['ehr_only']==r['fallback'] and r['bootstrap']['valid_replicates']==19 for r in results.values()),'synthetic_population_fallback')
    return {k:True for k in ('primary_sensitivity_and_fallback','tensor_identity_and_digest','frozen_checkpoint_strict_load','frozen_forward_repeat','original_platt_application','nine_probability_ensemble','misaligned_ensemble_rejected','patient_cluster_bootstrap','private_prediction_roundtrip')}

def main():
    global STAGE
    import importlib.util
    p=argparse.ArgumentParser(allow_abbrev=False);p.add_argument('--repo',type=Path,required=True);p.add_argument('--inputs',type=Path,required=True);g=p.add_mutually_exclusive_group(required=True);g.add_argument('--self-test',action='store_true');g.add_argument('--execute-evaluation',action='store_true');p.add_argument('--verification',type=Path);p.add_argument('--authorization',type=Path);p.add_argument('--approve-local-evaluation',action='store_true');a=p.parse_args();repo=a.repo.resolve(strict=True);d=a.inputs.resolve(strict=True);sys.dont_write_bytecode=True;sys.path.insert(0,str(repo))
    def load(n,f):
        spec=importlib.util.spec_from_file_location(n,d/f);m=importlib.util.module_from_spec(spec);sys.modules[n]=m;spec.loader.exec_module(m);return m
    pins={d/k:h for k,h in PINS.items()}
    for path,h in pins.items():pin(path,h)
    b=load('_p6b5_b','TRCG_P6B4B_EHR_TENSOR_RUNNER_V1.py');pins.update({d/k:h for k,h in b.PINS.items()})
    for path,h in pins.items():pin(path,h)
    cfg=read(d/'TRCG_P6B2_GENUINE_NO_AP_PROTOCOL_PENDING_V1.json');need(not cfg['executable'] and not any(cfg['authorization'].values()),'protocol_scope');pins.update({d/k:h for k,h in cfg['evidence_sha256'].items()});ready=load('_p6b5_ready','TRCG_P6B1_READINESS_RECONCILIATION_V1.py');pins.update({d/k:h for k,h in ready.PINS.items()});prior=load('_p6b5_prior','TRCG_PHASE2_TASK1_REPLAY_PREFLIGHT_V1.py');schedule=read(d/'TRCG_P4E5_TRAINING_SCHEDULE_PENDING_V3.json');pins.update({repo/k:h for k,h in {**prior.SOURCE_PINS,**schedule['reviewed_source_hashes'],'p4/evaluation_statistics.py':'8f7192ed31a46a96c808db5c70c845de9aeaaa9189f9e5dbe4614867f4a452f3'}.items()})
    for path,h in pins.items():pin(path,h)
    t=load('_p6b5_tensor','TRCG_P4E4B2B_EHR_TENSOR_GENERATOR_V1.py');old=load('_p6b5_old','TRCG_PHASE2_TASK4_STATISTICS_CALIBRATION_V1.py');outer=load('_p6b5_outer','TRCG_P4E7B_OUTER_EVALUATION_V1.py');s1=load('_p6b5_s1','TRCG_P4E5D_STAGE1_RUNNER_V1.py');old.verify_protected(repo)
    from src.models.trcg_encoders import EHRMortality
    from p4.v2_pipeline import b1_ehr_collate
    from p5.calibration import PlattCalibrator,raw_probabilities
    from p5.hashing import verify_record_seal
    r=read(d/'task1_p6b4b_tensors_v1.json');v=read(d/'task1_p6b4b_windows_verification_v1.json');ep=read(d/'task1_p6b4a_episodes_v1.json');need(r['status']=='TENSORS_COMPLETE' and v['status']=='PASS' and len(v['checks'])==9 and all(v['checks'].values()) and r['bindings']==v['bindings'] and r['verification_sha256']==TENSOR_VERIFY and r['protocol_sha256']==v['protocol_sha256']==PROTOCOL and r['episode_result_sha256']==v['episode_result_sha256']==b.PINS['task1_p6b4a_episodes_v1.json'] and r['source_sha256']==v['source_sha256']==PINS['TRCG_P6B4B_EHR_TENSOR_RUNNER_V1.py'] and r['physical_tensor_payloads']==12120 and r['logical_model_stay_inputs']==36360 and r['manifest_seal_sha256']==ep['manifest_seal_sha256'] and r['episode_database_sha256']==ep['database_sha256'],'tensor_result_gate')
    need(r['population']=={k:cfg['population'][k] for k in ('primary','sensitivity')},'population_gate');chains=ready.chain(repo,d);need(chains==read(d/'task1_p6b1_readiness_reconciliation_v1.json')['frozen_chains'] and all(x['pass'] for x in chains),'frozen_chains');bindings=r['bindings'];need([(x['fold'],x['seed']) for x in bindings]==GRID and len(r['folds'])==3 and [x['fold'] for x in r['folds']]==[2,3,4],'grid')
    root=repo/'p4e1/generated/corrected-availability-v1';train=ready.inventory(read(d/'task1_p4e5d_stage1_pilot_f2_s42_v1.json')['runs']+read(d/'task1_p4e5d_stage1_remaining_v1.json')['runs']);tr=ready.inventory(read(d/'task1_p4e4b2b_ehr_tensors_v1.json')['runs']);cal=ready.inventory(read(d/'task1_p4e7a_calibration_v1.json')['runs']);models={}
    for x,c,approved in zip(bindings,chains,cfg['frozen_model_chains'],strict=True):
        f,s=x['fold'],x['seed'];need({k:v for k,v in x.items() if k!='effective_transform_sha256'}==approved and all(x[k+'_sha256']==c['checks'][k]['actual'] for k in ('checkpoint','preprocessor','calibrator')),'binding')
        sub=Path(f'fold{f}/seed{s}');m=root/'stage1-training-v1'/sub/'ehr';pre=root/'ehr-tensors-v1'/sub/'ehr_preprocessor.json';cp=root/'stage3-calibration-v1'/sub/'calibrators.json';q=train[f,s]['ehr'];fit=read(pre);rec=read(cp)['calibrators']['ehr'];verify_record_seal(rec,label='frozen_ehr');need(canon(t.effective(fit))==x['effective_transform_sha256']==tr[f,s]['effective_transform_sha256']==r['folds'][f-2]['effective_transform_sha256'] and fit['fit_roles']==['fit'] and fit['monitor_or_development_used'] is False and rec['metadata']['raw_checkpoint_sha256']==q['best_sha256'] and rec['calibrator_version']=='p5-positive-affine-platt-v1' and rec['method']=='positive_slope_affine_platt' and rec['optimization']['converged'],'model_contract');pins.update({m/'best.pt':x['checkpoint_sha256'],pre:x['preprocessor_sha256'],cp:x['calibrator_sha256'],m/'complete.json':sha(m/'complete.json'),pre.parent/'binding.json':sha(pre.parent/'binding.json')});models[f,s]=(m,q,fit['categorical_vocab'],rec)
    STAGE='synthetic';checks=synthetic(t,b,outer,s1,EHRMortality,b1_ehr_collate,raw_probabilities,PlattCalibrator,old.metric_values);checks['nine_frozen_chains_and_transforms']=True;old.verify_protected(repo)
    for path,h in pins.items():pin(path,h)
    verify={'artifact_type':'TRCG_P6B5_WINDOWS_VERIFICATION_V1','status':'PASS','source_sha256':sha(__file__),'protocol_sha256':PROTOCOL,'tensor_result_sha256':TENSORS,'execution_protocol_sha256':canon(lock_protocol()),'checks':checks,'no_clinical_tensor_payload_or_checkpoint_deserialization':True,'original_p5_protected_pins_verified':True,'runtime':{'python':sys.version.split()[0],'torch':torch.__version__,'numpy':np.__version__}}
    if a.self_test:need(not any((a.verification,a.authorization,a.approve_local_evaluation)),'synthetic_scope');print(json.dumps(verify,indent=2,sort_keys=True,allow_nan=False));return
    STAGE='authorization';need(a.verification and a.authorization and a.approve_local_evaluation and read(a.verification)==verify,'verification_gate');auth={'artifact_type':'TRCG_P6B5_EVALUATION_AUTHORIZATION_V1','runner_sha256':sha(__file__),'protocol_sha256':PROTOCOL,'tensor_result_sha256':TENSORS,'verification_sha256':sha(a.verification),'execution_protocol_sha256':verify['execution_protocol_sha256'],'model_inference':True,'evaluation':True,'training':False,'predictive_calibration_refit':False,'raw_event_scan':False,'paired_historical_holdout_access':False};need(read(a.authorization)==auth,'authorization_contract');pins.update({a.verification:sha(a.verification),a.authorization:sha(a.authorization)})
    STAGE='private_inputs';base=repo/cfg['output_namespace'];td=base/'tensors-v1';ed=base/'episodes-v1';dest=base/'evaluation-v1';need(not dest.exists() and dest.resolve()==dest and td.resolve()==td and ed.resolve()==ed,'destination_or_path');need(read(td/'completion.json')==r and read(ed/'completion.json')==ep,'completion_marker');pins.update({td/'completion.json':sha(td/'completion.json'),ed/'completion.json':sha(ed/'completion.json'),ed/'manifest.json':ep['manifest_file_sha256']});pin(ed/'manifest.json',ep['manifest_file_sha256']);manifest=read(ed/'manifest.json');need(manifest['seal_sha256']==r['manifest_seal_sha256'] and manifest['protocol_sha256']==PROTOCOL,'manifest_binding');rows=b.check_manifest(manifest,r['population']);need(len(rows)==4040,'population');dbs={}
    for q in r['folds']:
        f=q['fold'];db=td/f'fold{f}'/'tensors.sqlite3';need(db.resolve()==db and q['verified_payloads']==q['stays']==4040 and q['observed_cells']==1546990 and q['episode_rows']==363047,'fold_inventory');pins[db]=q['database_sha256'];pin(db,pins[db]);dbs[f]=db
    for path,h in pins.items():pin(path,h)
    # Verify all three clinical tensor inventories before first clinical model forward.
    for f,db in dbs.items():
        with closing(b.ro(db)) as c:ds=NoAPDataset(c,rows,t)
        need(ds.cells==1546990 and ds.length==363047,'tensor_totals');del ds
    print('P6B5_ALL_TENSOR_INPUTS_VERIFIED',file=sys.stderr,flush=True)
    torch.set_num_threads(8);items={};reports=[]
    STAGE='frozen_inference';dest.mkdir(exist_ok=False);b.write(dest/'evaluation.started.json',{'runner_sha256':sha(__file__),'authorization_sha256':sha(a.authorization),'tensor_result_sha256':TENSORS,'execution_protocol_sha256':verify['execution_protocol_sha256']})
    for f,db in dbs.items():
        pin(db,pins[db])
        with closing(b.ro(db)) as c:ds=NoAPDataset(c,rows,t)
        for s in (42,43,44):
            STAGE=f'fold{f}_seed{s}';m,q,vocab,rec=models[f,s];model=EHRMortality(vocab).cpu();outer.load_best(s1,m,q,model,{'stage':'ehr','fold':f,'seed':s,'scientific_schedule_sha256':PINS['TRCG_P4E5_TRAINING_SCHEDULE_PENDING_V3.json'],'roles':['fit','monitor']},pins);start=time.perf_counter();z=forward(model,ds,b1_ehr_collate);elapsed=time.perf_counter()-start;pr=probabilities(z,rec,raw_probabilities,PlattCalibrator);items[f,s]={'identity':ds.identity,**pr};reports.append({'fold':f,'seed':s,'stays':len(ds),'checkpoint_sha256':q['best_sha256'],'parameter_count':sum(p.numel() for p in model.parameters()),'cpu_forward_seconds_including_collation':elapsed});del model;print(f'P6B5_CONTEXT_COMPLETE fold={f} seed={s}',file=sys.stderr,flush=True)
        del ds
    STAGE='statistics';results,p=summary(items,old.metric_values);need(all(results[k]['population']=={j:r['population'][k][j] for j in ('stays','subjects','deaths')} for k in results),'final_population');identity=items[GRID[0]]['identity'];payload={'stay_id':np.asarray([r[0] for r in identity]),'subject_id':np.asarray([r[1] for r in identity]),'label':np.asarray([r[2] for r in identity],np.int64),'primary_member':np.asarray([r[3] for r in identity],bool),**{f'{scale}__ehr':p[scale] for scale in SCALES},**{f'{scale}__fallback':p[scale].copy() for scale in SCALES},**{f'{scale}__f{f}_s{s}':items[f,s][scale] for f,s in GRID for scale in SCALES}}
    ph=outer.save_private(dest/'predictions.npz',payload)
    for path,h in pins.items():pin(path,h)
    need(ready.chain(repo,d)==chains,'final_frozen_chain');old.verify_protected(repo)
    result={'artifact_type':'TRCG_P6B5_FROZEN_NO_AP_EVALUATION_V1','status':'EVALUATION_COMPLETE','source_sha256':sha(__file__),'protocol_sha256':PROTOCOL,'execution_protocol':lock_protocol(),'execution_protocol_sha256':verify['execution_protocol_sha256'],'tensor_result_sha256':TENSORS,'verification_sha256':sha(a.verification),'authorization_sha256':sha(a.authorization),'manifest_seal_sha256':r['manifest_seal_sha256'],'private_prediction_sha256':ph,'completed_contexts':9,'logical_model_stay_evaluations':sum(q['stays'] for q in reports),'runs':reports,'results':results,'aggregate_only':True,'original_p5_protected_pins_verified':True,'no_training_calibration_refit_raw_scan_or_paired_historical_holdout_episode_reads':True,'exact_fallback_ehr_probability_equality':True,'classification':'retrospective historical benchmark test, no recorded eligible AP, frozen nine-model ensemble; not external validation','runtime':{**verify['runtime'],'cpu_threads':torch.get_num_threads()}}
    b.write(dest/'evaluation.complete.json',result);print(json.dumps(result,indent=2,sort_keys=True,allow_nan=False))

if __name__=='__main__':
    try:main()
    except Exception as e:
        msg=str(e);safe=type(e) is RuntimeError and len(msg)<100 and all(c.isalnum() or c in '_.:-' for c in msg)
        print(json.dumps({'status':'STOPPED','stage':STAGE,'exception':type(e).__name__,'gate':msg if safe else None,'frames':[{'file':Path(f.filename).name,'line':f.lineno,'function':f.name} for f in traceback.extract_tb(e.__traceback__)][-8:]}),file=sys.stderr,flush=True);sys.exit(1)
