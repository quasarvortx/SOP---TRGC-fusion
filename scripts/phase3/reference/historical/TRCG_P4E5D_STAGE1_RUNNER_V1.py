#!/usr/bin/env python3
"""Stage 1 corrected EHR and alignment runner. Scientific schedule V3 approved.
Default synthetic verification only; clinical execution requires a separate
hash-bound technical authorization AND explicit execution flag. No calibration,
outer evaluation, historical holdout access, raw EHR scans or CXR retraining.
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, math, os, platform, sys, tempfile, traceback, time
from contextlib import closing, contextmanager
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

SCHEDULE='95be5423dc63e2472ae3fe36c3c2795574688844dad230a4628428ecda70f9be'
PREFLIGHT='ae5dbaa115efc108f6d37bfcafeebf96528ae0517aede61856a28eb5ff442bbb'
INTEGRATION='6ef40507ed0e295231abe5c96fa065922e8f4e13f253e75841f83435abdd1622'
CORE='307df0ae3d0c006f0310fe9eed6c3d909d8bec7c2691deaaf207e33458f8bcd0'
SAFE='9cfa039bb49049a93f30fee13a5fee51ed6b1c710198222379e28723c0345d8e'
TENSOR_SOURCE='b3de1d9a847b7120834bbef03b127710c2fd7df86f032651f625c472a1ff62bb'
TENSOR='2a369f5a8899fd05fc2a488a00c41bcec69a629082afa89f81d69c4bb609f8ff'
CONTEXT='b7c2c9e437079b64e82cc9b7b54c72c619e0470a517603ff88e94ec8cbc5dc2f'
REPLAY='92bd325e19218fb394099ba240bcaf7cf1e7d3d17252b8f72bdd2ae68c3f3c1a'
STAT='9d8e7d86620ca982e91662a9929e045e38fd9b121198223dc0e9156bf38fee5f'
PRIOR='1baadf838e58fe9a5ac586c384b11a94486f748240397f7641b6e715729e5c54'
GRID={(f,s) for f in (2,3,4) for s in (42,43,44)}
STAGE='setup'


def need(ok,tag):
    if not ok: raise ValueError(tag)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''): h.update(b)
    return h.hexdigest()
def pin(p,h):
    p=Path(p);need(p.is_file() and not p.is_symlink() and sha(p)==h,'file_pin')
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def canonical(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def load(name,p):
    spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
def state_cpu(m):return {k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
def same_state(a,b):return set(a)==set(b) and all(torch.equal(a[k],b[k]) for k in a)
def finite_state(a):return all(isinstance(v,torch.Tensor) and torch.isfinite(v).all().item() for v in a.values())
def same_tree(a,b):
    if type(a) is not type(b):return False
    if isinstance(a,torch.Tensor):return torch.equal(a,b)
    if isinstance(a,np.ndarray):return np.array_equal(a,b)
    if isinstance(a,dict):return set(a)==set(b) and all(same_tree(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return len(a)==len(b) and all(same_tree(x,y) for x,y in zip(a,b))
    return a==b
def json_write(p,x):
    p=Path(p);tmp=p.with_name(p.name+'.partial');need(not p.exists() and not tmp.exists(),'output_exists')
    with tmp.open('x',encoding='utf-8') as f:json.dump(x,f,sort_keys=True,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
    os.rename(tmp,p)
def ensure_dir(p):
    p=Path(p);need(p.resolve()==p.absolute(),'directory_escape');p.mkdir(parents=True,exist_ok=True);need(p.is_dir() and not p.is_symlink() and p.resolve()==p.absolute(),'directory_escape');return p

@contextmanager
def writer_lock(root):
    """OS-held advisory lock; process termination releases lock automatically."""
    p=Path(root)/'writer.lock';need(not p.is_symlink(),'lock_symlink')
    with p.open('a+b') as f:
        if f.tell()==0:f.write(b'0');f.flush()
        f.seek(0)
        if os.name=='nt':
            import msvcrt
            msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:yield
        finally:
            f.seek(0)
            if os.name=='nt':msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
            else:fcntl.flock(f.fileno(),fcntl.LOCK_UN)

def environment(device):
    return {'python':platform.python_version(),'torch':str(torch.__version__),'numpy':np.__version__,'device':str(device),'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(device) if device.type=='cuda' else None,'cudnn':torch.backends.cudnn.version(),'torch_threads':torch.get_num_threads(),'cublas_workspace_config':os.getenv('CUBLAS_WORKSPACE_CONFIG')}

def committed(root,contract):
    p=root/'CURRENT.json'
    if not p.exists():return None
    need(not p.is_symlink(),'pointer_symlink')
    r=read(p);need(r['contract']==canonical(contract) and type(r['epoch']) is int and r['epoch']>=1 and r['file']==f"epoch-{r['epoch']:04d}.pt",'journal_contract');pin(root/r['file'],r['sha256']);return r

def check_orphans(root,contract):
    """Never silently delete an uncommitted snapshot or partial file."""
    r=committed(root,contract);n=0 if r is None else r['epoch']
    need(not list(root.glob('*.partial')),'uncommitted_partial_requires_review')
    for p in root.glob('epoch-*.pt'):
        need(not p.is_symlink() and p.name==f'epoch-{int(p.stem.split("-")[1]):04d}.pt' and int(p.stem.split('-')[1])<=n,'uncommitted_epoch_requires_review')
    return r

def prune_committed(root,contract):
    r=committed(root,contract);need(r is not None,'no_commit')
    # The new committed snapshot contains current and best states plus all history.
    # Old snapshots are no longer needed; retain current and final best only.
    for p in root.glob('epoch-*.pt'):
        if p.name!=r['file']:
            need(not p.is_symlink() and int(p.stem.split('-')[1])<r['epoch'],'prune_uncommitted');p.unlink()

def journal_start(j,root,contract,model,opt,scaler):
    r=check_orphans(root,contract)
    if r is None:
        need(not (root/'best.pt').exists(),'best_without_journal');return [],None,0
    s=j.restore_snapshot(root,contract,model,opt,scaler);h=s['history'];b=s['best'];need(all(x['epoch']==i for i,x in enumerate(h,1)) and h[-1]['best_epoch']==b['epoch'] and finite_state(b['state']),'resume_history')
    prune_committed(root,contract);return h,b,len(h)-b['epoch']

def journal_epoch(j,root,contract,epoch,model,opt,scaler,best,history):
    need(finite_state(model.state_dict()) and finite_state(best['state']),'nonfinite_state');canonical(history)
    j.write_snapshot(root,contract,epoch,model,opt,scaler,best,history);prune_committed(root,contract)

def finished(root,contract,model):
    p=root/'complete.json'
    if not p.exists():return None
    need(not p.is_symlink() and not list(root.glob('*.partial')),'completion_partial');r=read(p)
    need(r['contract']==contract and r['contract_sha256']==canonical(contract) and 1<=r['best_epoch']<=r['epochs_completed']<=contract['recipe']['epoch_limit'] and r['status']=='COMPLETE','completed_contract')
    pin(root/'best.pt',r['best_sha256']);cur=committed(root,contract);need(cur is not None and cur['epoch']==r['epochs_completed'] and cur['sha256']==r['final_snapshot_sha256'],'completed_snapshot')
    payload=torch.load(root/'best.pt',map_location='cpu',weights_only=True);need(payload['contract_sha256']==r['contract_sha256'] and payload['best_epoch']==r['best_epoch'] and finite_state(payload['state']),'best_payload')
    # Completion is accepted only if the committed epoch agrees with the final best.
    # Trusted local snapshot; its hash and contract have just been checked.
    snap=torch.load(root/cur['file'],map_location='cpu',weights_only=False)
    need(snap['contract']==contract and snap['epoch']==r['epochs_completed'] and len(snap['history'])==snap['epoch'] and canonical(snap['history'])==r['history_sha256'] and snap['best']['epoch']==r['best_epoch'] and same_state(snap['best']['state'],payload['state']),'completed_journal_binding')
    need(snap['epoch']==contract['recipe']['epoch_limit'] or snap['epoch']-snap['best']['epoch']>=contract['recipe']['patience'],'premature_completion')
    model.load_state_dict(payload['state'],strict=True);model.requires_grad_(False).eval();return r

def finalize(root,contract,model,best,history):
    need(best is not None and len(history)>0,'no_best');cur=committed(root,contract);need(cur is not None and cur['epoch']==len(history),'final_snapshot')
    payload={'contract_sha256':canonical(contract),'best_epoch':best['epoch'],'state':best['state']};p=root/'best.pt'
    if p.exists():
        need(not p.is_symlink(),'best_symlink');old=torch.load(p,map_location='cpu',weights_only=True);need(old['contract_sha256']==payload['contract_sha256'] and old['best_epoch']==payload['best_epoch'] and same_state(old['state'],payload['state']),'orphan_best_mismatch')
    else:
        tmp=root/'best.pt.partial';need(not tmp.exists(),'partial_best')
        with tmp.open('xb') as f:torch.save(payload,f);f.flush();os.fsync(f.fileno())
        os.rename(tmp,p)
    r={'status':'COMPLETE','contract':contract,'contract_sha256':canonical(contract),'best_epoch':best['epoch'],'epochs_completed':len(history),'best_sha256':sha(p),'final_snapshot_sha256':cur['sha256'],'history_sha256':canonical(history)}
    json_write(root/'complete.json',r);model.load_state_dict(best['state']);model.requires_grad_(False).eval();return r


def train_ehr(api,core,j,fit,monitor,vocab,device,seed,recipe,root,contract,interrupt_after=None):
    core.check_roles(fit,monitor);need(contract['recipe']==recipe,'recipe_contract')
    model=api.construct_seeded_model(seed=seed,device=device,factory=lambda:api.EHRMortality(vocab)).to(device)
    existing=finished(root,contract,model)
    if existing is not None:return model,existing
    api.configure_reproducibility(seed,device=device)
    sampler=api.EpochRandomSampler(fit,seed=seed)
    fl=DataLoader(fit,batch_size=recipe['batch_size'],sampler=sampler,collate_fn=api.b1_ehr_collate,num_workers=0,pin_memory=device.type=='cuda')
    ml=DataLoader(monitor,batch_size=recipe['batch_size'],shuffle=False,collate_fn=api.b1_ehr_collate,num_workers=0,pin_memory=device.type=='cuda')
    opt=torch.optim.AdamW(model.parameters(),lr=recipe['learning_rate'],weight_decay=recipe['weight_decay'])
    scaler=torch.amp.GradScaler('cuda',enabled=True) if device.type=='cuda' and recipe['amp_on_cuda'] else None
    weight=torch.tensor(api.positive_weight(fit.labels),device=device,dtype=torch.float32)
    def forward(batch):return model({k:v.to(device,non_blocking=device.type=='cuda') for k,v in batch[0].items()})
    history,best,bad=journal_start(j,root,contract,model,opt,scaler)
    for epoch in range(len(history)+1,recipe['epoch_limit']+1):
        if bad>=recipe['patience']:break
        sampler.set_epoch(epoch)
        loss=api.accumulated_binary_epoch(model,fl,opt,device=device,pos_weight=weight,accumulation_steps=recipe['accumulation_steps'],forward=forward,scaler=scaler,freeze_batchnorm=False)
        metrics={k:float(v) for k,v in api.evaluate_binary(model,ml,device=device,pos_weight=weight,forward=forward).items()}
        better=best is None or metrics['auprc']>best['ap']+1e-6 or (abs(metrics['auprc']-best['ap'])<=1e-6 and metrics['auroc']>best['auc']+1e-6)
        if better:best={'epoch':epoch,'ap':metrics['auprc'],'auc':metrics['auroc'],'state':state_cpu(model)};bad=0
        else:bad+=1
        history.append({'epoch':epoch,'train_loss':float(loss),'monitor':metrics,'best_epoch':best['epoch'],'bad_epochs':bad})
        journal_epoch(j,root,contract,epoch,model,opt,scaler,best,history)
        print(f'EHR_EPOCH {epoch} best={best["epoch"]}',file=sys.stderr,flush=True)
        if interrupt_after==epoch:return None,None
    return model,finalize(root,contract,model,best,history)


def train_alignment(api,core,j,fit,monitor,device,seed,recipe,root,contract,interrupt_after=None):
    need(not set(fit['subject_id'])&set(monitor['subject_id']) and contract['recipe']==recipe,'alignment_scope')
    api.configure_reproducibility(seed,device=device)
    e,c=core.valid_alignment_pairs(fit,torch.device('cpu'));me,mc=core.valid_alignment_pairs(monitor,device)
    effective,drop=api.alignment_batch_plan(valid_anchor_count=len(e),requested_batch_size=recipe['requested_batch_size'])
    ds=TensorDataset(e,c);sampler=api.EpochRandomSampler(ds,seed=seed);loader=DataLoader(ds,batch_size=effective,sampler=sampler,drop_last=drop,num_workers=0)
    model=api.AlignmentProjectors().to(device);existing=finished(root,contract,model)
    if existing is not None:return model,existing
    opt=torch.optim.AdamW(model.parameters(),lr=recipe['learning_rate'],weight_decay=recipe['weight_decay'])
    history,best,bad=journal_start(j,root,contract,model,opt,None)
    for epoch in range(len(history)+1,recipe['epoch_limit']+1):
        if bad>=recipe['patience']:break
        sampler.set_epoch(epoch);model.train();losses=[]
        for a,b in loader:
            opt.zero_grad(set_to_none=True);loss=api._alignment_loss(model,a.to(device),b.to(device));need(torch.isfinite(loss).item() and loss.item()>=0,'alignment_loss');loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step();losses.append(float(loss.detach().cpu()))
        need(bool(losses),'alignment_empty_epoch');model.eval()
        with torch.inference_mode():ml=float(api._alignment_loss(model,me,mc).cpu())
        need(math.isfinite(ml) and ml>=0,'alignment_monitor_loss')
        if best is None or ml<best['loss']-1e-6:best={'epoch':epoch,'loss':ml,'state':state_cpu(model)};bad=0
        else:bad+=1
        history.append({'epoch':epoch,'train_loss':float(np.mean(losses)),'monitor_loss':ml,'best_epoch':best['epoch'],'bad_epochs':bad})
        journal_epoch(j,root,contract,epoch,model,opt,None,best,history)
        print(f'ALIGNMENT_EPOCH {epoch} best={best["epoch"]}',file=sys.stderr,flush=True)
        if interrupt_after==epoch:return None,None
    return model,finalize(root,contract,model,best,history)


def synthetic_test(api,core,j,g,device):
    import sqlite3
    torch.set_num_threads(1);rng=np.random.default_rng(442)
    def event(i,n):
        t=np.arange(1,n+1,dtype=np.float32);x=np.zeros((n,17),np.float32);m=x.copy();x[:,8]=i+np.arange(n);m[:,8]=1
        return dict(times=t,normalized_time=t/np.float32(48),values=x,mask=m,delta=np.zeros_like(x),categories=np.zeros((n,17),np.int64))
    ids={k:[] for k in ('fit','monitor')};visual={k:{} for k in ids}
    with closing(sqlite3.connect(':memory:')) as c:
        c.execute(core.SCHEMA)
        for i,role in enumerate(['fit']*6+['monitor']*4):
            sid=f's{i}';sub=f'p{i}';y=i%2;valid=int(i not in (0,6));fb,fh=g.pack_tensor(event(i,2),2);ab,ah=g.pack_tensor(event(i,1),1) if valid else (None,None)
            c.execute('INSERT INTO tensors VALUES(?,?,?,?,?,?,?,?,?,?,?,?)',(i,sid,sub,role,y,'432000000001','10000000',valid,fb,fh,ab,ah));ids[role].append((sid,sub,y));visual[role][sid]=(rng.normal(size=512).astype(np.float32),.5)
        fit=core.CorrectedRoleDataset(c,'fit',ids['fit'],g.unpack_tensor);mon=core.CorrectedRoleDataset(c,'monitor',ids['monitor'],g.unpack_tensor)
    er={'epoch_limit':2,'patience':2,'batch_size':2,'accumulation_steps':2,'learning_rate':.0003,'weight_decay':.0001,'amp_on_cuda':True};ar={'epoch_limit':2,'patience':2,'requested_batch_size':2,'learning_rate':.001,'weight_decay':.0001}
    with tempfile.TemporaryDirectory(prefix='p4e5d-synthetic-') as d:
        base=Path(d).resolve();roots=[ensure_dir(base/n) for n in ('ehr_full','ehr_resume','align_full','align_resume')]
        ce={'synthetic':True,'stage':'ehr','seed':42,'recipe':er};ca={'synthetic':True,'stage':'alignment','seed':42,'recipe':ar}
        e1,r1=train_ehr(api,core,j,fit,mon,{},device,42,er,roots[0],ce)
        need(train_ehr(api,core,j,fit,mon,{},device,42,er,roots[1],ce,interrupt_after=1)==(None,None),'ehr_interrupt')
        e2,r2=train_ehr(api,core,j,fit,mon,{},device,42,er,roots[1],ce)
        need(same_state(e1.state_dict(),e2.state_dict()) and r1['history_sha256']==r2['history_sha256'] and r1['best_epoch']==r2['best_epoch'],'ehr_resume_parity')
        def check_resume_journals(a,b,contract):
            x=committed(a,contract);y=committed(b,contract)
            sx=torch.load(a/x['file'],map_location='cpu',weights_only=False);sy=torch.load(b/y['file'],map_location='cpu',weights_only=False)
            need(all(same_tree(sx[k],sy[k]) for k in ('model','optimizer','scaler','best','history','rng')),'resume_optimizer_scaler_rng_parity')
        check_resume_journals(roots[0],roots[1],ce)
        for root,contract in zip(roots[:2],[ce,ce]):need(len(list(root.glob('epoch-*.pt')))==1 and committed(root,contract)['epoch']==2,'journal_prune')
        # Test completion reload rather than training again.
        _,rr=train_ehr(api,core,j,fit,mon,{},device,42,er,roots[1],ce);need(rr==r2,'ehr_complete_reload')
        fr=core.representations(api,e2,fit,visual['fit'],device);mr=core.representations(api,e2,mon,visual['monitor'],device)
        need(not fr['ehr_at_cxr'][0].any() and not mr['ehr_at_cxr'][0].any() and int(fr['anchor_valid'].sum())==5 and int(mr['anchor_valid'].sum())==3,'invalid_anchor')
        a1,s1=train_alignment(api,core,j,fr,mr,device,42,ar,roots[2],ca)
        need(train_alignment(api,core,j,fr,mr,device,42,ar,roots[3],ca,interrupt_after=1)==(None,None),'alignment_interrupt')
        a2,s2=train_alignment(api,core,j,fr,mr,device,42,ar,roots[3],ca)
        need(same_state(a1.state_dict(),a2.state_dict()) and s1['history_sha256']==s2['history_sha256'] and s1['best_epoch']==s2['best_epoch'],'alignment_resume_parity')
        check_resume_journals(roots[2],roots[3],ca)
        # Check corruption of completed best and orphan rejection on a separate fixture.
        p=roots[3]/'best.pt';p.write_bytes(p.read_bytes()+b'corrupt')
        j.reject(lambda:train_alignment(api,core,j,fr,mr,device,42,ar,roots[3],ca))
        orphan=ensure_dir(base/'orphan');(orphan/'epoch-0001.pt.partial').write_bytes(b'partial');j.reject(lambda:check_orphans(orphan,ca))
    print('P4E5D_SYNTHETIC_REAL_LOOP_RESUME: PASS',file=sys.stderr,flush=True)
    return {'ehr_resume_exact':True,'alignment_resume_exact':True,'completed_reload':True,'corruption_rejected':True,'orphan_rejected':True,'invalid_anchor_verified':True,'journal_pruning_verified':True,'optimizer_scaler_rng_resume_exact':True}


def import_api():
    from p4.v2_pipeline import construct_seeded_model,configure_reproducibility,positive_weight,accumulated_binary_epoch,evaluate_binary,b1_ehr_collate,_ehr_observation_quality
    from p3.clean_pipeline import AlignmentProjectors,_alignment_loss,alignment_batch_plan
    from p3.datasets import EpochRandomSampler
    from src.models.trcg_encoders import EHRMortality
    return SimpleNamespace(**locals())


def verified_inputs(a):
    import zipfile
    repo=Path(a.repo).resolve(strict=True);sys.path.insert(0,str(repo));sys.dont_write_bytecode=True;os.chdir(repo)
    pins={Path(a.schedule):SCHEDULE,Path(a.integration_result):PREFLIGHT,Path(a.integration_source):INTEGRATION,Path(a.core_source):CORE,Path(a.tensor_source):TENSOR_SOURCE,Path(a.task4_source):STAT,Path(a.replay_preflight_source):PRIOR,repo/'src/models/trcg_fusion.py':SAFE}
    for f,h in pins.items():pin(f,h)
    schedule=read(a.schedule);need(schedule['status']=='PENDING' and schedule['executable'] is False and not any(schedule['authorization'].values()),'scientific_schedule_not_technical_authorization')
    p=read(a.integration_result);need(p['status']=='PASS' and p['source_sha256']==INTEGRATION and p['pending_schedule_sha256']==schedule['stage1_integration_draft']['bound_schedule_v2_sha256'] and p['safe_base_source_sha256']==SAFE and p['logical_fit_monitor_stays']==28275 and p['logical_fit_monitor_tensor_views']==56139 and p['original_p5_protected_pins_verified'] and p['historical_holdout_episodes_not_read'],'preflight_contract')
    need(len(p['runs'])==9 and {(x['fold'],x['seed']) for x in p['runs']}==GRID,'preflight_grid')
    prior=load('_p4e5d_prior',a.replay_preflight_source);core=load('_p4e5d_core',a.core_source);g=load('_p4e5d_tensor',a.tensor_source);old=load('_p4e5d_stats',a.task4_source);j=load('_p4e5d_journal',a.integration_source)
    for k,h in {**prior.SOURCE_PINS,**schedule['reviewed_source_hashes'],**core.EXTRA_PINS}.items():pins[repo/k]=h
    pins[Path(a.source_export)]=schedule['evidence_sha256']['TRCG_P4E5_TRAINING_SOURCE_REVIEW.zip'];pin(a.source_export,pins[Path(a.source_export)])
    with zipfile.ZipFile(a.source_export) as z:
        raw=z.read('readiness_aggregate.json');need(hashlib.sha256(raw).hexdigest()==schedule['readiness_aggregate_sha256'],'readiness_pin');r=json.loads(raw)
        need(r['status']=='PASS' and r['training_authorized'] is False and set(z.namelist())==set(r['source_hashes'])|{'readiness_aggregate.json'} and len(z.namelist())==13,'source_archive_inventory')
        for rel,h in r['source_hashes'].items():need(hashlib.sha256(z.read(rel)).hexdigest()==h and pins[repo/rel]==h,'archive_pin')
    for f,h in pins.items():pin(f,h)
    old.verify_protected(repo)
    return repo,pins,schedule,p,core,g,old,j,import_api()


def authorize(a,device):
    """Separate technical authorization must be supplied explicitly. This script
    does not manufacture it, and the pending V3 file never serves as authority."""
    need(a.approve_local_stage1_training and a.authorization and a.verification_result,'execution_gate')
    auth=read(a.authorization);v=read(a.verification_result)
    expected={'artifact_type':'TRCG_P4E5D_STAGE1_TECHNICAL_AUTHORIZATION_V1','scope':'fit_monitor_ehr_alignment_only','scientific_schedule_sha256':SCHEDULE,'integration_preflight_sha256':PREFLIGHT,'runner_sha256':sha(__file__),'windows_verification_sha256':sha(a.verification_result),'training':True,'frozen_cxr_reuse':True,'calibration':False,'outer_evaluation':False,'historical_holdout_access':False,'fusion_training':False,'raw_scan':False}
    need(set(auth)==set(expected)|{'authorized_contexts'} and all(auth[k]==val for k,val in expected.items()),'authorization_contract')
    contexts=auth['authorized_contexts'];need(isinstance(contexts,list) and len(contexts)>0 and all(isinstance(x,list) and len(x)==2 and all(type(y) is int for y in x) for x in contexts),'authorized_contexts')
    keys={tuple(x) for x in contexts};need(keys<=GRID and len(keys)==len(contexts),'authorized_grid')
    if a.fold is not None or a.seed is not None:
        need((a.fold,a.seed) in keys,'unauthorized_context');keys={(a.fold,a.seed)}
    need(v['status']=='PASS' and v['artifact_type']=='TRCG_P4E5D_STAGE1_WINDOWS_VERIFICATION_V1' and v['source_sha256']==sha(__file__) and v['schedule_sha256']==SCHEDULE and v['integration_preflight_sha256']==PREFLIGHT and v['no_clinical_data_or_training'] and all(v['checks'].values()) and set(v['checks'])=={'ehr_resume_exact','alignment_resume_exact','completed_reload','corruption_rejected','orphan_rejected','invalid_anchor_verified','journal_pruning_verified','optimizer_scaler_rng_resume_exact'},'verification_contract')
    now=environment(device);need(all(v['environment'][k]==now[k] for k in ('python','torch','numpy','device','cuda','gpu','cudnn','cublas_workspace_config')),'verification_environment')
    return keys,sha(a.authorization)


def clinical_stage1(a,repo,pins,schedule,preflight,core,g,old,j,api,device,keys,auth_sha):
    global STAGE
    import pandas as pd
    from p5.production_runtime import build_authorized_runtime,require_context
    from p5.production_execution import _compat_context,_verify_upstream_wrapper,_completion_contract
    from p5.production_artifacts import verify_stage_completion
    from p4.v2_artifacts import stage_paths
    from p4.v2_protocol import canonical_hash
    for p,h in ((a.tensor_result,TENSOR),(a.context_result,CONTEXT),(a.replay_result,REPLAY),(a.authorization,auth_sha),(a.verification_result,read(a.authorization)['windows_verification_sha256'])):
        pins[Path(p)]=h;pin(p,h)
    old.verify_protected(repo);manifest,ledger,ledger_sha,pf,sealed=old.official_preflight(repo,repo/'p1r/artifacts')
    t=read(a.tensor_result);c=read(a.context_result);r=read(a.replay_result)
    need(t['status']=='TENSORS_COMPLETE' and c['status']==r['status']=='PASS' and r['controls_pass'] and r['control_joint_exact_rows']==81 and r['outer_joint_exact_rows']==8832,'upstream_gate')
    tm={(x['fold'],x['seed']):x for x in t['runs']};cm={(x['fold'],x['seed']):x for x in c['runs']};rm={(x['fold'],x['seed']):x for x in r['runs']};pm={(x['fold'],x['seed']):x for x in preflight['runs']};need(set(tm)==set(cm)==set(rm)==set(pm)==GRID,'run_grid')
    source=pd.read_csv(pf.source_manifest_path,dtype={'stay_id':str,'subject_id':str});source=source.loc[source.split.eq('train')].reset_index(drop=True);need(len(source)==4908 and source.stay_id.is_unique and source.subject_id.nunique()==4406 and int(source.label.sum())==736,'population')
    root=repo/'p4e1/generated/corrected-availability-v1/ehr-tensors-v1';need(root.resolve()==root and not root.is_symlink() and read(root/'completion.json')==t,'tensor_root_binding');pins[root/'completion.json']=sha(root/'completion.json')
    outroot=repo/'p4e1/generated/corrected-availability-v1/stage1-training-v1';ensure_dir(outroot)
    import shutil
    need(shutil.disk_usage(outroot).free>=4*(1<<30),'insufficient_private_disk')
    runs=[];contexts=[]
    with writer_lock(outroot):
        for f,s in sorted(keys):
            STAGE=f'fit_monitor_f{f}_s{s}';tr,cr,rr=tm[f,s],cm[f,s],rm[f,s];db=root/f'fold{f}'/'tensors.sqlite3';pins[db]=tr['fold_tensor_database_sha256'];pin(db,pins[db]);need(not any(Path(str(db)+x).exists() for x in ('-wal','-shm','-journal')),'sqlite_sidecar')
            runroot=root/f'fold{f}'/f'seed{s}';pre=runroot/'ehr_preprocessor.json';pins[pre]=tr['preprocessor_file_sha256'];pin(pre,pins[pre]);need(read(runroot/'binding.json')==tr,'seed_binding');pins[runroot/'binding.json']=sha(runroot/'binding.json');vocab=read(pre)['categorical_vocab'];need(isinstance(vocab,dict),'vocab_contract')
            rt=build_authorized_runtime(manifest,ledger,ledger_sha,preflight=pf,outer_fold=f,seed=s);ctx=require_context(rt);compat=_compat_context(ctx);pins[ctx.role_manifest_path]=tr['original_role_manifest_sha256'];pin(ctx.role_manifest_path,pins[ctx.role_manifest_path]);need(ctx.split_fingerprint==tr['original_split_fingerprint'],'original_split')
            frame=pd.read_csv(ctx.role_manifest_path,dtype={'stay_id':str,'subject_id':str});need(all(np.array_equal(frame[k].astype(str),source[k].astype(str)) for k in ('stay_id','subject_id','label','cxr_path')) and frame.groupby('subject_id').role.nunique().max()==1,'original_order_and_patient_isolation');need(canonical_hash(frame[['stay_id','subject_id','label','role','cxr_path']].astype(str).to_dict('records'))==tr['ordered_role_identity_sha256'],'ordered_role_binding')
            _verify_upstream_wrapper(rt,ctx,compat,'cxr_encoder');cp=stage_paths(compat,'cxr_encoder');need(cr['cxr_checkpoint_sha256']==rr['cxr_checkpoint_sha256'],'replay_checkpoint_binding')
            for path,h in ((cp.best,cr['cxr_checkpoint_sha256']),(cp.complete,cr['cxr_checkpoint_completion_sha256']),(cp.root/'p5.complete.json',cr['cxr_checkpoint_wrapper_sha256'])):pins[path]=h;pin(path,h)
            roles={};datasets={};visuals={}
            with closing(g.open_db(db)) as conn:
                need(conn.execute('PRAGMA integrity_check').fetchone()==('ok',),'sqlite_integrity')
                for role in ('fit','monitor'):
                    fr=frame.loc[frame.role.eq(role)];ids=[(str(x.stay_id),str(x.subject_id),int(x.label)) for x in fr.itertuples(index=False)];ds=core.CorrectedRoleDataset(conn,role,ids,g.unpack_tensor);datasets[role]=ds;expected=tr['roles'][role];valid=sum(x[-1] is not None for x in ds.rows);need(len(ds)==expected['stays'] and len(ds.subjects)==expected['subjects'] and int(ds.labels.sum())==expected['deaths'] and len(ds)-valid==expected['invalid_anchors'],'corrected_role_count')
                    q=cr['roles'][role];replay=rr['roles'][role];need(q['explicit_p4_checkpoint_binding'] and replay['joint_exact_rows']==3 and replay['reference_representation_sha256']==q['cxr_representation_sha256'],'cxr_fit_monitor_provenance')
                    path=rt.run_root/'representations'/f'{role}.npz';marker=path.with_suffix('.complete.json');pins[path]=q['cxr_representation_sha256'];pins[marker]=q['cxr_completion_sha256'];pin(path,pins[path]);pin(marker,pins[marker]);verify_stage_completion(marker,payload_paths={'cache':path},expected_contract=_completion_contract(rt,ctx,stage='representations',role=role))
                    with np.load(path,allow_pickle=False) as z:visual=cxr_fields(j,z,ids)
                    need(set(visual)=={x[0] for x in ds.rows},'visual_dataset_identity');need(len(api.b1_ehr_collate([ds[0],ds[-1]])[1])==2,'original_collate');visuals[role]=visual
                    roles[role]={'stays':len(ds),'subjects':len(ds.subjects),'deaths':int(ds.labels.sum()),'valid_anchors':valid,'verified_tensor_views':len(ds)+valid,'cxr_rows_verified':len(visual)}
                core.check_roles(datasets['fit'],datasets['monitor'])
            binding={'fold':f,'seed':s,'roles':roles,'corrected_split_fingerprint':tr['corrected_split_fingerprint'],'preprocessor_file_sha256':tr['preprocessor_file_sha256'],'cxr_checkpoint_sha256':cr['cxr_checkpoint_sha256']};need(binding==pm[f,s],'integration_result_binding')
            # Authenticate inputs immediately before using them. Only fit and monitor were loaded.
            for path,h in pins.items():pin(path,h)
            old.verify_protected(repo)
            contract={'scientific_schedule_sha256':SCHEDULE,'integration_preflight_sha256':PREFLIGHT,'runner_sha256':sha(__file__),'fold':f,'seed':s,'binding':binding,'tensor_database_sha256':tr['fold_tensor_database_sha256'],'fit_monitor_cxr_sha256':{k:cr['roles'][k]['cxr_representation_sha256'] for k in ('fit','monitor')},'environment':environment(device),'roles':['fit','monitor'],'original_protocol_sha256':schedule['parent_approved_file_sha256']}
            # Authorization scope controls execution; it is not part of the model identity,
            # allowing a separately authorized later invocation to resume the same contract.
            dest=ensure_dir(outroot/f'fold{f}'/f'seed{s}');er=schedule['original_recipes_scalar_subset']['ehr_encoder'];ar=schedule['original_recipes_scalar_subset']['temporal_alignment']
            STAGE=f'ehr_f{f}_s{s}';print(f'P4E5D_START fold={f} seed={s} stage=ehr',file=sys.stderr,flush=True)
            ehr,em=train_ehr(api,core,j,datasets['fit'],datasets['monitor'],vocab,device,s,er,ensure_dir(dest/'ehr'),{**contract,'stage':'ehr','recipe':er})
            STAGE=f'fit_monitor_representations_f{f}_s{s}';fr=core.representations(api,ehr,datasets['fit'],visuals['fit'],device);mr=core.representations(api,ehr,datasets['monitor'],visuals['monitor'],device)
            for role,rep in (('fit',fr),('monitor',mr)):
                need(int(rep['anchor_valid'].sum())==roles[role]['valid_anchors'] and not rep['ehr_at_cxr'][rep['anchor_valid']==0].any(),'anchor_count')
            STAGE=f'alignment_f{f}_s{s}';print(f'P4E5D_START fold={f} seed={s} stage=alignment',file=sys.stderr,flush=True)
            # Bind the actual frozen independent-view representation bytes, not only input pins.
            rh={role:{k:hashlib.sha256(np.ascontiguousarray(rep[k]).tobytes()).hexdigest() for k in ('ehr_at_48','ehr_at_cxr','cxr','anchor_valid','cxr_age','ehr_quality','cxr_prediction_entropy')} for role,rep in (('fit',fr),('monitor',mr))}
            alignment,am=train_alignment(api,core,j,fr,mr,device,s,ar,ensure_dir(dest/'alignment'),{**contract,'stage':'alignment','recipe':ar,'ehr_best_sha256':em['best_sha256'],'representation_hashes':rh})
            for path,h in pins.items():pin(path,h)
            old.verify_protected(repo);need(require_context(rt).metadata==ctx.metadata,'original_context_changed')
            runs.append({'fold':f,'seed':s,'roles':roles,'ehr':{k:em[k] for k in ('best_epoch','epochs_completed','best_sha256','contract_sha256')},'alignment':{k:am[k] for k in ('best_epoch','epochs_completed','best_sha256','contract_sha256')}})
            contexts.append((rt,ctx.metadata));del ehr,alignment,fr,mr,datasets,visuals,ds,visual
            torch.cuda.empty_cache();print(f'P4E5D_COMPLETE fold={f} seed={s}',file=sys.stderr,flush=True)
        STAGE='final_integrity'
        for path,h in pins.items():pin(path,h)
        for rt,meta in contexts:need(require_context(rt).metadata==meta,'original_context_changed')
        old.verify_protected(repo)
    return {'status':'STAGE1_COMPLETE' if len(keys)==9 else 'AUTHORIZED_SUBSET_COMPLETE','artifact_type':'TRCG_P4E5D_STAGE1_TRAINING_V1','aggregate_only':True,'source_sha256':sha(__file__),'scientific_schedule_sha256':SCHEDULE,'integration_preflight_sha256':PREFLIGHT,'authorization_sha256':auth_sha,'runs':runs,'completed_contexts':len(runs),'completed_training_stages':2*len(runs),'original_p5_protected_pins_verified':True,'historical_holdout_episodes_not_read':True,'no_calibration_outer_evaluation_fusion_training_or_raw_scan':True,'frozen_cxr_reused':True,'environment':environment(device),'limitations':['Only fit/monitor EHR and alignment training. No clinical metrics on outer or historical holdout roles.','Checkpoints and any local journal contain private derived model artifacts; do not upload or commit.','Synthetic exact-resume parity is not a claim of exact clinical GPU determinism. Uncommitted partials require explicit recovery review.']}


def cxr_fields(j,z,ids):return j.cxr_fields(z,ids)


def main():
    global STAGE
    p=argparse.ArgumentParser(allow_abbrev=False);mode=p.add_mutually_exclusive_group(required=True);mode.add_argument('--self-test',action='store_true');mode.add_argument('--execute-stage1',action='store_true')
    for name in ('repo','schedule','integration-result','integration-source','core-source','tensor-source','source-export','task4-source','replay-preflight-source'):p.add_argument('--'+name,required=True)
    for name in ('tensor-result','context-result','replay-result','authorization','verification-result'):p.add_argument('--'+name)
    p.add_argument('--approve-local-stage1-training',action='store_true');p.add_argument('--fold',type=int);p.add_argument('--seed',type=int);a=p.parse_args()
    # Resolve all input paths before changing working directory.
    for k,v in vars(a).items():
        if isinstance(v,str):setattr(a,k,str(Path(v).resolve(strict=True)))
    need(torch.cuda.is_available(),'cuda_required');device=torch.device('cuda:0')
    if a.self_test:need(not a.approve_local_stage1_training and a.authorization is None and a.verification_result is None and a.fold is None and a.seed is None and all(getattr(a,k) is None for k in ('tensor_result','context_result','replay_result')),'synthetic_only_scope')
    else:need(all(getattr(a,k) for k in ('tensor_result','context_result','replay_result','authorization','verification_result')) and a.approve_local_stage1_training,'execution_gate')
    repo,pins,schedule,preflight,core,g,old,j,api=verified_inputs(a)
    if a.self_test:
        STAGE='synthetic_actual_loops';checks=synthetic_test(api,core,j,g,device)
        for f,h in pins.items():pin(f,h)
        old.verify_protected(repo)
        result={'status':'PASS','artifact_type':'TRCG_P4E5D_STAGE1_WINDOWS_VERIFICATION_V1','aggregate_only':True,'source_sha256':sha(__file__),'schedule_sha256':SCHEDULE,'integration_preflight_sha256':PREFLIGHT,'checks':checks,'environment':environment(device),'original_p5_protected_pins_verified':True,'no_clinical_data_or_training':True,'technical_training_authorization_created':False}
    else:
        STAGE='technical_authorization';keys,auth_sha=authorize(a,device)
        result=clinical_stage1(a,repo,pins,schedule,preflight,core,g,old,j,api,device,keys,auth_sha)
    print(json.dumps(result,indent=2,sort_keys=True,allow_nan=False))

if __name__=='__main__':
    try:main()
    except Exception as e:
        print(json.dumps({'status':'STOPPED','stage':STAGE,'exception':type(e).__name__,'frames':[{'file':Path(f.filename).name,'function':f.name,'line':f.lineno} for f in traceback.extract_tb(e.__traceback__)[-6:]]}),file=sys.stderr,flush=True);sys.exit(1)
