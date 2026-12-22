#!/usr/bin/env python3
"""Arm B: original recording-aware tensors and EHR/CXR encoders, masked alignment only."""
from __future__ import annotations
import argparse,hashlib,importlib.util,json,math,os,sys,tempfile,traceback,zipfile,shutil
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset
HERE=Path(__file__).resolve().parent
GRID={(f,s) for f in (2,3,4) for s in (42,43,44)}
AL='df83522d62755f2270c2555f381aaefeb7e727020ba7ae54286baaf5a6d7d95a'
FU='82b499525db97ae3bfc7cfdc4b30ee5ebe230e8a312b5abf2d9923429322d8b3'
CORE='03679b3073d57c0c3f217a522c468d2fcbd6d7798a47c3f672e4242bf5fbdf0c'
PILOT='0d307d2a4a49890e11b9ce0e5e30dfdb7cd1c0e978a95bcb0ca934d7cc2f42c5'
REMAINING='c9c8a4702a20cf6b3753e16edcc9ac321764144b887106d544dc36a1bd5152ba'
STAT='85a47c659ede1b3f78f134d132b72e008e3c2969ed17617270e8f366031f9d4a'
STAGE='setup'
def need(x,tag):
 if not x:raise RuntimeError(tag)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def pin(p,h):
 p=Path(p);need(p.is_file() and not p.is_symlink() and p.resolve()==p.absolute() and sha(p)==h,'PIN_MISMATCH');return p
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def canon(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def load(n,p,h):
 pin(p,h);sp=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(sp);sys.modules[n]=m;sp.loader.exec_module(m);return m
def subject_codes(a):
 flag=np.asarray(a['anchor_valid']);ids=np.asarray(a['subject_id']);need(ids.shape==flag.shape and np.isin(flag,[0,1]).all() and ids.dtype.kind in 'USi','SUBJECT_IDENTITY');ids=ids[flag.astype(bool)].astype(str);need(all(x.strip() for x in ids),'SUBJECT_EMPTY');_,codes=np.unique(ids,return_inverse=True);return torch.tensor(codes,dtype=torch.long)
def masked_loss(model,a,b,ids):
 left,right=model(a,b);z=model.logit_scale.exp().clamp(max=100)*(left@right.T)
 # subject codes travel with the original shuffled tensor rows. Symmetric off-diagonal masking.
 need(z.ndim==2 and z.shape[0]==z.shape[1]==len(ids) and len(ids)>=2 and bool(torch.isfinite(z).all()),'LOSS_SHAPE')
 need(ids.dtype==torch.long and ids.ndim==1 and int(torch.unique(ids).numel())>=2,'NO_VALID_NEGATIVES')
 mask=ids[:,None].eq(ids[None,:]);mask.fill_diagonal_(False)
 if bool(mask.any()):z=z.masked_fill(mask,float('-inf'))
 target=torch.arange(len(ids),device=z.device)
 return .5*(nn.functional.cross_entropy(z,target)+nn.functional.cross_entropy(z.T,target))
def train_function(s1):
 # Verify derived code against a fresh exact transformation of original pinned function.
 src=Path(s1.__file__).read_text(encoding='utf-8-sig');src=src[src.index('def train_alignment('):src.index('\ndef synthetic_test(')].strip()
 for a,b in [('ds=TensorDataset(e,c);','codes=subject_codes(fit); monitor_codes=subject_codes(monitor).to(device); need(len(codes)==len(e) and len(monitor_codes)==len(me),"subject_pair_length"); ds=TensorDataset(e,c,codes);'),('for a,b in loader:','for a,b,ids in loader:'),('api._alignment_loss(model,a.to(device),b.to(device))','masked_loss(model,a.to(device),b.to(device),ids.to(device))'),('api._alignment_loss(model,me,mc)','masked_loss(model,me,mc,monitor_codes)')]:
  need(src.count(a)==1,'ORIGINAL_TRAINING_INTERFACE');src=src.replace(a,b)
 file=HERE/'masked_training.py';need(file.read_text().split('\n',1)[1].strip()==src,'DERIVED_SOURCE_MISMATCH');ns=dict(vars(s1),subject_codes=subject_codes,masked_loss=masked_loss);exec(compile(src,str(file),'exec'),ns);return ns['train_alignment']
def schedule_gate(api,fit,mon,seed,recipe):
 ids=subject_codes(fit);mi=subject_codes(mon);n=len(ids);bs,drop=api.alignment_batch_plan(valid_anchor_count=n,requested_batch_size=recipe['requested_batch_size']);need(drop is True and len(mi)>=2 and len(torch.unique(mi))>=2,'MONITOR_NEGATIVES');sampler=api.EpochRandomSampler(ids,seed=seed);total=blocked=0
 for epoch in range(1,recipe['epoch_limit']+1):
  sampler.set_epoch(epoch);order=list(sampler);need(sorted(order)==list(range(n)),'SAMPLER_PERMUTATION')
  for i in range(0,n-bs+1,bs):
   v=ids[order[i:i+bs]];need(len(torch.unique(v))>=2,'FIT_NO_NEGATIVES');total+=1;blocked+=int(v[:,None].eq(v[None,:]).sum())-len(v)
 return {'checked_epochs':recipe['epoch_limit'],'checked_fit_batches':total,'potential_blocked_directed_entries':blocked,'monitor_blocked_directed_entries':int(mi[:,None].eq(mi[None,:]).sum())-len(mi)}
def verify_loss(api,device):
 torch.manual_seed(42);m=api.AlignmentProjectors().to(device);a=torch.randn(5,128,device=device);b=torch.randn(5,512,device=device);ids=torch.arange(5,device=device);u=api._alignment_loss(m,a,b);v=masked_loss(m,a,b,ids);need(torch.equal(u,v),'ORIGINAL_LOSS_PARITY');g1=torch.autograd.grad(u,tuple(m.parameters()));g2=torch.autograd.grad(v,tuple(m.parameters()));need(all(torch.equal(x,y) for x,y in zip(g1,g2)),'ORIGINAL_GRADIENT_PARITY')
 ids=torch.tensor([0,0,1,2,2],device=device);l,r=m(a,b);z=m.logit_scale.exp().clamp(max=100)*(l@r.T);ref=[]
 for mat in (z,z.T):
  for i in range(len(ids)):
   keep=(ids!=ids[i]);keep[i]=True;ref.append(torch.logsumexp(mat[i,keep],0)-mat[i,i])
 got=masked_loss(m,a,b,ids);need(torch.allclose(got,torch.stack(ref).mean(),atol=2e-6,rtol=1e-6),'MASKED_OBJECTIVE_PARITY');need(all(torch.isfinite(x).all() for x in torch.autograd.grad(got,tuple(m.parameters()))),'MASKED_GRADIENT')
 try:masked_loss(m,a,b,torch.zeros(5,dtype=torch.long,device=device))
 except RuntimeError as ex:need(str(ex)=='NO_VALID_NEGATIVES','NEGATIVE_REJECTION')
 else:raise RuntimeError('NEGATIVE_REJECTION')
def synthetic(al,s1,api,core,j,device):
 verify_loss(api,device);train=train_function(s1);original=s1.train_alignment;s1.train_alignment=train
 try:al.synthetic_alignment(api,s1,core,j,device)
 finally:s1.train_alignment=original
 return True
class JournalOS:
 def __getattr__(self,n):return getattr(os,n)
 def replace(self,src,dst):
  import time
  for i in range(9):
   try:return os.replace(src,dst)
   except PermissionError as exc:
    if i==8 or getattr(exc,'winerror',None) not in (5,32,33):raise
    time.sleep(min(.25*2**i,4))
def index(rows):
 x={(r['fold'],r['seed']):r for r in rows};need(len(rows)==9 and set(x)==GRID,'RUN_GRID');return x
def old_dataset(f,ref,orig,core,g):
 p=ref/f'fold{f}'/'tensors.sqlite3';need(not any(Path(str(p)+s).exists() for s in ('-wal','-shm','-journal')),'SQLITE_SIDECAR');data={};counts={}
 with closing(g.open_db(p)) as c:
  for role in ('fit','monitor'):
   rows=c.execute('SELECT stay_id,subject_id,label FROM tensors WHERE role=? ORDER BY ordinal',(role,)).fetchall();ds=core.CorrectedRoleDataset(c,role,rows,g.unpack_tensor);v=sum(x[-1] is not None for x in ds.rows);cnt={'stays':len(ds),'subjects':len(ds.subjects),'deaths':int(ds.labels.sum()),'invalid_anchors':len(ds)-v};need(all(cnt==orig[f,s]['roles'][role] for s in (42,43,44)),'ORIGINAL_ROLE_COUNTS');data[role]=ds;counts[role]=cnt
 core.check_roles(data['fit'],data['monitor']);return data,counts

def replay_role(al,fu,core,api,model,ds,vis,dev,tag,role,expected):
 a=al.build_rep(core,api,model,ds,vis,dev,tag);need(fu.representation_hashes(a,a)[role]==expected,'ORIGINAL_REPRESENTATION_REPLAY_MISMATCH');return a

def completed_original(s1,path,q,model):
 # External pinned aggregate authenticates the exact contract; no reliance on self-declared hashes.
 pin(path/'best.pt',q['best_sha256']);r=read(path/'complete.json');ct=r['contract'];need(canon(ct)==q['contract_sha256'],'ORIGINAL_CONTRACT');got=s1.finished(path,ct,model);need(got is not None and all(got[k]==q[k] for k in ('best_epoch','best_sha256','epochs_completed','contract_sha256')),'ORIGINAL_COMPLETION');return model,ct

def main():
 global STAGE
 p=argparse.ArgumentParser(allow_abbrev=False);p.add_argument('--repo',type=Path,required=True);p.add_argument('--downloads',type=Path,required=True);p.add_argument('--mode',choices=['preflight','run'],required=True);a=p.parse_args();need(torch.cuda.is_available(),'CUDA_REQUIRED');dev=torch.device('cuda:0');dl=a.downloads.resolve(strict=True);repo=a.repo.resolve(strict=True);results=dl/'TRCG_Phase3_Results';pkg=dl/'TRCG_P11E_ARM_A_EHR_TRAINING_V11';source=pkg/'source'
 STAGE='source_pins';al=load('_arm_a_alignment',dl/'TRCG_P11E_ARM_A_ALIGNMENT_V1.py',AL);fu=load('_original_fusion',dl/'TRCG_P11E_ARM_A_FUSION_V1'/'TRCG_P4E6_FUSION_RUNNER_V1.py',FU);e=al.load(pkg/'train_arm_a_ehr.py');state=e.inputs(SimpleNamespace(repo=repo,source=source,results=results));repo,results,pins,_,s1,core,j,g,api,material,runs,orig,root,ref=state
 # Reuse authenticated source loader, but NEVER decode Arm A tensors. Reference database only.
 pp=pin(HERE/'task1_p4e5d_stage1_pilot_f2_s42_v1.json',PILOT);rp=pin(HERE/'task1_p4e5d_stage1_remaining_v1.json',REMAINING);pa,ra=read(pp),read(rp);prior=index(pa['runs']+ra['runs']);env=s1.environment(dev);need(env==pa['environment']==ra['environment'],'ORIGINAL_ENVIRONMENT');pin(results/'p11e_arm_a_paired_statistics_aggregate_v1.json',STAT)
 for d in (pa,ra):need(d['source_sha256']==s1.sha(source/'TRCG_P4E5D_STAGE1_RUNNER_V1.py') and d['scientific_schedule_sha256']==s1.SCHEDULE and d['aggregate_only'] is True,'ORIGINAL_AGGREGATE')
 sched=read(source/'TRCG_P4E5_TRAINING_SCHEDULE_PENDING_V3.json');recipe=sched['original_recipes_scalar_subset']['temporal_alignment'];train=train_function(s1);j.os=JournalOS();cr,rr=[al.proof(n,dl,repo) for n in al.PROOFS];need(cr['status']==rr['status']=='PASS' and rr['controls_pass'] is True and rr['control_joint_exact_rows']==81 and rr['outer_joint_exact_rows']==8832,'CXR_PROOF');cm,rm=index(cr['runs']),index(rr['runs'])
 from p5.production_context import production_run_root
 work=s1.ensure_dir(repo/'phase3_p11e_arm_b_v1/private_alignment_v1');need(shutil.disk_usage(work).free>=1<<30,'DISK_SPACE');oldroot=repo/'p4e1/generated/corrected-availability-v1/stage1-training-v1';base={'runner_sha256':sha(__file__),'masked_training_sha256':sha(HERE/'masked_training.py'),'original_stage1_aggregate_sha256s':[PILOT,REMAINING],'schedule_sha256':s1.SCHEDULE,'source_inventory_sha256':canon({str(k.relative_to(repo)).replace('\\','/'):v for k,v in pins.items() if k.is_relative_to(repo)}),'cxr_proof_sha256':al.PROOFS,'recipe':recipe,'environment':env,'scope':'arm_b_reference_inputs_masked_alignment_fit_monitor_only'};pre=results/'p11e_arm_b_alignment_preflight_v1.json';out=results/'p11e_arm_b_alignment_aggregate_v1.json';rows=[];checks=[]
 with s1.writer_lock(work):
  if a.mode=='preflight':STAGE='synthetic_cuda';synthetic(al,s1,api,core,j,dev)
  else:
   r=read(pre);need(r['status']=='PASS' and all(r[k]==v for k,v in base.items()) and len(r['checks'])==9,'PREFLIGHT_GATE')
  for f in (2,3,4):
   STAGE=f'fold_{f}_reference';data,counts=old_dataset(f,ref,orig,core,g)
   for s in (42,43,44):
    STAGE=f'bind_f{f}_s{s}';e.seal(pins);q=prior[f,s];t=orig[f,s];old=oldroot/f'fold{f}'/f'seed{s}';vocab=read(ref/f'fold{f}'/f'seed{s}'/'ehr_preprocessor.json')['categorical_vocab'];api.configure_reproducibility(s,device=dev);model,ec=completed_original(s1,old/'ehr',q['ehr'],api.EHRMortality(vocab).to(dev));_,ac=completed_original(s1,old/'alignment',q['alignment'],api.AlignmentProjectors().to(dev));need(ec['fold']==ac['fold']==f and ec['seed']==ac['seed']==s and ec['tensor_database_sha256']==ac['tensor_database_sha256']==t['fold_tensor_database_sha256'] and ac['ehr_best_sha256']==q['ehr']['best_sha256'] and ac['recipe']==recipe and ec['environment']==ac['environment']==env,'ORIGINAL_CONTRACT_LINEAGE')
    vis={};cpins={};membership={}
    for role in ('fit','monitor'):
     need(q['roles'][role]['stays']==counts[role]['stays'] and q['roles'][role]['valid_anchors']==counts[role]['stays']-counts[role]['invalid_anchors'],'ORIGINAL_ROLE_BINDING');vis[role],ppins=al.cxr_inputs(production_run_root(outer_fold=f,seed=s),cm[f,s],rm[f,s],data[role],role,j);cpins.update(ppins);membership[role]={'subject_id':np.array([x[1] for x in data[role].rows]),'anchor_valid':np.array([x[-1] is not None for x in data[role].rows])}
     need(ac['fit_monitor_cxr_sha256'][role]==cm[f,s]['roles'][role]['cxr_representation_sha256'],'ORIGINAL_CXR_BINDING')
    gate=schedule_gate(api,membership['fit'],membership['monitor'],s,recipe);check={'fold':f,'seed':s,**gate};checks.append(check);print(f'P11E_ARM_B_BIND_PASS fold={f} seed={s}',flush=True)
    if a.mode=='run':
     need(check in r['checks'],'MEMBERSHIP_PREFLIGHT_CHANGED');dest=s1.ensure_dir(work/f'fold{f}'/f'seed{s}');cache=s1.ensure_dir(dest/'representations');reps={};marks={}
     for role in ('fit','monitor'):
      STAGE=f'replay_{role}_f{f}_s{s}';binding=canon({'reference_contract':q['alignment']['contract_sha256'],'role':role,'original_hashes':ac['representation_hashes'][role]});reps[role],marks[role]=al.cache_rep(cache,role,binding,data[role],vis[role],lambda:replay_role(al,fu,core,api,model,data[role],vis[role],dev,f'arm=B fold={f} seed={s} role={role}',role,ac['representation_hashes'][role]),e.write_once)
     rh=fu.representation_hashes(reps['fit'],reps['monitor']);need(rh==ac['representation_hashes'],'ORIGINAL_REPRESENTATION_REPLAY_MISMATCH');print(f'P11E_ARM_B_EXACT_REFERENCE_REPLAY fold={f} seed={s}',flush=True)
     contract={**base,'stage':'alignment','fold':f,'seed':s,'roles':['fit','monitor'],'role_counts':counts,'ehr_best_sha256':q['ehr']['best_sha256'],'reference_alignment_best_sha256':q['alignment']['best_sha256'],'reference_alignment_contract_sha256':q['alignment']['contract_sha256'],'cxr_checkpoint_sha256':cm[f,s]['cxr_checkpoint_sha256'],'representation_hashes':rh,'representation_sha256':{k:v['sha256'] for k,v in marks.items()},'same_subject_masking':True,'membership_gate':gate}
     STAGE=f'masked_alignment_f{f}_s{s}';_,rec=train(api,core,j,reps['fit'],reps['monitor'],dev,s,recipe,s1.ensure_dir(dest/'alignment'),contract);rows.append({'fold':f,'seed':s,'roles':counts,**{k:contract[k] for k in ('ehr_best_sha256','reference_alignment_best_sha256','reference_alignment_contract_sha256','cxr_checkpoint_sha256','representation_sha256','membership_gate')},**{k:rec[k] for k in ('best_epoch','epochs_completed','best_sha256','contract_sha256','history_sha256')}});del reps;print(f'P11E_ARM_B_ALIGNMENT_COMPLETE fold={f} seed={s} completed={len(rows)}/9',flush=True)
    for path,h in cpins.items():pin(path,h)
    pin(old/'ehr'/'best.pt',q['ehr']['best_sha256']);pin(old/'alignment'/'best.pt',q['alignment']['best_sha256']);del model,vis;torch.cuda.empty_cache()
   del data
  e.seal(pins);need(len(checks)==9,'GRID');
  if a.mode=='preflight':e.write_once(pre,{**base,'status':'PASS','aggregate_only':True,'checks':checks,'clinical_training':False});print('P11E_ARM_B_PREFLIGHT_PASS',flush=True)
  else:need(len(rows)==9,'TRAINING_GRID');e.write_once(out,{**base,'status':'COMPLETE','aggregate_only':True,'completed_contexts':9,'runs':rows,'same_subject_masking':True,'unit_repairs':False,'ehr_retraining':False,'cxr_training':False,'fusion_training':False,'calibration':False,'outer_evaluation':False,'historical_holdout_access':False,'raw_scan':False,'limitations':['Reference input and encoder lineage retained; alignment loss only changed.','No predictive performance results.','Exact original representation replay required.']});print('UPLOAD: '+str(out),flush=True)
if __name__=='__main__':
 try:main()
 except Exception as exc:
  print(json.dumps({'status':'STOPPED','stage':STAGE,'exception':type(exc).__name__,'category':str(exc) if type(exc) is RuntimeError and str(exc).replace('_','').isalnum() and str(exc).isupper() else 'LOCAL_CHECK_FAILED','frames':[{'file':Path(f.filename).name,'function':f.name,'line':f.lineno} for f in traceback.extract_tb(exc.__traceback__)[-5:]]}),file=sys.stderr,flush=True);sys.exit(1)
