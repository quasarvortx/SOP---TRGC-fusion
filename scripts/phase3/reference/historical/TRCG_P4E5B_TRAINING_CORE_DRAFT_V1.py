#!/usr/bin/env python3
"""Corrected P5 training core draft. CLI is synthetic-only; no real cohort runner.
Original supervised epoch/evaluation, sampler, collate and contrastive objective
are reused. Checkpoint publication, production authorization and CXR cache binding
are deliberately NOT implemented by this draft. No clinical data is accessed.
"""
from __future__ import annotations
import argparse, copy, hashlib, io, json, math, sqlite3, sys
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import Mapping, Any
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, TensorDataset

ROLES=('fit','monitor')
FIELDS=('times','values','categories','mask','delta')
APPROVED='ed93c7ae86208f8781da3019e44037b2c5a751f30dafba6dfd17b2eb489d90cc'
READINESS_SHA='2240113d78f521c699613320322c0e88608ac5cc1dad428c5253864f7d953451'
SCHEMA='''CREATE TABLE tensors (ordinal INTEGER PRIMARY KEY, stay_id TEXT UNIQUE NOT NULL,
subject_id TEXT NOT NULL, role TEXT NOT NULL, label INTEGER NOT NULL,
cxr_elapsed_num TEXT NOT NULL,cxr_elapsed_den TEXT NOT NULL,anchor_valid INTEGER NOT NULL,
ehr48 BLOB NOT NULL,ehr48_sha TEXT NOT NULL,ehrcxr BLOB,ehrcxr_sha TEXT)'''

def need(ok,tag):
    if not ok: raise ValueError(tag)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def digest(b):return hashlib.sha256(b).hexdigest()
def state_cpu(m):return {k:v.detach().cpu().clone() for k,v in m.state_dict().items()}

def decode(blob,h,unpack):
    need(isinstance(blob,bytes) and digest(blob)==h,'tensor_digest')
    with np.load(io.BytesIO(blob),allow_pickle=False) as z:n=int(z['mask'].sum())
    need(n>0,'empty_nonnull_tensor')
    return unpack(blob,n)

def exact_age(num,den):
    t=Fraction(int(num),int(den));need(0<=t<=172800,'age_bounds')
    return np.float32(float((Fraction(172800)-t)/3600))

class CorrectedRoleDataset(Dataset):
    """Only one training role, ordered as in the authenticated source manifest.
    expected_identity: explicit ordered (stay, subject, binary label) tuples.
    Future production caller must authenticate database and role manifest first.
    """
    def __init__(self,connection,role,expected_identity,unpack):
        need(role in ROLES,'fit_monitor_only');self.role=role;self.unpack=unpack
        rows=connection.execute('SELECT ordinal,stay_id,subject_id,label,cxr_elapsed_num,cxr_elapsed_den,anchor_valid,ehr48,ehr48_sha,ehrcxr,ehrcxr_sha FROM tensors WHERE role=? ORDER BY ordinal',(role,)).fetchall()
        need([(r[1],r[2],r[3]) for r in rows]==list(expected_identity),'ordered_role_identity')
        need(len(rows)>0 and len({r[1] for r in rows})==len(rows) and all(r[3] in (0,1) for r in rows),'role_inventory')
        self.rows=[];self.labels=np.asarray([r[3] for r in rows],dtype=np.int64);self.subjects={r[2] for r in rows}
        for _,sid,sub,y,num,den,valid,a,ah,b,bh in rows:
            need(valid in (0,1),'anchor_flag');f=decode(a,ah,unpack)
            if valid:anchor=decode(b,bh,unpack)
            else:
                need(b is None and bh is None,'invalid_anchor_payload');anchor=None
            self.rows.append((sid,sub,y,exact_age(num,den),f,anchor))
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):
        sid,sub,y,age,f,anchor=self.rows[i]
        sample={k:torch.as_tensor(f[k],dtype=torch.long if k=='categories' else torch.float32) for k in FIELDS}
        return sample,torch.tensor(float(y)),sid

def check_roles(fit,monitor):
    need(fit.role=='fit' and monitor.role=='monitor' and not (fit.subjects & monitor.subjects),'patient_role_overlap')
    need(set(fit.labels)==set(monitor.labels)=={0,1},'missing_outcome_class')

def fit_ehr(api,fit,monitor,vocab,*,device,seed,epochs,patience,batch_size,accumulation_steps,lr,use_amp):
    """In-memory draft; authentic original epoch functions, no checkpoint writes."""
    check_roles(fit,monitor);need(min(epochs,patience,batch_size,accumulation_steps)>0 and lr>0,'recipe')
    need(not use_amp or device.type=='cuda','amp_device')
    model=api.construct_seeded_model(seed=seed,device=device,factory=lambda:api.EHRMortality(vocab)).to(device)
    api.configure_reproducibility(seed,device=device)
    sampler=api.EpochRandomSampler(fit,seed=seed)
    fl=DataLoader(fit,batch_size=batch_size,sampler=sampler,collate_fn=api.b1_ehr_collate,num_workers=0,pin_memory=device.type=='cuda')
    ml=DataLoader(monitor,batch_size=batch_size,shuffle=False,collate_fn=api.b1_ehr_collate,num_workers=0,pin_memory=device.type=='cuda')
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=1e-4)
    scaler=torch.amp.GradScaler('cuda',enabled=True) if use_amp else None
    weight=torch.tensor(api.positive_weight(fit.labels),device=device,dtype=torch.float32)
    def forward(batch):return model({k:v.to(device,non_blocking=device.type=='cuda') for k,v in batch[0].items()})
    best_ap=best_auc=-float('inf');best=None;bad=0;history=[];best_epoch=0
    for epoch in range(1,epochs+1):
        if bad>=patience:break
        sampler.set_epoch(epoch)
        loss=api.accumulated_binary_epoch(model,fl,opt,device=device,pos_weight=weight,accumulation_steps=accumulation_steps,forward=forward,scaler=scaler,freeze_batchnorm=False)
        metrics=api.evaluate_binary(model,ml,device=device,pos_weight=weight,forward=forward)
        better=metrics['auprc']>best_ap+1e-6 or (abs(metrics['auprc']-best_ap)<=1e-6 and metrics['auroc']>best_auc+1e-6)
        if better:
            best_ap,best_auc=metrics['auprc'],metrics['auroc'];best=state_cpu(model);best_epoch=epoch;bad=0
        else:bad+=1
        history.append({'epoch':epoch,'train_loss':loss,'monitor':metrics,'best_epoch':best_epoch})
    need(best is not None,'no_best_ehr');model.load_state_dict(best);model.requires_grad_(False).eval()
    return model,history,best_epoch

@torch.inference_mode()
def representations(api,model,role,cxr_by_stay,device):
    """New adapter: only independent corrected EHR views; CXR fields passed in.
    Caller must bind frozen CXR by ordered identities, checkpoint and payload hash.
    """
    need(role.role in ROLES and not model.training and not any(p.requires_grad for p in model.parameters()),'frozen_role_model')
    need(set(cxr_by_stay)=={r[0] for r in role.rows},'cxr_identity_set')
    data={k:[] for k in ('ehr_at_48','ehr_at_cxr','cxr','cxr_age','cxr_prediction_entropy','anchor_valid','ehr_quality','label','stay_id','subject_id')}
    def batch(e):
        t={k:torch.as_tensor(e[k],dtype=torch.long if k=='categories' else torch.float32) for k in FIELDS}
        return api.b1_ehr_collate([(t,torch.tensor(0.),'local')])[0]
    def enc(e):
        b={k:v.to(device) for k,v in batch(e).items()}
        with torch.amp.autocast('cuda',enabled=device.type=='cuda'):z=model.encoder(b)
        v=z.float().cpu().numpy()[0];need(v.shape==(128,) and np.isfinite(v).all(),'ehr_embedding');return v
    for sid,sub,y,age,f,a in role.rows:
        cxr,entropy=cxr_by_stay[sid];cxr=np.asarray(cxr);entropy=float(entropy)
        need(cxr.shape==(512,) and cxr.dtype==np.float32 and np.isfinite(cxr).all() and 0<=entropy<=1.000001,'cxr_contract')
        valid=a is not None
        row={'ehr_at_48':enc(f),'ehr_at_cxr':enc(a) if valid else np.zeros(128,np.float32),'cxr':cxr,'cxr_age':age,'cxr_prediction_entropy':np.float32(entropy),'anchor_valid':np.float32(valid),'ehr_quality':api._ehr_observation_quality(batch(f),0),'label':y,'stay_id':sid,'subject_id':sub}
        for k,v in row.items():data[k].append(v)
    return {k:np.asarray(v) for k,v in data.items()}

def valid_alignment_pairs(a,device):
    flag=np.asarray(a['anchor_valid']);need(np.isin(flag,[0,1]).all(),'alignment_flags')
    valid=flag.astype(bool);ehr=np.asarray(a['ehr_at_cxr']);cxr=np.asarray(a['cxr'])
    need(ehr.shape==(len(flag),128) and cxr.shape==(len(flag),512) and np.isfinite(ehr).all() and np.isfinite(cxr).all() and not ehr[~valid].any(),'alignment_contract')
    need(int(valid.sum())>=2,'too_few_valid_anchors')
    return torch.tensor(ehr[valid],dtype=torch.float32,device=device),torch.tensor(cxr[valid],dtype=torch.float32,device=device)

def fit_alignment(api,fit,monitor,*,device,seed,epochs,patience,batch_size,lr):
    need(not set(fit['subject_id'])&set(monitor['subject_id']),'alignment_role_overlap')
    need(min(epochs,patience)>0 and batch_size>=2 and lr>0,'alignment_recipe')
    api.configure_reproducibility(seed,device=device)
    e,c=valid_alignment_pairs(fit,torch.device('cpu'));me,mc=valid_alignment_pairs(monitor,device)
    effective,drop=api.alignment_batch_plan(valid_anchor_count=len(e),requested_batch_size=batch_size)
    ds=TensorDataset(e,c);sampler=api.EpochRandomSampler(ds,seed=seed)
    loader=DataLoader(ds,batch_size=effective,sampler=sampler,drop_last=drop,num_workers=0)
    model=api.AlignmentProjectors().to(device);opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=1e-4)
    best_loss=float('inf');best=None;best_epoch=0;bad=0;history=[]
    for epoch in range(1,epochs+1):
        if bad>=patience:break
        sampler.set_epoch(epoch);model.train();losses=[]
        for a,b in loader:
            opt.zero_grad(set_to_none=True);loss=api._alignment_loss(model,a.to(device),b.to(device))
            need(torch.isfinite(loss).item() and loss.item()>=0,'alignment_loss');loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step();losses.append(float(loss.detach().cpu()))
        need(bool(losses),'alignment_empty_epoch');model.eval()
        with torch.inference_mode():ml=float(api._alignment_loss(model,me,mc).cpu())
        need(math.isfinite(ml) and ml>=0,'alignment_monitor_loss')
        if ml<best_loss-1e-6:best_loss=ml;best=state_cpu(model);best_epoch=epoch;bad=0
        else:bad+=1
        history.append({'epoch':epoch,'train_loss':float(np.mean(losses)),'monitor_loss':ml,'best_epoch':best_epoch})
    need(best is not None,'alignment_no_best');model.load_state_dict(best);model.requires_grad_(False).eval()
    return model,history,best_epoch

def reject(fn):
    try:fn()
    except (ValueError,RuntimeError):return
    raise AssertionError('expected_rejection_missing')

def synthetic_core(api,pack,unpack):
    torch.set_num_threads(1);device=torch.device('cpu');rng=np.random.default_rng(442)
    def event(vals):
        n=len(vals);t=np.arange(1,n+1,dtype=np.float32);x=np.zeros((n,17),np.float32);m=x.copy();x[:,8]=vals;m[:,8]=1
        return dict(times=t,normalized_time=t/np.float32(48),values=x,mask=m,delta=np.zeros_like(x),categories=np.zeros((n,17),np.int64))
    c=sqlite3.connect(':memory:');c.execute(SCHEMA);ids={k:[] for k in ('fit','monitor','calibration','outer_evaluation')};visual={k:{} for k in ids}
    for i,role in enumerate(['fit']*6+['monitor']*4+['calibration']+['outer_evaluation']):
        sid=f'synthetic-{i}';sub=f'patient-{i}';y=i%2;valid=int(i not in (0,6));f=event([float(i),float(i+1)]);a=event([float(i)-3.]);fb,fh=pack(f,2);ab,ah=pack(a,1) if valid else (None,None)
        c.execute('INSERT INTO tensors VALUES(?,?,?,?,?,?,?,?,?,?,?,?)',(i,sid,sub,role,y,'432000000001','10000000',valid,fb,fh,ab,ah));ids[role].append((sid,sub,y));visual[role][sid]=(rng.normal(size=512).astype(np.float32),0.5)
    fit=CorrectedRoleDataset(c,'fit',ids['fit'],unpack);mon=CorrectedRoleDataset(c,'monitor',ids['monitor'],unpack)
    reject(lambda:CorrectedRoleDataset(c,'outer_evaluation',ids['outer_evaluation'],unpack));reject(lambda:CorrectedRoleDataset(c,'calibration',ids['calibration'],unpack));reject(lambda:CorrectedRoleDataset(c,'fit',ids['fit'][::-1],unpack))
    c.execute("UPDATE tensors SET ehr48_sha='bad' WHERE ordinal=0");reject(lambda:CorrectedRoleDataset(c,'fit',ids['fit'],unpack));c.close()
    check_roles(fit,mon);mon.subjects.add(next(iter(fit.subjects)));reject(lambda:check_roles(fit,mon));mon.subjects= {r[1] for r in mon.rows}
    need(exact_age('0','1')==48 and exact_age('172800','1')==0,'synthetic_age_boundary')
    ehr,h,b=fit_ehr(api,fit,mon,{},device=device,seed=42,epochs=2,patience=2,batch_size=2,accumulation_steps=2,lr=0.0003,use_amp=False)
    need(len(h)==2 and 1<=b<=2 and all(math.isfinite(x['train_loss']) for x in h),'synthetic_ehr_fit')
    calls=[];hook=ehr.encoder.register_forward_pre_hook(lambda m,args:calls.append(int(args[0]['lengths'][0])))
    fr=representations(api,ehr,fit,visual['fit'],device);mr=representations(api,ehr,mon,visual['monitor'],device);hook.remove()
    need(len(calls)==18 and calls.count(2)==10 and calls.count(1)==8,'independent_call_counts');need(not fr['ehr_at_cxr'][0].any() and not mr['ehr_at_cxr'][0].any(),'zero_anchor');need(np.array_equal(fr['label'],fit.labels) and np.array_equal(mr['label'],mon.labels),'rep_label_identity')
    need(len(valid_alignment_pairs(fr,device)[0])==5 and len(valid_alignment_pairs(mr,device)[0])==3,'alignment_valid_counts')
    alignment,ah,ab=fit_alignment(api,fr,mr,device=device,seed=42,epochs=2,patience=2,batch_size=2,lr=0.001)
    need(len(ah)==2 and 1<=ab<=2,'alignment_fit')
    print('P4E5B_SYNTHETIC_EHR_ALIGNMENT: PASS',flush=True)
    return ehr,alignment,fr,mr

def synthetic_fusion(api,ehr,alignment,fr,mr):
    # Actual model-specific fallback after making the zero-initialized residual nonzero.
    device=torch.device('cpu');cxr_head=nn.Linear(512,1)
    for name in ('frozen_mlp','safe_trcg','p4_null_w','p4_a_w','p5_null_u'):
        dep={'ehr_head_state':copy.deepcopy(ehr.head.state_dict()),'cxr_head_state':copy.deepcopy(cxr_head.state_dict()),'alignment_state':copy.deepcopy(alignment.state_dict()),'ehr_head':copy.deepcopy(ehr.head),'alignment':copy.deepcopy(alignment)}
        model=api.build_primary_model(name,seed=42,dependencies=dep)
        # Synthetic tuple loader; no clinical role or production data access.
        def make(a):
            features=api._fusion_features(a,name)
            need(not any(k.startswith(('clinical_','quality_proxy_')) for k in features),'unexpected_features')
            f={k:torch.as_tensor(v,dtype=torch.float32) for k,v in features.items()};y=torch.tensor(a['label'],dtype=torch.float32)
            return [( {k:v[i] for k,v in f.items()}, y[i]) for i in range(len(y))]
        loader=DataLoader(make(fr),batch_size=2,shuffle=False);monitor=DataLoader(make(mr),batch_size=2,shuffle=False)
        opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.0003 if name=='frozen_mlp' else .00003,weight_decay=1e-4)
        w=torch.tensor(1.,dtype=torch.float32)
        loss=api.train_accumulation_epoch(name,model,loader,opt,device=device,fit_pos_weight=w,accumulation_steps=1);metrics=api.evaluate_monitor(name,model,monitor,device=device,fit_pos_weight=w)
        need(math.isfinite(loss) and all(math.isfinite(v) for v in metrics.values()),'fusion_objective')
        if name!='frozen_mlp':
            # A zero gate must protect against a genuinely nonzero residual, not just initial zero weights.
            with torch.no_grad():
                last=[x for x in model.residual.modules() if isinstance(x,nn.Linear)][-1];last.bias.fill_(0.5)
            model.eval();batch={k:torch.as_tensor(v,dtype=torch.float32) for k,v in api._fusion_features(fr,name).items()}
            with torch.inference_mode():out=model(batch)
            invalid=batch['anchor_valid']==0
            need(torch.equal(out['effective'][invalid],torch.zeros_like(out['effective'][invalid])) and torch.equal(out['logits'][invalid],out['ehr_logits'][invalid]),'invalid_anchor_fallback')
            need(torch.any(out['effective'][~invalid]>0).item(),'valid_gate_disabled')
    print('P4E5B_SYNTHETIC_PRIMARY_FUSION: PASS',flush=True)

# CLI has no real-data mode. Local synthetic tests can reuse the pinned original modules.
def main():
    import importlib.util, types
    p=argparse.ArgumentParser(allow_abbrev=False);p.add_argument('--repo',required=True);p.add_argument('--source-export',required=True);p.add_argument('--tensor-source',required=True);p.add_argument('--self-test',action='store_true',required=True);a=p.parse_args()
    import zipfile
    repo=Path(a.repo).resolve(strict=True)
    with zipfile.ZipFile(a.source_export) as z:
        raw=z.read('readiness_aggregate.json');need(digest(raw)==READINESS_SHA,'readiness_pin');r=json.loads(raw)
        need(r['status']=='PASS' and r['training_authorized'] is False,'readiness_scope')
        need(set(z.namelist())==set(r['source_hashes'])|{'readiness_aggregate.json'} and len(z.namelist())==13,'source_archive_inventory')
        for rel,h in r['source_hashes'].items():need(digest(z.read(rel))==h and sha(repo/rel)==h,'source_pin')
    for rel,h in EXTRA_PINS.items():need(sha(repo/rel)==h,'extra_source_pin')
    need(sha(repo/'p5/protocol/p5-clean-v6-training-path-fixed.APPROVED.json')==APPROVED,'original_protocol_pin')
    need(sha(repo/'p5/protocol/examined_folds.v2.REVIEWED.json')=='74bec9eedf2ac1b6acf255cfd784be782bf8592436454348212248c19be7fc62','ledger_pin')
    need(sha(repo/'p5/generated/p5-clean-v4-pretraining-verified/sealed_evaluation/evaluation.complete.json')=='1e8d08d6305557d507e82508e4c9b5472c5e85aa59dc2b9a481cd1293397c045','sealed_pin')
    need(sha(a.tensor_source)=='b3de1d9a847b7120834bbef03b127710c2fd7df86f032651f625c472a1ff62bb','tensor_source_pin')
    # Base SafeTRCG implementation was absent from the export; record its present-day hash.
    base_source=repo/'src/models/trcg_fusion.py';base_hash=sha(base_source)
    sys.path.insert(0,str(repo))
    from p4.v2_pipeline import construct_seeded_model,configure_reproducibility,positive_weight,accumulated_binary_epoch,evaluate_binary,b1_ehr_collate,_ehr_observation_quality
    from p3.clean_pipeline import AlignmentProjectors,_alignment_loss,alignment_batch_plan
    from p3.datasets import EpochRandomSampler
    from src.models.trcg_encoders import EHRMortality
    from p5.modeling import build_primary_model
    from p5.production_execution import _fusion_features
    from p5.training import train_accumulation_epoch,evaluate_monitor
    spec=importlib.util.spec_from_file_location('p4e5_tensor_source',a.tensor_source);g=importlib.util.module_from_spec(spec);sys.modules[spec.name]=g;spec.loader.exec_module(g)
    api=types.SimpleNamespace(**{k:locals_v for k,locals_v in locals().copy().items() if k in ('construct_seeded_model','configure_reproducibility','positive_weight','accumulated_binary_epoch','evaluate_binary','b1_ehr_collate','_ehr_observation_quality','AlignmentProjectors','_alignment_loss','alignment_batch_plan','EpochRandomSampler','EHRMortality','build_primary_model','_fusion_features','train_accumulation_epoch','evaluate_monitor')})
    ehr,alignment,fr,mr=synthetic_core(api,g.pack_tensor,g.unpack_tensor);synthetic_fusion(api,ehr,alignment,fr,mr)
    # Check source/protected inputs again after synthetic tests.
    for rel,h in {**r['source_hashes'],**EXTRA_PINS}.items():need(sha(repo/rel)==h,'posttest_source_pin')
    need(sha(repo/'p5/protocol/p5-clean-v6-training-path-fixed.APPROVED.json')==APPROVED,'posttest_protocol_pin')
    need(sha(base_source)==base_hash,'posttest_fusion_base_pin')
    need(sha(repo/'p5/protocol/examined_folds.v2.REVIEWED.json')=='74bec9eedf2ac1b6acf255cfd784be782bf8592436454348212248c19be7fc62','posttest_ledger_pin')
    need(sha(repo/'p5/generated/p5-clean-v4-pretraining-verified/sealed_evaluation/evaluation.complete.json')=='1e8d08d6305557d507e82508e4c9b5472c5e85aa59dc2b9a481cd1293397c045','posttest_sealed_pin')
    print('P4E5B_SAFE_BASE_SOURCE_SHA256: '+base_hash,flush=True)
    print('P4E5B_SYNTHETIC_ONLY: PASS; NO CLINICAL EXECUTION',flush=True)

EXTRA_PINS = {'p3/clean_pipeline.py': '55c753e230ffd24a52832ffda3f8339432280ba5c3e68cf6a904f914f9cee4c7', 'p3/datasets.py': '80be6611be4062fce464d3db17d817966e43f20c8b1c959b3d92d9f647c5485c', 'p3/metrics.py': '254f775f28a22e7fde4cb244081e0157c320badc39b58e409784d35393b6e7b8', 'p5/modeling.py': 'e5111ebc80b952ae440a1df64edcfc72ecdf5915d5acb64690f4695388323705', 'p5/production_execution.py': '54e54181946049f4c630066ca10509245797cee7b3e6a7f558c24f6fa7696c32'}
if __name__=='__main__':
    try:main()
    except Exception as e:
        import traceback
        # Only synthetic data used. Never print arbitrary exception contents.
        f=traceback.extract_tb(e.__traceback__)[-1];print(f'P4E5B_STOPPED {type(e).__name__} {Path(f.filename).name}:{f.lineno} {f.name}',file=sys.stderr);sys.exit(1)
