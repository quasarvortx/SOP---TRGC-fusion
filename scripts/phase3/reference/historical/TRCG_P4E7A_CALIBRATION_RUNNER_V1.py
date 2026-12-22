#!/usr/bin/env python3
"""Corrected P5 calibration-only runner. No training, outer inference or raw scans.
Only calibration-role tensor blobs and frozen CXR fields are decoded. Other role
manifest identifiers are used for isolation checks. All checkpoints remain read-only.
"""
from __future__ import annotations
import argparse,copy,hashlib,json,sys,traceback,os,sqlite3,tempfile,math
from pathlib import Path
from contextlib import closing
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset,DataLoader

STAGE='setup'
FILES={
    'stage1_source':('TRCG_P4E5D_STAGE1_RUNNER_V1.py','6729e00e8c2d287fdb6c461fb8aa7c3c3c9b435cae3234c436569ec1e81606ca'),
    'fusion_source':('TRCG_P4E6_FUSION_RUNNER_V1.py','82b499525db97ae3bfc7cfdc4b30ee5ebe230e8a312b5abf2d9923429322d8b3'),
    'schedule':('TRCG_P4E5_TRAINING_SCHEDULE_PENDING_V3.json','95be5423dc63e2472ae3fe36c3c2795574688844dad230a4628428ecda70f9be'),
    'integration_result':('task1_p4e5c_stage1_integration_preflight_v1.json','ae5dbaa115efc108f6d37bfcafeebf96528ae0517aede61856a28eb5ff442bbb'),
    'integration_source':('TRCG_P4E5C_STAGE1_INTEGRATION_DRAFT_V1.py','6ef40507ed0e295231abe5c96fa065922e8f4e13f253e75841f83435abdd1622'),
    'core_source':('TRCG_P4E5B_TRAINING_CORE_DRAFT_V1.py','307df0ae3d0c006f0310fe9eed6c3d909d8bec7c2691deaaf207e33458f8bcd0'),
    'tensor_source':('TRCG_P4E4B2B_EHR_TENSOR_GENERATOR_V1.py','b3de1d9a847b7120834bbef03b127710c2fd7df86f032651f625c472a1ff62bb'),
    'source_export':('TRCG_P4E5_TRAINING_SOURCE_REVIEW.zip','3919cf4ee66485967a411e69c2ef5363ea358c505ca5e38fcc1ddf57d1682b85'),
    'task4_source':('TRCG_PHASE2_TASK4_STATISTICS_CALIBRATION_V1.py','9d8e7d86620ca982e91662a9929e045e38fd9b121198223dc0e9156bf38fee5f'),
    'replay_preflight_source':('TRCG_PHASE2_TASK1_REPLAY_PREFLIGHT_V1.py','1baadf838e58fe9a5ac586c384b11a94486f748240397f7641b6e715729e5c54'),
    'pilot_result':('task1_p4e5d_stage1_pilot_f2_s42_v1.json','0d307d2a4a49890e11b9ce0e5e30dfdb7cd1c0e978a95bcb0ca934d7cc2f42c5'),
    'remaining_result':('task1_p4e5d_stage1_remaining_v1.json','c9c8a4702a20cf6b3753e16edcc9ac321764144b887106d544dc36a1bd5152ba'),
    'tensor_result':('task1_p4e4b2b_ehr_tensors_v1.json','2a369f5a8899fd05fc2a488a00c41bcec69a629082afa89f81d69c4bb609f8ff'),
    'context_result':('task1_p4e4b3_model_context_preflight_v1.json','b7c2c9e437079b64e82cc9b7b54c72c619e0470a517603ff88e94ec8cbc5dc2f'),
    'replay_result':('task1_p4e4b4_cxr_provenance_replay_v1.json','92bd325e19218fb394099ba240bcaf7cf1e7d3d17252b8f72bdd2ae68c3f3c1a'),
    'fusion_pilot':('task1_p4e6_fusion_pilot_f2_s42_v1.json','1372cbc4d11e653f54ef07e4bf4134b3a9a22e846e5bb73d4ad4bc4f3e8b5342'),
    'fusion_remaining':('task1_p4e6_fusion_remaining_v1.json','6d7d4c7158feabb463bdb2fb1b42739d41e520b80c4de76b8753a8966c4a8471'),
    'fusion_verification':('task1_p4e6_fusion_windows_verification_v1.json','f7d7e445ac5cc2ee22fb9e33c27843faede20a2d73add5ea1eb8467828bb3512'),
}
FIELDS=('times','values','categories','mask','delta')
ROLES=('calibration',)
MODELS=('ehr','cxr','frozen_mlp','safe_trcg','p4_null_w','p4_a_w','p5_null_u','attention','medfuse_style')

def need(ok,tag):
    if not ok:raise ValueError(tag)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def canonical(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def pin(p,h):need(Path(p).is_file() and not Path(p).is_symlink() and sha(p)==h,'file_pin')

# Exact corrected training tensor decoding/independent-view encoding, narrowed to calibration.
def digest(b):return hashlib.sha256(b).hexdigest()
def decode(blob,h,unpack):
    need(isinstance(blob,bytes) and digest(blob)==h,'tensor_digest')
    with np.load(io.BytesIO(blob),allow_pickle=False) as z:n=int(z['mask'].sum())
    need(n>0,'empty_nonnull_tensor')
    return unpack(blob,n)
from fractions import Fraction
import io
def exact_age(num,den):
    t=Fraction(int(num),int(den));need(0<=t<=172800,'age_bounds')
    return np.float32(float((Fraction(172800)-t)/3600))
class CalibrationDataset(Dataset):
    """Only the calibration role, ordered as in the authenticated source manifest.
    expected_identity: explicit ordered (stay, subject, binary label) tuples.
    Future production caller must authenticate database and role manifest first.
    """
    def __init__(self,connection,role,expected_identity,unpack):
        need(role in ROLES,'calibration_only');self.role=role;self.unpack=unpack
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

@torch.inference_mode()
def ehr_logits(api,model,ds):
    need(ds.role=='calibration','calibration_role');model.cpu().eval()
    loader=DataLoader(ds,batch_size=16,shuffle=False,collate_fn=api.b1_ehr_collate,num_workers=0)
    return np.concatenate([model(e).float().cpu().numpy().reshape(-1) for e,_,_ in loader])

@torch.inference_mode()
def fusion_logits(model,features):
    model.cpu().eval();n=len(next(iter(features.values())))
    need(n>0 and all(len(v)==n and np.isfinite(v).all() for v in features.values()),'feature_alignment')
    return np.concatenate([model({k:torch.as_tensor(v[i:i+128],dtype=torch.float32) for k,v in features.items()})['logits'].float().cpu().numpy().reshape(-1) for i in range(0,n,128)])

@torch.inference_mode()
def cxr_logits(head,arr):
    head.cpu().eval();x=torch.as_tensor(arr['cxr'],dtype=torch.float32)
    need(x.ndim==2 and x.shape[1]==512,'cxr_shape')
    logits=torch.cat([head(v).reshape(-1) for v in x.split(512)]).numpy().astype(float)
    p=torch.sigmoid(torch.as_tensor(logits,dtype=torch.float32)).clamp(1e-7,1.-1e-7)
    entropy=(-(p*p.log()+(1-p)*(1-p).log())/math.log(2)).numpy()
    error=float(np.max(np.abs(entropy-arr['cxr_prediction_entropy'])))
    need(error<=5e-5,'cxr_entropy_control') # original Task 3 entropy control, not replay relaxation
    return logits,error

def fit_one(fit,arr,logits,expected,forbidden,checkpoint,rolehash,split,config,code):
    need(len(logits)==len(arr['label']) and np.isfinite(logits).all(),'logit_contract')
    c=fit(logits,arr['label'],arr['subject_id'],arr['stay_id'],roles=np.full(len(logits),'calibration'),expected_calibration_subject_hash=expected,forbidden_subject_ids=forbidden,raw_checkpoint_sha256=checkpoint,role_manifest_sha256=rolehash,split_fingerprint=split,configuration_sha256=config,code_sha256=code)
    need(c.slope>0 and c.optimization['converged'] and np.isfinite(c.predict_proba(logits)).all(),'calibration_fit')
    return c.to_record()

def load_best(s1,path,q,model,required,pins):
    # Aggregate authenticates both the exact contract and exact best payload.
    need(path.is_dir() and path.resolve()==path and not list(path.glob('*.partial')),'checkpoint_path')
    m=read(path/'complete.json');c=m['contract'];need(m['status']=='COMPLETE' and canonical(c)==q['contract_sha256'] and all(m[k]==q[k] for k in ('contract_sha256','best_sha256','best_epoch','epochs_completed')),'checkpoint_completion')
    need(all(c.get(k)==v for k,v in required.items()),'checkpoint_dependency')
    p=path/'best.pt';pin(p,q['best_sha256']);payload=torch.load(p,map_location='cpu',weights_only=True)
    need(payload['contract_sha256']==q['contract_sha256'] and payload['best_epoch']==q['best_epoch'] and s1.finite_state(payload['state']),'best_payload')
    model.load_state_dict(payload['state'],strict=True);model.requires_grad_(False).eval();pins[p]=q['best_sha256'];pins[path/'complete.json']=sha(path/'complete.json')
    return c

def fusion_inventory(fusion,a,s1,prior):
    out={}
    for k,n in [('fusion_pilot',1),('fusion_remaining',8)]:
        z=read(getattr(a,k));need(z['artifact_type']=='TRCG_P4E6_FUSION_TRAINING_V1' and z['status']=='AUTHORIZED_FUSION_SUBSET_COMPLETE' and z['completed_contexts']==n and len(z['runs'])==n and z['completed_training_stages']==7*n,'fusion_inventory')
        need(z['source_sha256']==FILES['fusion_source'][1] and z['schedule_sha256']==s1.SCHEDULE and z['pilot_sha256']==fusion.PILOT and z['remaining_sha256']==fusion.REMAINING,'fusion_binding')
        need(all(z[k] is True for k in ('aggregate_only','historical_holdout_episodes_not_read','no_calibration_outer_evaluation_raw_scan_or_stage1_retraining','original_p5_protected_pins_verified')),'fusion_scope')
        for r in z['runs']:
            key=(r['fold'],r['seed']);need(key not in out and r['roles']==prior[key][0]['roles'] and r['stage1_representation_replay_exact'] and set(r['models'])==set(fusion.MODELS),'fusion_run_binding')
            for m in r['models'].values():need(1<=m['best_epoch']<=m['epochs_completed']<=30 and (m['epochs_completed']==30 or m['epochs_completed']-m['best_epoch']==6),'fusion_epochs')
            out[key]=r
    need(set(out)==s1.GRID,'fusion_grid');return out

def synthetic(api,core,g,fusion,fapi,fit,ordered_string_hash,device,models=True):
    torch.set_num_threads(1);torch.manual_seed(610);rng=np.random.default_rng(610)
    def event(i,n):
        t=np.arange(1,n+1,dtype=np.float32);x=np.zeros((n,17),np.float32);m=x.copy();x[:,8]=i+np.arange(n);m[:,8]=1
        return dict(times=t,normalized_time=t/np.float32(48),values=x,mask=m,delta=np.zeros_like(x),categories=np.zeros((n,17),np.int64))
    ids=[];visual={};head=nn.Linear(512,1).eval()
    with closing(sqlite3.connect(':memory:')) as c:
        c.execute(core.SCHEMA)
        for i in range(12):
            sid=f's{i}';sub=f'p{i//2}';y=i%2;valid=int(i!=0);fb,fh=g.pack_tensor(event(i,2),2);ab,ah=g.pack_tensor(event(i,1),1) if valid else (None,None)
            c.execute('INSERT INTO tensors VALUES(?,?,?,?,?,?,?,?,?,?,?,?)',(i,sid,sub,'calibration',y,'432000000001','10000000',valid,fb,fh,ab,ah));ids.append((sid,sub,y));v=rng.normal(size=512).astype(np.float32)
            with torch.inference_mode():p=torch.sigmoid(head(torch.tensor(v))).clamp(1e-7,1.-1e-7);e=float((-(p*p.log()+(1-p)*(1-p).log())/math.log(2)).item())
            visual[sid]=(v,e)
        ds=CalibrationDataset(c,'calibration',ids,g.unpack_tensor)
        try:CalibrationDataset(c,'outer_evaluation',ids,g.unpack_tensor)
        except ValueError:pass
        else:raise AssertionError('outer_role_accepted')
    ehr=api.EHRMortality({}).to(device).requires_grad_(False).eval();arr=representations(api,ehr,ds,visual,device);fusion.verify_arrays(arr)
    need(not arr['ehr_at_cxr'][0].any() and arr['anchor_valid'].sum()==11,'synthetic_anchor')
    logs={'ehr':ehr_logits(api,ehr,ds),'cxr':cxr_logits(head,arr)[0]}
    if models:
        al=api.AlignmentProjectors();dep={'ehr_head_state':ehr.head.state_dict(),'cxr_head_state':head.state_dict(),'alignment_state':al.state_dict(),'ehr_head':ehr.head,'alignment':al,'clinical_dim':10,'quality_dim':10}
        for name in fusion.MODELS:
            m=fusion.build_model(fapi,name,42,dep,torch.device('cpu'));logs[name]=fusion_logits(m,fusion.features(fapi,name,arr))
    h=ordered_string_hash(arr['subject_id']);args=(h,{'forbidden'},'a'*64,'b'*64,'c'*64,'d'*64,'e'*64)
    for x in logs.values():
        r=fit_one(fit,arr,x,*args);need(r['metadata']['record_count']==12 and r['metadata']['subject_count']==6,'synthetic_cal_count')
    try:fit_one(fit,arr,logs['ehr'],h,{'p0'},*args[2:])
    except ValueError:pass
    else:raise AssertionError('calibration_overlap_accepted')
    return {'calibration_role_guard':True,'invalid_anchor_bypass':True,'frozen_forward':True,'subject_overlap_rejected':True,'positive_platt_fits':len(logs),'cxr_entropy_control':True}


def clinical(a,s1,fusion,repo,pins,schedule,preflight,core,g,old,j,api,fapi,prior,trained,device,fit,ordered_string_hash):
    global STAGE
    import pandas as pd
    from p5.production_runtime import build_authorized_runtime,require_context
    from p5.production_execution import _compat_context,_verify_upstream_wrapper,_completion_contract
    from p5.production_artifacts import verify_stage_completion
    from p4.v2_artifacts import stage_paths,load_completed_checkpoint
    from p4.v2_protocol import canonical_hash
    from src.models.trcg_encoders import CXRMortality
    from p5.hashing import verify_record_seal
    old.verify_protected(repo);manifest,ledger,ledger_sha,pf,_=old.official_preflight(repo,repo/'p1r/artifacts')
    t,c,r=map(read,(a.tensor_result,a.context_result,a.replay_result));need(t['status']=='TENSORS_COMPLETE' and c['status']==r['status']=='PASS' and r['outer_joint_exact_rows']==8832,'upstream_gate')
    tm,cm,rm,pm=({(x['fold'],x['seed']):x for x in z['runs']} for z in (t,c,r,preflight));need(set(tm)==set(cm)==set(rm)==set(pm)==s1.GRID,'grid')
    source=pd.read_csv(pf.source_manifest_path,dtype={'stay_id':str,'subject_id':str});source=source.loc[source.split.eq('train')].reset_index(drop=True);need(len(source)==4908 and source.stay_id.is_unique and source.subject_id.nunique()==4406 and int(source.label.sum())==736,'population')
    base=repo/'p4e1/generated/corrected-availability-v1';root=base/'ehr-tensors-v1';need(root.resolve()==root and read(root/'completion.json')==t,'tensor_root_binding');pins[root/'completion.json']=sha(root/'completion.json')
    stage1root=base/'stage1-training-v1';fusionroot=base/'stage2-fusion-v1';need(all(x.is_dir() and x.resolve()==x for x in (stage1root,fusionroot)),'training_root')
    out=s1.ensure_dir(base/'stage3-calibration-v1');runs=[];contexts=[]
    with s1.writer_lock(stage1root),s1.writer_lock(fusionroot),s1.writer_lock(out):
        for f,s in sorted(s1.GRID):
            STAGE=f'calibration_f{f}_s{s}';tr,cr,rr=tm[f,s],cm[f,s],rm[f,s];p1,env=prior[f,s];p2=trained[f,s]
            db=root/f'fold{f}'/'tensors.sqlite3';pins[db]=tr['fold_tensor_database_sha256'];pin(db,pins[db]);need(not any(Path(str(db)+x).exists() for x in ('-wal','-shm','-journal')),'sqlite_sidecar')
            rr0=root/f'fold{f}'/f'seed{s}';pre=rr0/'ehr_preprocessor.json';pins[pre]=tr['preprocessor_file_sha256'];pin(pre,pins[pre]);need(read(rr0/'binding.json')==tr,'seed_binding');pins[rr0/'binding.json']=sha(rr0/'binding.json');vocab=read(pre)['categorical_vocab']
            rt=build_authorized_runtime(manifest,ledger,ledger_sha,preflight=pf,outer_fold=f,seed=s);ctx=require_context(rt);compat=_compat_context(ctx);pins[ctx.role_manifest_path]=tr['original_role_manifest_sha256'];pin(ctx.role_manifest_path,pins[ctx.role_manifest_path]);need(ctx.split_fingerprint==tr['original_split_fingerprint'],'original_split')
            frame=pd.read_csv(ctx.role_manifest_path,dtype={'stay_id':str,'subject_id':str});need(all(np.array_equal(frame[k].astype(str),source[k].astype(str)) for k in ('stay_id','subject_id','label','cxr_path')) and frame.groupby('subject_id').role.nunique().max()==1,'original_identity');need(canonical_hash(frame[['stay_id','subject_id','label','role','cxr_path']].astype(str).to_dict('records'))==tr['ordered_role_identity_sha256'],'role_hash')
            role='calibration';fr=frame.loc[frame.role.eq(role)];ids=[(str(x.stay_id),str(x.subject_id),int(x.label)) for x in fr.itertuples(index=False)];forbidden=set(frame.loc[~frame.role.eq(role),'subject_id'].astype(str));expected=ctx.metadata['role_subject_hashes'][role];need(ordered_string_hash(fr.subject_id)==expected and not forbidden&set(fr.subject_id),'calibration_isolation')
            with closing(g.open_db(db)) as conn:
                ds=CalibrationDataset(conn,role,ids,g.unpack_tensor)
            valid=sum(x[-1] is not None for x in ds.rows);counts=tr['roles'][role];need(len(ds)==counts['stays']==785 and len(ds.subjects)==counts['subjects'] and int(ds.labels.sum())==counts['deaths'] and len(ds)-valid==counts['invalid_anchors'],'calibration_inventory')
            _verify_upstream_wrapper(rt,ctx,compat,'cxr_encoder');cp=stage_paths(compat,'cxr_encoder');need(cr['cxr_checkpoint_sha256']==rr['cxr_checkpoint_sha256'],'cxr_checkpoint_binding')
            for path,h in ((cp.best,cr['cxr_checkpoint_sha256']),(cp.complete,cr['cxr_checkpoint_completion_sha256']),(cp.root/'p5.complete.json',cr['cxr_checkpoint_wrapper_sha256'])):pins[path]=h;pin(path,h)
            q=cr['roles'][role];replay=rr['roles'][role];need(q['explicit_p4_checkpoint_binding'] and replay['joint_exact_rows']==3 and replay['reference_representation_sha256']==q['cxr_representation_sha256'],'cxr_calibration_binding')
            path=rt.run_root/'representations'/f'{role}.npz';marker=path.with_suffix('.complete.json');pins[path]=q['cxr_representation_sha256'];pins[marker]=q['cxr_completion_sha256'];pin(path,pins[path]);pin(marker,pins[marker]);verify_stage_completion(marker,payload_paths={'cache':path},expected_contract=_completion_contract(rt,ctx,stage='representations',role=role))
            with np.load(path,allow_pickle=False) as z:visual=j.cxr_fields(z,ids)
            contract={'scientific_schedule_sha256':s1.SCHEDULE,'integration_preflight_sha256':s1.PREFLIGHT,'runner_sha256':fusion.STAGE1,'fold':f,'seed':s,'binding':pm[f,s],'tensor_database_sha256':tr['fold_tensor_database_sha256'],'fit_monitor_cxr_sha256':{k:cr['roles'][k]['cxr_representation_sha256'] for k in ('fit','monitor')},'environment':env,'roles':['fit','monitor'],'original_protocol_sha256':schedule['parent_approved_file_sha256']}
            dest=stage1root/f'fold{f}'/f'seed{s}';ehr=api.EHRMortality(vocab).to(device);al=api.AlignmentProjectors();cxr=CXRMortality(None)
            load_best(s1,dest/'ehr',p1['ehr'],ehr,{**contract,'stage':'ehr','recipe':schedule['original_recipes_scalar_subset']['ehr_encoder']},pins)
            ac=load_best(s1,dest/'alignment',p1['alignment'],al,{**contract,'stage':'alignment','recipe':schedule['original_recipes_scalar_subset']['temporal_alignment'],'ehr_best_sha256':p1['ehr']['best_sha256']},pins);rh=ac['representation_hashes'];need(set(rh)=={'fit','monitor'},'training_representation_contract')
            load_completed_checkpoint(compat,component='cxr_encoder',model=cxr,supervised=True);cxr.requires_grad_(False).eval();arr=representations(api,ehr,ds,visual,device);fusion.verify_arrays(arr)
            need([(str(x),str(y),int(z)) for x,y,z in zip(arr['stay_id'],arr['subject_id'],arr['label'])]==ids,'representation_order')
            logits={'ehr':ehr_logits(api,ehr,ds)};logits['cxr'],error=cxr_logits(cxr.head,arr)
            dep={'ehr_head_state':s1.state_cpu(ehr.head),'cxr_head_state':s1.state_cpu(cxr.head),'alignment_state':s1.state_cpu(al),'ehr_head':copy.deepcopy(ehr.head).cpu(),'alignment':copy.deepcopy(al).cpu(),'clinical_dim':10,'quality_dim':10};checkpoint={'ehr':p1['ehr']['best_sha256'],'cxr':cr['cxr_checkpoint_sha256']}
            for name in fusion.MODELS:
                m=fusion.build_model(fapi,name,s,dep,torch.device('cpu'));q=p2['models'][name];required={'runner_sha256':FILES['fusion_source'][1],'stage1_runner_sha256':fusion.STAGE1,'scientific_schedule_sha256':s1.SCHEDULE,'stage1_aggregate_sha256s':[fusion.PILOT,fusion.REMAINING],'fold':f,'seed':s,'model':name,'recipe':schedule['original_recipes_scalar_subset'][name],'stage1_ehr_sha256':p1['ehr']['best_sha256'],'stage1_alignment_sha256':p1['alignment']['best_sha256'],'cxr_checkpoint_sha256':cr['cxr_checkpoint_sha256'],'representation_hashes':rh,'roles':['fit','monitor']}
                load_best(s1,fusionroot/f'fold{f}'/f'seed{s}'/name,q,m,required,pins);logits[name]=fusion_logits(m,fusion.features(fapi,name,arr));checkpoint[name]=q['best_sha256'];del m
            for p,h in pins.items():pin(p,h)
            old.verify_protected(repo);records={}
            for name in MODELS:
                rec=fit_one(fit,arr,logits[name],expected,forbidden,checkpoint[name],tr['original_role_manifest_sha256'],tr['corrected_split_fingerprint'],s1.SCHEDULE,sha(__file__));verify_record_seal(rec,label='corrected_platt');records[name]=rec
            bind={'fold':f,'seed':s,'calibration_rows':len(ds),'subjects':len(ds.subjects),'deaths':int(ds.labels.sum()),'valid_anchors':valid,'corrected_split_fingerprint':tr['corrected_split_fingerprint'],'tensor_database_sha256':tr['fold_tensor_database_sha256'],'calibration_cxr_sha256':cr['roles'][role]['cxr_representation_sha256'],'cxr_entropy_max_abs_error':error,'runner_sha256':sha(__file__),'schedule_sha256':s1.SCHEDULE,'calibrators':records}
            from p5.hashing import seal_record
            bind=seal_record(bind);dest=s1.ensure_dir(out/f'fold{f}'/f'seed{s}')/'calibrators.json'
            if dest.exists():need(not dest.is_symlink() and read(dest)==bind,'existing_calibrator_mismatch')
            else:s1.json_write(dest,bind)
            pins[dest]=sha(dest);runs.append({'fold':f,'seed':s,'stays':len(ds),'subjects':len(ds.subjects),'deaths':int(ds.labels.sum()),'valid_anchors':valid,'calibrator_bundle_sha256':pins[dest],'models':{k:{'slope':v['slope'],'intercept':v['intercept'],'seal_sha256':v['seal_sha256'],'raw_checkpoint_sha256':v['metadata']['raw_checkpoint_sha256']} for k,v in records.items()},'cxr_entropy_max_abs_error':error});contexts.append((rt,ctx.metadata));print(f'P4E7A_CALIBRATION_COMPLETE fold={f} seed={s} fits=9',file=sys.stderr,flush=True);del arr,ds,visual,logits,ehr,al,cxr,dep;torch.cuda.empty_cache()
        for p,h in pins.items():pin(p,h)
        for rt,meta in contexts:need(require_context(rt).metadata==meta,'original_context_changed')
        old.verify_protected(repo)
    return {'status':'CALIBRATION_COMPLETE','artifact_type':'TRCG_P4E7A_CALIBRATION_V1','aggregate_only':True,'source_sha256':sha(__file__),'schedule_sha256':s1.SCHEDULE,'fusion_pilot_sha256':FILES['fusion_pilot'][1],'fusion_remaining_sha256':FILES['fusion_remaining'][1],'authorization_sha256':sha(a.authorization),'verification_sha256':sha(a.verification),'completed_contexts':len(runs),'completed_calibration_fits':9*len(runs),'logical_calibration_stays':sum(x['stays'] for x in runs),'runs':runs,'original_p5_protected_pins_verified':True,'no_outer_payload_access_or_evaluation':True,'historical_holdout_episodes_not_read':True,'no_training_or_raw_scan':True,'limitations':['Outer role manifest identity and labels may be read for isolation; no outer tensors, embeddings or prediction payloads decoded by calibration runner. Original context validation may hash other role files.','CXR current reproducibility does not establish historical clinical availability.','No new model weights trained; late fusion has no independently fitted calibrator.']}


def main():
    global STAGE
    p=argparse.ArgumentParser(allow_abbrev=False);mode=p.add_mutually_exclusive_group(required=True);mode.add_argument('--self-test',action='store_true');mode.add_argument('--execute-calibration',action='store_true');p.add_argument('--repo',required=True);p.add_argument('--inputs',required=True);p.add_argument('--verification');p.add_argument('--authorization');p.add_argument('--approve-local-calibration',action='store_true');a=p.parse_args()
    for k,(f,h) in FILES.items():
        path=Path(a.inputs).resolve(strict=True)/f;pin(path,h);setattr(a,k,str(path))
    import importlib.util
    spec=importlib.util.spec_from_file_location('_p4e7a_stage1',a.stage1_source);s1=importlib.util.module_from_spec(spec);sys.modules[spec.name]=s1;spec.loader.exec_module(s1)
    fusion=s1.load('_p4e7a_fusion',a.fusion_source);repo,pins,schedule,pf,core,g,old,j,api=s1.verified_inputs(a);pins.update({Path(getattr(a,k)):h for k,(_,h) in FILES.items()});prior=fusion.inventory(read(a.pilot_result),read(a.remaining_result),pf,s1);trained=fusion_inventory(fusion,a,s1,prior);fapi=fusion.import_fusion_api()
    from p5.calibration import fit_positive_slope_platt
    from p5.hashing import ordered_string_hash
    need(torch.cuda.is_available(),'cuda_required');device=torch.device('cuda:0')
    if a.self_test:
        need(not a.approve_local_calibration and a.authorization is None and a.verification is None,'synthetic_scope');STAGE='synthetic_calibration';checks=synthetic(api,core,g,fusion,fapi,fit_positive_slope_platt,ordered_string_hash,device);need(checks['positive_platt_fits']==9,'synthetic_model_count');old.verify_protected(repo)
        result={'status':'PASS','artifact_type':'TRCG_P4E7A_WINDOWS_VERIFICATION_V1','source_sha256':sha(__file__),'input_pins_sha256':canonical(FILES),'checks':checks,'environment':s1.environment(device),'no_clinical_data_or_training':True,'original_p5_protected_pins_verified':True}
    else:
        need(a.approve_local_calibration and a.authorization and a.verification,'authorization_gate');v=read(a.verification);auth=read(a.authorization)
        need(v['status']=='PASS' and v['artifact_type']=='TRCG_P4E7A_WINDOWS_VERIFICATION_V1' and v['source_sha256']==sha(__file__) and v['input_pins_sha256']==canonical(FILES) and v['checks']=={'calibration_role_guard':True,'invalid_anchor_bypass':True,'frozen_forward':True,'subject_overlap_rejected':True,'positive_platt_fits':9,'cxr_entropy_control':True} and v['no_clinical_data_or_training'] and v['original_p5_protected_pins_verified'],'verification_gate')
        now=s1.environment(device);need(all(now[k]==v['environment'][k] for k in now if k!='torch_threads'),'environment_changed')
        expected={'artifact_type':'TRCG_P4E7A_CALIBRATION_AUTHORIZATION_V1','runner_sha256':sha(__file__),'verification_sha256':sha(a.verification),'scientific_schedule_sha256':s1.SCHEDULE,'fusion_pilot_sha256':FILES['fusion_pilot'][1],'fusion_remaining_sha256':FILES['fusion_remaining'][1],'calibration':True,'training':False,'outer_evaluation':False,'historical_holdout_access':False,'raw_scan':False}
        need(auth==expected,'authorization_contract');pins[Path(a.authorization)]=sha(a.authorization);pins[Path(a.verification)]=sha(a.verification);result=clinical(a,s1,fusion,repo,pins,schedule,pf,core,g,old,j,api,fapi,prior,trained,device,fit_positive_slope_platt,ordered_string_hash)
    for path,h in pins.items():pin(path,h)
    print(json.dumps(result,indent=2,sort_keys=True,allow_nan=False))

if __name__=='__main__':
    try:main()
    except Exception as e:
        print(json.dumps({'status':'STOPPED','stage':STAGE,'exception':type(e).__name__,'frames':[{'file':Path(f.filename).name,'function':f.name,'line':f.lineno} for f in traceback.extract_tb(e.__traceback__)[-6:]]}),file=sys.stderr,flush=True);sys.exit(1)
