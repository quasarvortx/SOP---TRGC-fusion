#!/usr/bin/env python3
"""Read-only frozen CXR replay. No new fitting, calibration, clinical outputs or cache writes.
Controls: three deterministic rows in each explicitly bound role. Only if all controls
match exactly, replay every original P5 outer role row. No authorization of reuse.
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, math, os, sys, traceback, warnings
from pathlib import Path
import numpy as np
import torch

CONTEXT_RESULT='b7c2c9e437079b64e82cc9b7b54c72c619e0470a517603ff88e94ec8cbc5dc2f'
CONTEXT_SOURCE='c0f62aab4ef7078581eb309b759bf0e85ae9769aa21c6d9fffd42eb1df615ce2'
TENSOR_RESULT='2a369f5a8899fd05fc2a488a00c41bcec69a629082afa89f81d69c4bb609f8ff'
STAT='9d8e7d86620ca982e91662a9929e045e38fd9b121198223dc0e9156bf38fee5f'
PRIOR='1baadf838e58fe9a5ac586c384b11a94486f748240397f7641b6e715729e5c54'
POLICY='d509c1e4068c246520fd173f925b135afa70717ed93f0625c50f70a68e38a604'
ROLES=('fit','monitor','calibration','outer_evaluation')
STAGE='setup'

def need(ok,reason):
    if not ok: raise RuntimeError(reason)

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''): h.update(b)
    return h.hexdigest()

def verify(path,digest):
    p=Path(path); need(p.is_file() and not p.is_symlink() and sha(p)==digest,'pin_mismatch')

def read(path): return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m

@torch.inference_mode()
def forward_visual(model, image, device):
    need(not model.training and image.shape==(3,224,224),'model_or_image_contract')
    # Same batch=1 and AMP boundary as p4.v2_pipeline.extract_representation_arrays.
    images=torch.stack([image]).to(device)
    with torch.amp.autocast('cuda',enabled=device.type=='cuda',dtype=torch.float16):
        visual=model.encoder(images)
    logits=model.head(visual.float()).reshape(-1)
    p=torch.sigmoid(logits).clamp(1e-7,1.-1e-7)
    entropy=-(p*p.log()+(1.-p)*(1.-p).log())/math.log(2.)
    v=visual.float().cpu().numpy()[0]; e=entropy.float().cpu().numpy()[0]
    need(v.shape==(512,) and np.isfinite(v).all() and np.isfinite(e) and 0<=e<=1.000001,'visual_contract')
    return v,e

def blank():
    return dict(rows=0,exact_embedding_rows=0,exact_entropy_rows=0,joint_exact_rows=0,max_embedding_abs_error=0.,max_entropy_abs_error=0.)

def compare(out,v,e,refv,refe):
    need(v.shape==refv.shape==(512,) and np.isfinite(v).all() and np.isfinite(refv).all() and np.isfinite(e) and np.isfinite(refe),'comparison_contract')
    ve=bool(np.array_equal(v,refv));ee=bool(e==refe)
    out['rows']+=1;out['exact_embedding_rows']+=ve;out['exact_entropy_rows']+=ee;out['joint_exact_rows']+=ve and ee
    out['max_embedding_abs_error']=max(out['max_embedding_abs_error'],float(np.max(np.abs(v.astype(np.float64)-refv.astype(np.float64)))))
    out['max_entropy_abs_error']=max(out['max_entropy_abs_error'],abs(float(e)-float(refe)))

def controls(n):
    need(n>=3,'control_population');return (0,n//2,n-1)

def self_test():
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__();self.encoder=torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d((1,1)),torch.nn.Flatten(),torch.nn.Linear(3,512));self.head=torch.nn.Linear(512,1)
    torch.manual_seed(42);m=Model().eval();img=torch.zeros(3,224,224);v,e=forward_visual(m,img,torch.device('cpu'));v2,e2=forward_visual(m,img,torch.device('cpu'))
    d=blank();compare(d,v,e,v2,e2);need(d['joint_exact_rows']==1,'self_test_exact');v2=v2.copy();v2[0]+=1.;compare(d,v,e,v2,e2);need(d['rows']==2 and d['exact_embedding_rows']==1 and d['exact_entropy_rows']==2 and d['joint_exact_rows']==1 and d['max_embedding_abs_error']>0,'self_test_mismatch');need(controls(785)==(0,392,784),'self_test_controls')
    print('P4E4B4_SYNTHETIC_REPLAY: PASS',file=sys.stderr,flush=True)

def identity(a,b):
    for k in ('stay_id','subject_id','label'):
        need(np.array_equal(np.asarray(a[k]).astype(str),np.asarray(b[k]).astype(str)),'ordered_identity')

def main():
    global STAGE
    p=argparse.ArgumentParser(allow_abbrev=False);p.add_argument('--repo');p.add_argument('--self-test',action='store_true');p.add_argument('--approve-readonly-frozen-cxr-replay',action='store_true')
    for name in ('context-result','context-source','tensor-result','task4-source','replay-preflight-source'):p.add_argument('--'+name)
    a=p.parse_args();self_test()
    if a.self_test:return
    need(a.approve_readonly_frozen_cxr_replay,'explicit_readonly_approval_required')
    need(all(getattr(a,k) for k in ('repo','context_result','context_source','tensor_result','task4_source','replay_preflight_source')),'required_inputs')
    repo=Path(a.repo).resolve(strict=True);sys.path.insert(0,str(repo));os.chdir(repo);sys.dont_write_bytecode=True
    pins={Path(a.context_result):CONTEXT_RESULT,Path(a.context_source):CONTEXT_SOURCE,Path(a.tensor_result):TENSOR_RESULT,Path(a.task4_source):STAT,Path(a.replay_preflight_source):PRIOR}
    for f,h in pins.items():verify(f,h)
    prior=load('_p4e4b4_prior',a.replay_preflight_source);old=load('_p4e4b4_stat',a.task4_source);pins.update({repo/k:v for k,v in prior.SOURCE_PINS.items()})
    for f,h in pins.items():verify(f,h)
    need(torch.cuda.is_available(),'cuda_required');device=torch.device('cuda:0');need(torch.get_autocast_dtype('cuda')==torch.float16,'amp_dtype')
    import pandas as pd
    import torchvision
    from p4.v2_pipeline import B1ImageDataset,configure_reproducibility
    from p4.v2_artifacts import stage_paths,load_completed_checkpoint
    from p5.production_execution import _compat_context,_completion_contract,_verify_upstream_wrapper
    from p5.production_runtime import build_authorized_runtime,require_context
    from p5.production_artifacts import verify_stage_completion
    from src.models.trcg_encoders import CXRMortality
    old.verify_protected(repo);manifest,ledger,ledger_sha,pf,sealed=old.official_preflight(repo,repo/'p1r/artifacts')
    result=read(a.context_result);tensor=read(a.tensor_result)
    need(result['status']=='PASS' and result['tensor_result_sha256']==TENSOR_RESULT and result['policy_sha256']==POLICY and result['source_sha256']==CONTEXT_SOURCE,'upstream_gate')
    need(tensor['status']=='TENSORS_COMPLETE' and tensor['policy_sha256']==POLICY,'tensor_gate')
    keys={(f,s) for f in old.FOLDS for s in old.SEEDS};rm={(r['fold'],r['seed']):r for r in result['runs']};tm={(r['fold'],r['seed']):r for r in tensor['runs']};need(set(rm)==set(tm)==keys and len(result['runs'])==len(tensor['runs'])==9,'grid')
    source=pd.read_csv(pf.source_manifest_path,dtype={'stay_id':str,'subject_id':str});source=source.loc[source.split.eq('train')].reset_index(drop=True);need(len(source)==4908 and source.stay_id.is_unique and source.subject_id.nunique()==4406 and int(source.label.sum())==736,'population')
    candidate_pins={};contexts={};image_pins={};runout={}
    # Authenticate all checkpoint and cache paths before executing any clinical forward.
    for fold,seed in sorted(keys):
        STAGE=f'authenticate_f{fold}_s{seed}';r=rm[fold,seed];t=tm[fold,seed];rt=build_authorized_runtime(manifest,ledger,ledger_sha,preflight=pf,outer_fold=fold,seed=seed);ctx=require_context(rt);compat=_compat_context(ctx)
        frame=pd.read_csv(ctx.role_manifest_path,dtype={'stay_id':str,'subject_id':str});identity(frame,source);need(np.array_equal(frame.cxr_path.astype(str),source.cxr_path.astype(str)) and frame.groupby('subject_id').role.nunique().max()==1,'role_image_binding')
        verify(ctx.role_manifest_path,t['original_role_manifest_sha256']);candidate_pins[ctx.role_manifest_path]=t['original_role_manifest_sha256'];need(ctx.split_fingerprint==t['original_split_fingerprint'],'split_binding')
        _verify_upstream_wrapper(rt,ctx,compat,'cxr_encoder');cp=stage_paths(compat,'cxr_encoder')
        for path,h in ((cp.best,r['cxr_checkpoint_sha256']),(cp.complete,r['cxr_checkpoint_completion_sha256']),(cp.root/'p5.complete.json',r['cxr_checkpoint_wrapper_sha256'])):verify(path,h);candidate_pins[path]=h
        for role in ROLES:
            rec=r['roles'][role];need(rec['explicit_p4_checkpoint_binding']==(role!='outer_evaluation') and rec['stays']==t['roles'][role]['stays'],'role_gate')
            path=rt.run_root/'representations'/f'{role}.npz';marker=path.with_suffix('.complete.json');verify(path,rec['cxr_representation_sha256']);verify(marker,rec['cxr_completion_sha256']);candidate_pins[path]=rec['cxr_representation_sha256'];candidate_pins[marker]=rec['cxr_completion_sha256']
            verify_stage_completion(marker,payload_paths={'cache':path},expected_contract=_completion_contract(rt,ctx,stage='representations',role=role))
            b1=ctx.cache_paths[role];h=ctx.metadata['cache_sha256'][role];verify(b1,h);candidate_pins[b1]=h
        contexts[fold,seed]=(rt,ctx,compat,frame,ctx.metadata);runout[fold,seed]={'fold':fold,'seed':seed,'cxr_checkpoint_sha256':r['cxr_checkpoint_sha256'],'roles':{}}
    def run_role(key,role,model,full):
        global STAGE
        fold,seed=key;STAGE=f'replay_f{fold}_s{seed}_{role}';rt,ctx,compat,frame,_=contexts[key];fr=frame.loc[frame.role.eq(role)].reset_index(drop=True);n=len(fr);need(n==rm[key]['roles'][role]['stays'],'role_count')
        with np.load(ctx.cache_paths[role],allow_pickle=False) as z:
            data={k:z[k].copy() for k in ('stay_id','subject_id','label','cxr_path')};identity(data,fr);need(np.array_equal(data['cxr_path'].astype(str),fr.cxr_path.astype(str)),'b1_path')
        path=rt.run_root/'representations'/f'{role}.npz'
        with np.load(path,allow_pickle=False) as z:
            identity(z,fr);v=z['cxr'].copy();e=z['cxr_prediction_entropy'].copy()
        need(v.shape==(n,512) and e.shape==(n,) and v.dtype==e.dtype==np.float32,'reference_contract')
        ds=B1ImageDataset(data,augment=False);out=blank();chain=hashlib.sha256()
        for i in (range(n) if full else controls(n)):
            image_path=Path(data['cxr_path'][i]);h=sha(image_path);need(image_pins.setdefault(image_path,h)==h,'image_bytes_changed_between_runs')
            img,label,sid=ds[i];need(str(sid)==str(data['stay_id'][i]) and float(label)==float(data['label'][i]),'dataset_order');need(sha(image_path)==h,'image_bytes_changed_during_read');chain.update(bytes.fromhex(h))
            rv,re=forward_visual(model,img,device);compare(out,rv,re,v[i],e[i])
            if full and out['rows']%200==0:print(f'P4E4B4_OUTER fold={fold} seed={seed} rows={out["rows"]}/{n}',file=sys.stderr,flush=True)
        out['present_day_image_digest_chain']=chain.hexdigest();out['reference_representation_sha256']=rm[key]['roles'][role]['cxr_representation_sha256'];out['mode']='full' if full else 'three_controls';runout[key]['roles'][role]=out
        print(f'P4E4B4_ROLE fold={fold} seed={seed} role={role} exact={out["joint_exact_rows"]}/{out["rows"]}',file=sys.stderr,flush=True)
        return out['joint_exact_rows']==out['rows']
    def get_model(key):
        fold,seed=key;rt,ctx,compat,_,_=contexts[key];configure_reproducibility(seed,device=device);m=CXRMortality(None);load_completed_checkpoint(compat,component='cxr_encoder',model=m,supervised=True);return m.requires_grad_(False).to(device).eval()
    ok=True
    for key in sorted(keys):
        m=get_model(key)
        for role in ROLES[:3]:ok=run_role(key,role,m,False) and ok
        del m
    controls_pass=ok
    if controls_pass:
        for key in sorted(keys):
            m=get_model(key);ok=run_role(key,'outer_evaluation',m,True) and ok;del m
    STAGE='final_integrity'
    for f,h in {**pins,**candidate_pins}.items():verify(f,h)
    for rt,ctx,compat,frame,meta in contexts.values():need(require_context(rt).metadata==meta,'original_context_changed')
    old.verify_protected(repo)
    runs=list(runout.values());ctrl=[v for r in runs for k,v in r['roles'].items() if k!='outer_evaluation'];outer=[v for r in runs for k,v in r['roles'].items() if k=='outer_evaluation'];nctrl=sum(x['rows'] for x in ctrl);nout=sum(x['rows'] for x in outer);need(nctrl==81 and nout==(8832 if controls_pass else 0),'replay_count')
    print(json.dumps({'status':'PASS' if ok and nout==8832 else 'REPLAY_MISMATCH','artifact_type':'TRCG_P4E4B4_CXR_PROVENANCE_REPLAY_V1','aggregate_only':True,'source_sha256':sha(Path(__file__).resolve()),'context_result_sha256':CONTEXT_RESULT,'tensor_result_sha256':TENSOR_RESULT,'policy_sha256':POLICY,'control_rows':nctrl,'control_joint_exact_rows':sum(x['joint_exact_rows'] for x in ctrl),'outer_rows':nout,'outer_joint_exact_rows':sum(x['joint_exact_rows'] for x in outer),'controls_pass':controls_pass,'runs':runs,'environment':{'torch':str(torch.__version__),'torchvision':str(torchvision.__version__),'cuda':str(torch.version.cuda),'device':torch.cuda.get_device_name(device),'amp_dtype':'float16','batch_size':1},'original_p5_protected_pins_verified':True,'historical_holdout_episodes_not_read':True,'no_training_calibration_performance_evaluation_or_cache_writes':True,'cxr_reuse_not_authorized':True,'limitations':['Frozen CXR encoder replay of current images; exact equality supports present-day reproducibility, not historical image-byte or clinical availability proof.','Control roles sampled only; all nine outer roles replayed only if all controls exactly match.','No mortality metrics calculated and no predictions or representations exported.','Original image age is not modified; corrected exact acquisition age integration is separate.']},indent=2,sort_keys=True,allow_nan=False))

if __name__=='__main__':
    warnings.filterwarnings('ignore')
    try:main()
    except Exception as e:
        print(json.dumps({'status':'STOPPED','stage':STAGE,'exception':type(e).__name__,'frames':[{'file':Path(f.filename).name,'function':f.name,'line':f.lineno} for f in traceback.extract_tb(e.__traceback__)[-5:]]}),file=sys.stderr);sys.exit(1)
