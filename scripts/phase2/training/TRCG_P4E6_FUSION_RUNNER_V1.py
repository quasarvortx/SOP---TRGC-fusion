#!/usr/bin/env python3
"""Corrected fusion runner; Stage 1 checkpoints are immutable. Synthetic test mode
has no clinical data access. Real mode requires separate technical authorization.
No calibration, outer metrics, historical holdouts, raw scan or encoder fitting.
"""
from __future__ import annotations
import argparse, copy, hashlib, importlib.util, json, os, sys, tempfile, traceback, math
from pathlib import Path
from contextlib import closing
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from types import SimpleNamespace

STAGE1='6729e00e8c2d287fdb6c461fb8aa7c3c3c9b435cae3234c436569ec1e81606ca'
PILOT='0d307d2a4a49890e11b9ce0e5e30dfdb7cd1c0e978a95bcb0ca934d7cc2f42c5'
REMAINING='c9c8a4702a20cf6b3753e16edcc9ac321764144b887106d544dc36a1bd5152ba'
STAGE1_TEST='ef217d0a4027ad4c1aef93d6674d832d94e9334fde3ce6510caf3429b490ed74'
MODELS=('frozen_mlp','safe_trcg','p4_null_w','p4_a_w','p5_null_u','attention','medfuse_style')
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

# Exact class body from TRCG_PHASE2_TASK3_ATTENTION_V1.py; source SHA256 998be39d0834bf9fed1f729690abbf90f263c7281a97378837b13abe06a28d49
class AttentionFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.ehr = nn.Linear(128, 64)
        self.cxr = nn.Linear(512, 64)
        self.attn = nn.MultiheadAttention(64, 4, dropout=.2, batch_first=True)
        self.norm = nn.LayerNorm(64)
        self.drop = nn.Dropout(.2)
        self.head = nn.Linear(65, 1)
    def forward(self, batch):
        e, c, age = batch['ehr_at_48'], batch['cxr'], batch['cxr_age']
        if e.ndim != 2 or e.shape[1] != 128 or c.shape != (len(e),512) or age.numel()!=len(e):
            raise ValueError('Incorrect attention input shape')
        t = torch.stack((self.ehr(e), self.cxr(c)), dim=1)
        a, _ = self.attn(t,t,t,need_weights=False)
        z = self.norm(t + self.drop(a)).mean(dim=1)
        return {'logits': self.head(self.drop(torch.cat((z, age.reshape(-1,1)/48.),dim=1))).reshape(-1)}

# Exact class body from TRCG_PHASE2_TASK3_MEDFUSE_V1.py; source SHA256 f78f440ff5db4bf58841fe94b5b93372c191f2f8fa99995e51844fcf716c484f
class MedFuseStyle(nn.Module):
    """Paired-only frozen-encoder adaptation of Hayat et al. (2022)."""
    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(512,128)
        self.fusion = nn.LSTM(128,512,num_layers=1,batch_first=True,dropout=0.0)
        self.head = nn.Linear(512,1)
    def forward(self,batch):
        e,c=batch['ehr_at_48'],batch['cxr']
        if e.ndim!=2 or e.shape[1]!=128 or c.shape!=(len(e),512):
            raise ValueError('Incorrect MedFuse-style input shape')
        sequence=torch.stack((e,self.projection(c)),dim=1)
        _,(h,_)=self.fusion(sequence)
        return {'logits':self.head(h[-1]).reshape(-1)}

def import_fusion_api():
    from p5.modeling import build_primary_model
    from p5.production_execution import _fusion_features
    from p5.training import RoleTensorDataset, configure_reproducibility, train_accumulation_epoch, evaluate_monitor
    from p4.factorial_pipeline import binary_pos_weight, is_better
    from p3.datasets import EpochRandomSampler
    return SimpleNamespace(**locals())

def inventory(a,b,pf,s1):
    keys=set();out={}
    for x,n in ((a,1),(b,8)):
        need(x['artifact_type']=='TRCG_P4E5D_STAGE1_TRAINING_V1' and x['status']=='AUTHORIZED_SUBSET_COMPLETE' and x['completed_contexts']==n and len(x['runs'])==n and x['completed_training_stages']==2*n,'stage1_inventory')
        need(x['source_sha256']==STAGE1 and x['scientific_schedule_sha256']==s1.SCHEDULE and x['integration_preflight_sha256']==s1.PREFLIGHT,'stage1_provenance')
        need(all(x[k] is True for k in ('aggregate_only','frozen_cxr_reused','historical_holdout_episodes_not_read','no_calibration_outer_evaluation_fusion_training_or_raw_scan','original_p5_protected_pins_verified')),'stage1_scope')
        for r in x['runs']:
            key=(r['fold'],r['seed']);need(key not in keys,'duplicate_context');keys.add(key);out[key]=(r,x['environment'])
    need(keys==s1.GRID and (a['runs'][0]['fold'],a['runs'][0]['seed'])==(2,42),'stage1_grid')
    for r in pf['runs']:
        prior,_=out[r['fold'],r['seed']];need(prior['roles']==r['roles'],'stage1_roles')
        for name in ('ehr','alignment'):
            q=prior[name];need(1<=q['best_epoch']<=q['epochs_completed']<=50 and (q['epochs_completed']==50 or q['epochs_completed']-q['best_epoch']==8),'stage1_epochs')
    return out

def representation_hashes(fr,mr):
    return {role:{k:hashlib.sha256(np.ascontiguousarray(rep[k]).tobytes()).hexdigest() for k in ('ehr_at_48','ehr_at_cxr','cxr','anchor_valid','cxr_age','ehr_quality','cxr_prediction_entropy')} for role,rep in (('fit',fr),('monitor',mr))}

def verify_arrays(a):
    n=len(a['label']);need(n>0 and set(np.asarray(a['label']).tolist())=={0,1},'label_classes')
    for k,d in [('ehr_at_48',128),('ehr_at_cxr',128),('cxr',512),('ehr_quality',5)]:
        v=np.asarray(a[k]);need(v.shape==(n,d) and np.isfinite(v).all(),'representation_shape')
    for k in ('cxr_age','anchor_valid','cxr_prediction_entropy'):
        v=np.asarray(a[k]);need(v.shape==(n,) and np.isfinite(v).all(),'scalar_shape')
    need(np.isin(a['anchor_valid'],[0,1]).all() and not a['ehr_at_cxr'][a['anchor_valid']==0].any(),'invalid_anchor')
    need(np.all((a['cxr_age']>=0)&(a['cxr_age']<=48)) and np.all((a['cxr_prediction_entropy']>=0)&(a['cxr_prediction_entropy']<=1.000001)),'scalar_bounds')
    need(len(a['stay_id'])==n and len(set(a['stay_id']))==n and len(a['subject_id'])==n,'identity')

def build_model(api,name,seed,dep,device):
    api.configure_reproducibility(seed,device=device)
    if name=='attention':return AttentionFusion().to(device)
    if name=='medfuse_style':return MedFuseStyle().to(device)
    return api.build_primary_model(name,seed=seed,dependencies=copy.deepcopy(dep)).to(device)

def features(api,name,a):
    if name in ('attention','medfuse_style'):
        return {k:a[k] for k in ('ehr_at_48','cxr','cxr_age')}
    return api._fusion_features(a,name)

def train_fusion(s1,j,api,name,dep,fr,mr,device,seed,recipe,root,contract,interrupt_after=None):
    verify_arrays(fr);verify_arrays(mr);need(not set(fr['subject_id'])&set(mr['subject_id']) and not set(fr['stay_id'])&set(mr['stay_id']),'fit_monitor_overlap');need(contract['recipe']==recipe,'recipe_contract')
    model=build_model(api,name,seed,dep,device);existing=s1.finished(root,contract,model)
    if existing is not None:return model,existing
    # Preserve original initialization/epoch seeding conventions. Primary builders seed
    # before construction; original comparators seed once before construction.
    if name not in ('attention','medfuse_style'):api.configure_reproducibility(seed,device=device)
    def subhash(a):return canonical(sorted(set(str(x) for x in a['subject_id'])))
    fit_hash=subhash(fr)
    fd=api.RoleTensorDataset(features(api,name,fr),fr['label'],role='fit',subject_hash=fit_hash,preprocessing_fit_subject_hash=fit_hash)
    md=api.RoleTensorDataset(features(api,name,mr),mr['label'],role='monitor',subject_hash=subhash(mr),preprocessing_fit_subject_hash=fit_hash)
    sampler=api.EpochRandomSampler(fd,seed=seed);fl=DataLoader(fd,batch_size=recipe['batch_size'],sampler=sampler,num_workers=0);ml=DataLoader(md,batch_size=recipe['batch_size'],shuffle=False,num_workers=0)
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=recipe['learning_rate'],weight_decay=recipe['weight_decay']);pw=torch.tensor(api.binary_pos_weight(fd.labels),dtype=torch.float32,device=device)
    objective='frozen_mlp' if name in ('attention','medfuse_style') else name
    history,best,bad=s1.journal_start(j,root,contract,model,opt,None)
    for epoch in range(len(history)+1,recipe['epoch_limit']+1):
        if bad>=recipe['patience']:break
        sampler.set_epoch(epoch);loss=api.train_accumulation_epoch(objective,model,fl,opt,device=device,fit_pos_weight=pw,accumulation_steps=recipe.get('accumulation_steps',1));met={k:float(v) for k,v in api.evaluate_monitor(objective,model,ml,device=device,fit_pos_weight=pw).items()}
        need(math.isfinite(loss) and all(math.isfinite(v) for v in met.values()),'nonfinite_monitor')
        if best is None or api.is_better(met,best['ap'],best['auc']):best={'epoch':epoch,'ap':met['auprc'],'auc':met['auroc'],'state':s1.state_cpu(model)};bad=0
        else:bad+=1
        history.append({'epoch':epoch,'train_loss':float(loss),'monitor':met,'best_epoch':best['epoch'],'bad_epochs':bad});s1.journal_epoch(j,root,contract,epoch,model,opt,None,best,history)
        print(f'FUSION_EPOCH {name} {epoch} best={best["epoch"]}',file=sys.stderr,flush=True)
        if epoch==interrupt_after:return None,None
    return model,s1.finalize(root,contract,model,best,history)

def synthetic(s1,j,api,eapi,device,models=MODELS):
    torch.set_num_threads(1);rng=np.random.default_rng(571)
    def make(prefix,n):
        a={k:rng.normal(size=(n,d)).astype(np.float32) for k,d in [('ehr_at_48',128),('ehr_at_cxr',128),('cxr',512)]};a.update(ehr_quality=rng.random((n,5)).astype(np.float32),cxr_age=rng.uniform(0,48,n).astype(np.float32),anchor_valid=np.ones(n,np.float32),cxr_prediction_entropy=rng.random(n).astype(np.float32),label=np.arange(n)%2,stay_id=np.array([prefix+str(i) for i in range(n)]),subject_id=np.array([prefix+str(i) for i in range(n)]));a['anchor_valid'][0]=0;a['ehr_at_cxr'][0]=0;return a
    fr,mr=make('f',6),make('m',4);head=nn.Linear(128,1);cxr=nn.Linear(512,1);alignment=eapi.AlignmentProjectors();dep={'ehr_head_state':head.state_dict(),'cxr_head_state':cxr.state_dict(),'alignment_state':alignment.state_dict(),'ehr_head':head,'alignment':alignment,'clinical_dim':10,'quality_dim':10}
    rec={'epoch_limit':2,'patience':2,'batch_size':2,'learning_rate':.0003,'weight_decay':.0001,'accumulation_steps':1};checks={}
    with tempfile.TemporaryDirectory(prefix='p4e6-synthetic-') as d:
        for name in models:
            dev=torch.device('cpu') if name in ('attention','medfuse_style') else device
            contract={'synthetic':True,'model':name,'recipe':rec,'seed':42};r1=s1.ensure_dir(Path(d).resolve()/(name+'-full'));r2=s1.ensure_dir(Path(d).resolve()/(name+'-resume'))
            m1,c1=train_fusion(s1,j,api,name,dep,fr,mr,dev,42,rec,r1,contract)
            need(train_fusion(s1,j,api,name,dep,fr,mr,dev,42,rec,r2,contract,interrupt_after=1)==(None,None),'synthetic_interrupt')
            m2,c2=train_fusion(s1,j,api,name,dep,fr,mr,dev,42,rec,r2,contract);need(s1.same_state(m1.state_dict(),m2.state_dict()) and c1['history_sha256']==c2['history_sha256'],'fusion_resume_exact')
            _,c3=train_fusion(s1,j,api,name,dep,fr,mr,dev,42,rec,r2,contract);need(c3==c2,'fusion_reload')
            if name in ('safe_trcg','p4_null_w','p4_a_w','p5_null_u'):
                with torch.no_grad():[x for x in m2.residual.modules() if isinstance(x,nn.Linear)][-1].bias.fill_(.5)
                with torch.inference_mode():o=m2({k:torch.as_tensor(v,dtype=torch.float32,device=dev) for k,v in features(api,name,fr).items()})
                need(o['effective'][0].item()==0 and torch.equal(o['logits'][0],o['ehr_logits'][0]),'invalid_anchor_fallback')
            checks[name]=True
    return checks

def clinical_stage2(a,s1,repo,pins,schedule,preflight,core,g,old,j,api,fapi,device,keys,auth_sha,prior_runs):
    global STAGE
    TENSOR,CONTEXT,REPLAY,SCHEDULE,PREFLIGHT=s1.TENSOR,s1.CONTEXT,s1.REPLAY,s1.SCHEDULE,s1.PREFLIGHT;GRID=s1.GRID
    ensure_dir,writer_lock,environment,cxr_fields=s1.ensure_dir,s1.writer_lock,s1.environment,s1.cxr_fields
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
    stage1root=repo/'p4e1/generated/corrected-availability-v1/stage1-training-v1';need(stage1root.is_dir() and stage1root.resolve()==stage1root,'stage1_root');outroot=repo/'p4e1/generated/corrected-availability-v1/stage2-fusion-v1';ensure_dir(outroot)
    import shutil
    need(shutil.disk_usage(outroot).free>=4*(1<<30),'insufficient_private_disk')
    runs=[];contexts=[]
    with writer_lock(stage1root), writer_lock(outroot):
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
            contract={'scientific_schedule_sha256':SCHEDULE,'integration_preflight_sha256':PREFLIGHT,'runner_sha256':STAGE1,'fold':f,'seed':s,'binding':binding,'tensor_database_sha256':tr['fold_tensor_database_sha256'],'fit_monitor_cxr_sha256':{k:cr['roles'][k]['cxr_representation_sha256'] for k in ('fit','monitor')},'environment':prior_runs[f,s][1],'roles':['fit','monitor'],'original_protocol_sha256':schedule['parent_approved_file_sha256']}

            STAGE=f'completed_stage1_f{f}_s{s}';prior,env=prior_runs[f,s];need(environment(device)==env,'stage1_environment_changed')
            dest=stage1root/f'fold{f}'/f'seed{s}'

            from src.models.trcg_encoders import CXRMortality
            from p4.v2_artifacts import load_completed_checkpoint
            def completed_only(name,model,expected_contract):
                path=dest/name;need(path.is_dir() and path.resolve()==path,'checkpoint_directory');q=prior[name];pin(path/'best.pt',q['best_sha256']);need(canonical(expected_contract)==q['contract_sha256'],'stage1_contract_hash');need((path/'complete.json').is_file(),'stage1_complete_missing');m=s1.finished(path,expected_contract,model);need(m is not None and all(m[k]==q[k] for k in ('best_epoch','epochs_completed','best_sha256','contract_sha256')),'stage1_completion');pins[path/'best.pt']=q['best_sha256'];pins[path/'complete.json']=sha(path/'complete.json');pins[path/'CURRENT.json']=sha(path/'CURRENT.json');pins[path/read(path/'CURRENT.json')['file']]=read(path/'CURRENT.json')['sha256'];return model
            er=schedule['original_recipes_scalar_subset']['ehr_encoder'];ar=schedule['original_recipes_scalar_subset']['temporal_alignment']
            ehr=completed_only('ehr',api.EHRMortality(vocab).to(device),{**contract,'stage':'ehr','recipe':er});fr=core.representations(api,ehr,datasets['fit'],visuals['fit'],device);mr=core.representations(api,ehr,datasets['monitor'],visuals['monitor'],device)
            verify_arrays(fr);verify_arrays(mr);rh=representation_hashes(fr,mr)
            alignment=completed_only('alignment',api.AlignmentProjectors().to(device),{**contract,'stage':'alignment','recipe':ar,'ehr_best_sha256':prior['ehr']['best_sha256'],'representation_hashes':rh})
            # Strict hash equality above authenticates the independent-view EHR and CXR fields
            # against the alignment training contract; no relaxed replay tolerance.
            cxr=CXRMortality(None);load_completed_checkpoint(compat,component='cxr_encoder',model=cxr,supervised=True)
            dep={'ehr_head_state':s1.state_cpu(ehr.head),'cxr_head_state':s1.state_cpu(cxr.head),'alignment_state':s1.state_cpu(alignment),'ehr_head':copy.deepcopy(ehr.head).cpu(),'alignment':copy.deepcopy(alignment).cpu(),'clinical_dim':10,'quality_dim':10}
            del datasets,visuals,ds,visual,ehr,alignment,cxr;torch.cuda.empty_cache()
            # CPU is the original Task 3 comparator device. Primary heads use CUDA FP32.
            models={}
            for name in MODELS:
                STAGE=f'fusion_{name}_f{f}_s{s}';dev=torch.device('cpu') if name in ('attention','medfuse_style') else device;recipe=schedule['original_recipes_scalar_subset'][name]
                fc={'runner_sha256':sha(__file__),'stage1_runner_sha256':STAGE1,'scientific_schedule_sha256':SCHEDULE,'stage1_aggregate_sha256s':[PILOT,REMAINING],'fold':f,'seed':s,'model':name,'recipe':recipe,'environment':environment(dev),'stage1_ehr_sha256':prior['ehr']['best_sha256'],'stage1_alignment_sha256':prior['alignment']['best_sha256'],'cxr_checkpoint_sha256':cr['cxr_checkpoint_sha256'],'representation_hashes':rh,'roles':['fit','monitor']}
                model,mark=train_fusion(s1,j,fapi,name,dep,fr,mr,dev,s,recipe,ensure_dir(outroot/f'fold{f}'/f'seed{s}'/name),fc);models[name]={k:mark[k] for k in ('best_epoch','epochs_completed','best_sha256','contract_sha256')};del model
            for path,h in pins.items():pin(path,h)
            old.verify_protected(repo);need(require_context(rt).metadata==ctx.metadata,'original_context_changed');runs.append({'fold':f,'seed':s,'roles':roles,'stage1_representation_replay_exact':True,'models':models});contexts.append((rt,ctx.metadata));del fr,mr,dep;torch.cuda.empty_cache()
        for path,h in pins.items():pin(path,h)
        for rt,meta in contexts:need(require_context(rt).metadata==meta,'original_context_changed')
        old.verify_protected(repo)
    return {'status':'AUTHORIZED_FUSION_SUBSET_COMPLETE','artifact_type':'TRCG_P4E6_FUSION_TRAINING_V1','aggregate_only':True,'source_sha256':sha(__file__),'schedule_sha256':SCHEDULE,'pilot_sha256':PILOT,'remaining_sha256':REMAINING,'authorization_sha256':auth_sha,'completed_contexts':len(runs),'completed_training_stages':7*len(runs),'runs':runs,'original_p5_protected_pins_verified':True,'historical_holdout_episodes_not_read':True,'no_calibration_outer_evaluation_raw_scan_or_stage1_retraining':True,'limitations':['Local checkpoints are private; no patient-level exports. Replay exactness required before fitting; GPU reproducibility is not guaranteed in general.']}

def main():
    global STAGE
    p=argparse.ArgumentParser(allow_abbrev=False);m=p.add_mutually_exclusive_group(required=True);m.add_argument('--self-test',action='store_true');m.add_argument('--execute-fusion',action='store_true')
    for k in ('repo','stage1-source','schedule','integration-result','integration-source','core-source','tensor-source','source-export','task4-source','replay-preflight-source','pilot-result','remaining-result'):p.add_argument('--'+k,required=True)
    for k in ('tensor-result','context-result','replay-result','authorization','verification-result'):p.add_argument('--'+k)
    p.add_argument('--approve-local-fusion-training',action='store_true');p.add_argument('--fold',type=int);p.add_argument('--seed',type=int);a=p.parse_args()
    for k,v in vars(a).items():
        if isinstance(v,str):setattr(a,k,str(Path(v).resolve(strict=True)))
    pin(a.stage1_source,STAGE1);s1=load('_p4e6_stage1',a.stage1_source);pin(a.pilot_result,PILOT);pin(a.remaining_result,REMAINING);need(torch.cuda.is_available(),'cuda_required');device=torch.device('cuda:0')
    repo,pins,schedule,pf,core,g,old,j,eapi=s1.verified_inputs(a);pins.update({Path(a.stage1_source):STAGE1,Path(a.pilot_result):PILOT,Path(a.remaining_result):REMAINING});prior=inventory(read(a.pilot_result),read(a.remaining_result),pf,s1);api=import_fusion_api()
    if a.self_test:
        need(not a.approve_local_fusion_training and all(getattr(a,k) is None for k in ('tensor_result','context_result','replay_result','authorization','verification_result','fold','seed')),'synthetic_scope');STAGE='synthetic_fusion';checks=synthetic(s1,j,api,eapi,device)
        for f,h in pins.items():pin(f,h)
        old.verify_protected(repo);result={'status':'PASS','artifact_type':'TRCG_P4E6_FUSION_WINDOWS_VERIFICATION_V1','aggregate_only':True,'source_sha256':sha(__file__),'schedule_sha256':s1.SCHEDULE,'pilot_sha256':PILOT,'remaining_sha256':REMAINING,'checks':checks,'environment':s1.environment(device),'no_clinical_data_or_training':True,'original_p5_protected_pins_verified':True}
    else:
        need(a.approve_local_fusion_training and all(getattr(a,k) for k in ('tensor_result','context_result','replay_result','authorization','verification_result')),'execution_gate');auth=read(a.authorization);ver=read(a.verification_result)
        need(ver['status']=='PASS' and ver['artifact_type']=='TRCG_P4E6_FUSION_WINDOWS_VERIFICATION_V1' and ver['source_sha256']==sha(__file__) and ver['schedule_sha256']==s1.SCHEDULE and ver['pilot_sha256']==PILOT and ver['remaining_sha256']==REMAINING and ver['no_clinical_data_or_training'] and ver['original_p5_protected_pins_verified'] and ver['checks']==dict.fromkeys(MODELS,True),'verification_gate')
        now=s1.environment(device);need(all(now[k]==ver['environment'][k] for k in now if k!='torch_threads'),'verification_environment')
        expected={'artifact_type':'TRCG_P4E6_FUSION_AUTHORIZATION_V1','runner_sha256':sha(__file__),'scientific_schedule_sha256':s1.SCHEDULE,'pilot_sha256':PILOT,'remaining_sha256':REMAINING,'windows_verification_sha256':sha(a.verification_result),'fusion_training':True,'calibration':False,'outer_evaluation':False,'historical_holdout_access':False,'stage1_retraining':False,'raw_scan':False};need(set(auth)==set(expected)|{'authorized_contexts'} and all(auth[k]==v for k,v in expected.items()),'authorization_contract');ks=auth['authorized_contexts'];need(type(ks) is list and len(ks)>0 and all(type(x) is list and len(x)==2 and all(type(i) is int for i in x) for x in ks),'context_type');keys={tuple(x) for x in ks};need(len(keys)==len(ks) and keys<=s1.GRID,'authorized_contexts')
        if a.fold is not None or a.seed is not None:need((a.fold,a.seed) in keys,'context_scope');keys={(a.fold,a.seed)}
        result=clinical_stage2(a,s1,repo,pins,schedule,pf,core,g,old,j,eapi,api,device,keys,sha(a.authorization),prior)
    print(json.dumps(result,indent=2,sort_keys=True,allow_nan=False))
if __name__=='__main__':
    try:main()
    except Exception as e:
        print(json.dumps({'status':'STOPPED','stage':STAGE,'exception':type(e).__name__,'frames':[{'file':Path(f.filename).name,'function':f.name,'line':f.lineno} for f in traceback.extract_tb(e.__traceback__)[-6:]]}),file=sys.stderr,flush=True);sys.exit(1)
