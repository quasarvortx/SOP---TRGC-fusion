#!/usr/bin/env python3
"""Stage 1 integration draft: synthetic resume test and read-only fit/monitor binding.
No clinical model forward, training, checkpoint publication or CXR reuse. The
journal is tested only on synthetic inputs; the real execution driver is absent.
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, os, random, sys, tempfile, traceback
from pathlib import Path
from contextlib import closing
import numpy as np
import torch

CORE='307df0ae3d0c006f0310fe9eed6c3d909d8bec7c2691deaaf207e33458f8bcd0'
SAFE='9cfa039bb49049a93f30fee13a5fee51ed6b1c710198222379e28723c0345d8e'
SCHEDULE='9cbaf1e0deae41c12fbc0558ddcf2706d4527e6aa866b036a8c06ba741b2ded3'
TENSOR_SOURCE='b3de1d9a847b7120834bbef03b127710c2fd7df86f032651f625c472a1ff62bb'
TENSOR='2a369f5a8899fd05fc2a488a00c41bcec69a629082afa89f81d69c4bb609f8ff'
CONTEXT='b7c2c9e437079b64e82cc9b7b54c72c619e0470a517603ff88e94ec8cbc5dc2f'
REPLAY='92bd325e19218fb394099ba240bcaf7cf1e7d3d17252b8f72bdd2ae68c3f3c1a'
STAT='9d8e7d86620ca982e91662a9929e045e38fd9b121198223dc0e9156bf38fee5f'
PRIOR='1baadf838e58fe9a5ac586c384b11a94486f748240397f7641b6e715729e5c54'
STAGE='setup'

def need(ok,tag):
    if not ok: raise ValueError(tag)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def pin(p,h):
    p=Path(p);need(p.is_file() and not p.is_symlink() and sha(p)==h,'file_pin')
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def canonical(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def load(name,p):
    s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m

def rng_capture():
    return {'python':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all() if torch.cuda.is_available() and torch.cuda.is_initialized() else None}
def rng_restore(r):
    random.setstate(r['python']);np.random.set_state(r['numpy']);torch.set_rng_state(r['torch'])
    if r['cuda'] is not None:torch.cuda.set_rng_state_all(r['cuda'])

def write_snapshot(root,contract,epoch,model,optimizer,scaler,best,history):
    """Immutable epoch snapshots plus atomic CURRENT pointer. Tested synthetic-only.
    Interrupted pointer publication leaves the preceding committed epoch intact.
    Never overwrite an existing epoch or trust an unverified pickle.
    """
    root=Path(root);need(root.is_dir() and not root.is_symlink() and not (root/'complete.json').exists(),'snapshot_root')
    pointer=root/'CURRENT.json';prev=read(pointer) if pointer.exists() else None
    if prev is not None:
        need(prev['contract']==canonical(contract) and prev['epoch']==epoch-1,'snapshot_sequence');pin(root/prev['file'],prev['sha256'])
    else:need(epoch==1,'first_epoch')
    need(len(history)==epoch and best['epoch'] in range(1,epoch+1),'history_contract')
    name=f'epoch-{epoch:04d}.pt';p=root/name;tmp=root/(name+'.partial');ptmp=root/'CURRENT.partial'
    need(not any(x.exists() for x in (p,tmp,ptmp)),'snapshot_exists')
    state={'version':1,'contract':contract,'epoch':epoch,'model':model.state_dict(),'optimizer':optimizer.state_dict(),'scaler':None if scaler is None else scaler.state_dict(),'best':best,'history':history,'rng':rng_capture()}
    with tmp.open('xb') as f:torch.save(state,f);f.flush();os.fsync(f.fileno())
    # Link-free rename only within the same private root; callers enforce one writer.
    need(not p.exists(),'snapshot_exists');os.rename(tmp,p)
    rec={'contract':canonical(contract),'epoch':epoch,'file':name,'sha256':sha(p)}
    with ptmp.open('x',encoding='utf-8') as f:json.dump(rec,f,sort_keys=True);f.flush();os.fsync(f.fileno())
    os.replace(ptmp,pointer)
    return rec

def restore_snapshot(root,contract,model,optimizer,scaler):
    root=Path(root);need(not (root/'complete.json').exists(),'completed_immutable')
    r=read(root/'CURRENT.json');need(r['contract']==canonical(contract) and r['file']==f"epoch-{r['epoch']:04d}.pt" and r['epoch']>=1,'resume_contract')
    p=root/r['file'];pin(p,r['sha256'])
    # Trusted local checkpoint, only after content/contract verification. RNG state requires non-weights-only mode.
    s=torch.load(p,map_location='cpu',weights_only=False)
    need(s['version']==1 and s['contract']==contract and s['epoch']==r['epoch'] and len(s['history'])==s['epoch'] and 1<=s['best']['epoch']<=s['epoch'],'resume_payload')
    need((s['scaler'] is None)==(scaler is None),'resume_scaler')
    model.load_state_dict(s['model'],strict=True);optimizer.load_state_dict(s['optimizer'])
    if scaler is not None:scaler.load_state_dict(s['scaler'])
    rng_restore(s['rng']);return s

def reject(fn):
    try:fn()
    except (ValueError,FileNotFoundError):return
    raise AssertionError('expected rejection')

def self_test():
    # Exercise dropout, AdamW, Python/NumPy/Torch RNG and best/history restoration.
    def init():
        random.seed(42);np.random.seed(42);torch.manual_seed(42)
        m=torch.nn.Sequential(torch.nn.Linear(3,8),torch.nn.Dropout(.3),torch.nn.Linear(8,1));o=torch.optim.AdamW(m.parameters(),lr=.001);return m,o
    def epoch(m,o):
        o.zero_grad();x=torch.randn(4,3);y=m(x);loss=(y-random.random()-float(np.random.random())).square().mean();loss.backward();o.step();return float(loss.detach())
    contract={'synthetic':True,'fold':2,'seed':42,'stage':'test','recipe':'adamw'}
    m,o=init();h=[epoch(m,o) for _ in range(3)];final={k:v.clone() for k,v in m.state_dict().items()}
    with tempfile.TemporaryDirectory(prefix='p4e5c-synthetic-') as d:
        root=Path(d);m,o=init();loss=epoch(m,o);best={'epoch':1,'state':{k:v.clone() for k,v in m.state_dict().items()}};write_snapshot(root,contract,1,m,o,None,best,[loss])
        reject(lambda:restore_snapshot(root,{**contract,'seed':43},m,o,None))
        m,o=init();s=restore_snapshot(root,contract,m,o,None);need(s['history']==h[:1] and s['best']['epoch']==1,'resume_history')
        losses=s['history']+[epoch(m,o),epoch(m,o)];need(losses==h and all(torch.equal(v,final[k]) for k,v in m.state_dict().items()),'exact_resume')
        p=root/'epoch-0001.pt';p.write_bytes(p.read_bytes()+b'bad');reject(lambda:restore_snapshot(root,contract,m,o,None))
    # Test actual ordered CXR field extraction and rejection of misaligned rows.
    ids=[('s0','p0',0),('s1','p1',1)];z={'stay_id':np.array(['s0','s1']),'subject_id':np.array(['p0','p1']),'label':np.array([0,1]),'cxr':np.zeros((2,512),np.float32),'cxr_prediction_entropy':np.array([.1,.2],np.float32)}
    need(len(cxr_fields(z,ids))==2,'synthetic_cxr');reject(lambda:cxr_fields(z,ids[::-1]));z['cxr_prediction_entropy'][0]=np.nan;reject(lambda:cxr_fields(z,ids))
    print('P4E5C_SYNTHETIC_RESUME_AND_CXR_BINDING: PASS',file=sys.stderr,flush=True)

def cxr_fields(z,ids):
    n=len(ids);need(len(set(i[0] for i in ids))==n,'duplicate_stay')
    need(all(np.asarray(z[k]).shape==(n,) for k in ('stay_id','subject_id','label')) and np.isin(z['label'],[0,1]).all(),'cxr_identity_fields')
    need([(str(a),str(b),int(c)) for a,b,c in zip(z['stay_id'],z['subject_id'],z['label'])]==ids,'cxr_order')
    v=z['cxr'];e=z['cxr_prediction_entropy'];need(v.shape==(n,512) and e.shape==(n,) and v.dtype==e.dtype==np.float32 and np.isfinite(v).all() and np.isfinite(e).all() and ((e>=0)&(e<=1.000001)).all(),'cxr_payload')
    return {sid:(v[i].copy(),float(e[i])) for i,(sid,_,_) in enumerate(ids)}

def main():
    global STAGE
    p=argparse.ArgumentParser(allow_abbrev=False);p.add_argument('--self-test',action='store_true');p.add_argument('--approve-readonly-fit-monitor-binding',action='store_true')
    for name in ('repo','schedule','core-source','tensor-source','tensor-result','context-result','replay-result','task4-source','replay-preflight-source'):p.add_argument('--'+name)
    a=p.parse_args();self_test()
    if a.self_test:return
    need(a.approve_readonly_fit_monitor_binding,'read_only_gate');need(all(getattr(a,k) for k in ('repo','schedule','core_source','tensor_source','tensor_result','context_result','replay_result','task4_source','replay_preflight_source')),'required_arguments')
    repo=Path(a.repo).resolve(strict=True);sys.path.insert(0,str(repo));sys.dont_write_bytecode=True;os.chdir(repo)
    pins={Path(a.schedule):SCHEDULE,Path(a.core_source):CORE,Path(a.tensor_source):TENSOR_SOURCE,Path(a.tensor_result):TENSOR,Path(a.context_result):CONTEXT,Path(a.replay_result):REPLAY,Path(a.task4_source):STAT,Path(a.replay_preflight_source):PRIOR,repo/'src/models/trcg_fusion.py':SAFE}
    for f,h in pins.items():pin(f,h)
    schedule=read(a.schedule);need(schedule['executable'] is False and not any(schedule['authorization'].values()),'pending_only')
    prior=load('_stage1_prior',a.replay_preflight_source);core=load('_stage1_core',a.core_source);g=load('_stage1_tensor',a.tensor_source);old=load('_stage1_stats',a.task4_source)
    for k,h in {**prior.SOURCE_PINS,**schedule['reviewed_source_hashes'],**core.EXTRA_PINS}.items():pins[repo/k]=h
    for f,h in pins.items():pin(f,h)
    import pandas as pd
    from p5.production_runtime import build_authorized_runtime,require_context
    from p5.production_execution import _compat_context,_verify_upstream_wrapper,_completion_contract
    from p5.production_artifacts import verify_stage_completion
    from p4.v2_artifacts import stage_paths
    from p4.v2_protocol import canonical_hash
    from p4.v2_pipeline import b1_ehr_collate
    old.verify_protected(repo);manifest,ledger,ledger_sha,pf,sealed=old.official_preflight(repo,repo/'p1r/artifacts')
    t=read(a.tensor_result);c=read(a.context_result);r=read(a.replay_result)
    need(t['status']=='TENSORS_COMPLETE' and c['status']==r['status']=='PASS' and r['controls_pass'] and r['control_joint_exact_rows']==81 and r['outer_joint_exact_rows']==8832,'upstream_gate')
    tm={(x['fold'],x['seed']):x for x in t['runs']};cm={(x['fold'],x['seed']):x for x in c['runs']};rm={(x['fold'],x['seed']):x for x in r['runs']};keys={(f,s) for f in (2,3,4) for s in (42,43,44)};need(set(tm)==set(cm)==set(rm)==keys,'run_grid')
    source=pd.read_csv(pf.source_manifest_path,dtype={'stay_id':str,'subject_id':str});source=source.loc[source.split.eq('train')].reset_index(drop=True);need(len(source)==4908 and source.stay_id.is_unique and source.subject_id.nunique()==4406 and int(source.label.sum())==736,'population')
    root=repo/'p4e1/generated/corrected-availability-v1/ehr-tensors-v1';need(root.resolve().is_relative_to(repo/'p4e1') and not root.is_symlink() and read(root/'completion.json')==t,'tensor_root_binding')
    runs=[];contexts=[]
    for f,s in sorted(keys):
        STAGE=f'fit_monitor_f{f}_s{s}';tr,cr,rr=tm[f,s],cm[f,s],rm[f,s];db=root/f'fold{f}'/'tensors.sqlite3';pins[db]=tr['fold_tensor_database_sha256'];pin(db,pins[db]);need(not any(Path(str(db)+x).exists() for x in ('-wal','-shm','-journal')),'sqlite_sidecar')
        runroot=root/f'fold{f}'/f'seed{s}';pre=runroot/'ehr_preprocessor.json';pins[pre]=tr['preprocessor_file_sha256'];pin(pre,pins[pre]);need(read(runroot/'binding.json')==tr,'seed_binding');vocab=read(pre)['categorical_vocab'];need(isinstance(vocab,dict),'vocab_contract')
        rt=build_authorized_runtime(manifest,ledger,ledger_sha,preflight=pf,outer_fold=f,seed=s);ctx=require_context(rt);compat=_compat_context(ctx);pins[ctx.role_manifest_path]=tr['original_role_manifest_sha256'];pin(ctx.role_manifest_path,pins[ctx.role_manifest_path]);need(ctx.split_fingerprint==tr['original_split_fingerprint'],'original_split')
        frame=pd.read_csv(ctx.role_manifest_path,dtype={'stay_id':str,'subject_id':str});need(all(np.array_equal(frame[k].astype(str),source[k].astype(str)) for k in ('stay_id','subject_id','label','cxr_path')) and frame.groupby('subject_id').role.nunique().max()==1,'original_order_and_patient_isolation');need(canonical_hash(frame[['stay_id','subject_id','label','role','cxr_path']].astype(str).to_dict('records'))==tr['ordered_role_identity_sha256'],'ordered_role_binding')
        _verify_upstream_wrapper(rt,ctx,compat,'cxr_encoder');cp=stage_paths(compat,'cxr_encoder');need(cr['cxr_checkpoint_sha256']==rr['cxr_checkpoint_sha256'],'replay_checkpoint_binding')
        for path,h in ((cp.best,cr['cxr_checkpoint_sha256']),(cp.complete,cr['cxr_checkpoint_completion_sha256']),(cp.root/'p5.complete.json',cr['cxr_checkpoint_wrapper_sha256'])):pins[path]=h;pin(path,h)
        roles={};datasets={}
        with closing(g.open_db(db)) as conn:
            need(conn.execute('PRAGMA integrity_check').fetchone()==('ok',),'sqlite_integrity')
            for role in ('fit','monitor'):
                fr=frame.loc[frame.role.eq(role)];ids=[(str(x.stay_id),str(x.subject_id),int(x.label)) for x in fr.itertuples(index=False)];ds=core.CorrectedRoleDataset(conn,role,ids,g.unpack_tensor);datasets[role]=ds;expected=tr['roles'][role];valid=sum(x[-1] is not None for x in ds.rows);need(len(ds)==expected['stays'] and len(ds.subjects)==expected['subjects'] and int(ds.labels.sum())==expected['deaths'] and len(ds)-valid==expected['invalid_anchors'],'corrected_role_count')
                q=cr['roles'][role];replay=rr['roles'][role];need(q['explicit_p4_checkpoint_binding'] and replay['joint_exact_rows']==3 and replay['reference_representation_sha256']==q['cxr_representation_sha256'],'cxr_fit_monitor_provenance')
                path=rt.run_root/'representations'/f'{role}.npz';marker=path.with_suffix('.complete.json');pins[path]=q['cxr_representation_sha256'];pins[marker]=q['cxr_completion_sha256'];pin(path,pins[path]);pin(marker,pins[marker]);verify_stage_completion(marker,payload_paths={'cache':path},expected_contract=_completion_contract(rt,ctx,stage='representations',role=role))
                with np.load(path,allow_pickle=False) as z:visual=cxr_fields(z,ids)
                need(set(visual)=={x[0] for x in ds.rows},'visual_dataset_identity');need(len(b1_ehr_collate([ds[0],ds[-1]])[1])==2,'original_collate')
                roles[role]={'stays':len(ds),'subjects':len(ds.subjects),'deaths':int(ds.labels.sum()),'valid_anchors':valid,'verified_tensor_views':len(ds)+valid,'cxr_rows_verified':len(visual)}
            core.check_roles(datasets['fit'],datasets['monitor'])
        runs.append({'fold':f,'seed':s,'roles':roles,'corrected_split_fingerprint':tr['corrected_split_fingerprint'],'preprocessor_file_sha256':tr['preprocessor_file_sha256'],'cxr_checkpoint_sha256':cr['cxr_checkpoint_sha256']});contexts.append((rt,ctx.metadata));del datasets,ds,visual
        print(f'P4E5C_BINDING fold={f} seed={s} PASS',file=sys.stderr,flush=True)
    STAGE='final_integrity'
    for path,h in pins.items():pin(path,h)
    for rt,meta in contexts:need(require_context(rt).metadata==meta,'original_context_changed')
    old.verify_protected(repo)
    stays=sum(v['stays'] for x in runs for v in x['roles'].values());views=sum(v['verified_tensor_views'] for x in runs for v in x['roles'].values());need(stays==28275 and views==56139,'logical_role_count')
    print(json.dumps({'status':'PASS','artifact_type':'TRCG_P4E5C_STAGE1_INTEGRATION_PREFLIGHT_V1','aggregate_only':True,'source_sha256':sha(__file__),'pending_schedule_sha256':SCHEDULE,'safe_base_source_sha256':SAFE,'runs':runs,'logical_fit_monitor_stays':stays,'logical_fit_monitor_tensor_views':views,'cxr_rows_verified':stays,'no_clinical_training_inference_calibration_or_evaluation':True,'no_persistent_clinical_cache_writes':True,'historical_holdout_episodes_not_read':True,'original_p5_protected_pins_verified':True,'limitations':['Synthetic journal test only; journal not yet connected to production EHR or alignment loops. No real training driver in this draft.','Fit/monitor payloads and frozen CXR fields inspected only for binding; no model forward. Original context verification may hash other role files without using them for fitting.','Current CXR hashes and replay do not prove historical clinical availability.']},indent=2,sort_keys=True,allow_nan=False))

if __name__=='__main__':
    try:main()
    except Exception as e:
        print(json.dumps({'status':'STOPPED','stage':STAGE,'exception':type(e).__name__,'frames':[{'file':Path(f.filename).name,'function':f.name,'line':f.lineno} for f in traceback.extract_tb(e.__traceback__)[-5:]]}),file=sys.stderr);sys.exit(1)
