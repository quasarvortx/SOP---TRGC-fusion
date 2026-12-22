#!/usr/bin/env python3
"""P11E Arm A, EHR-only fit/monitor training. Original training and journal functions.
No reference writes, raw events, CXR, calibration, outer inference or holdout access.
Preflight requires actual local CUDA synthetic resume checks and pinned sources.
"""
from __future__ import annotations
import argparse, hashlib, json, os, shutil, sys, tempfile, traceback, zipfile
from pathlib import Path
from contextlib import closing
from collections import Counter
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
AGG='81eb20fdd81dae5ca9b79581ef37461fb1d016c3cef18a861742fac7bc6b1306'
ORIGINAL_AGG='2a369f5a8899fd05fc2a488a00c41bcec69a629082afa89f81d69c4bb609f8ff'
REFERENCE_RUNS_SHA='4160ee6745909dc951a2a8d8fc223067f4614835262cd0c3d41a738d19cbbb31'
PINS={
'TRCG_P4E5D_STAGE1_RUNNER_V1.py':'6729e00e8c2d287fdb6c461fb8aa7c3c3c9b435cae3234c436569ec1e81606ca',
'TRCG_P4E5B_TRAINING_CORE_DRAFT_V1.py':'307df0ae3d0c006f0310fe9eed6c3d909d8bec7c2691deaaf207e33458f8bcd0',
'TRCG_P4E5C_STAGE1_INTEGRATION_DRAFT_V1.py':'6ef40507ed0e295231abe5c96fa065922e8f4e13f253e75841f83435abdd1622',
'TRCG_P4E4B2B_EHR_TENSOR_GENERATOR_V1.py':'b3de1d9a847b7120834bbef03b127710c2fd7df86f032651f625c472a1ff62bb',
'TRCG_P4E5_TRAINING_SCHEDULE_PENDING_V3.json':'95be5423dc63e2472ae3fe36c3c2795574688844dad230a4628428ecda70f9be',
'TRCG_AVAILABILITY_REPLAY_SOURCE.zip':'65914d0805daf2cc6191aef3a676b976b8a4f5b123c7dde4089a302bc83a3c7d',
}
OLD={2:'a450cec60a1cb35de7200f451f4eebf60d566407fba6922dc710d5438bf78fac',3:'607eb9c8895b3f2abab006672407c2aea9793a23fa07621adb9c960ecc56c2aa',4:'b6073d0e23fe9aa07217bc658cbfcaa70ce4833ce4b7c9affb7747a79f62ee17'}
FOLDS=(2,3,4); SEEDS=(42,43,44)
STAGE='setup'

def need(ok,tag):
    if not ok: raise RuntimeError(tag)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def canonical(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def pin(p,h):
    p=Path(p);need(p.is_file() and not p.is_symlink() and p.resolve()==p.absolute() and sha(p)==h,'PIN_MISMATCH');return p
def seal(pins):
    for p,h in pins.items():pin(p,h)

def reference_inventory(source,ref,pins):
    # The exported result was byte-pinned historically; the original training
    # runner compared local completion by parsed equality, not by export bytes.
    # All run records used here are independently pinned from the V3.1 audit.
    inventory=source/'reference_runs.json'
    pin(inventory,REFERENCE_RUNS_SHA);pins[inventory]=REFERENCE_RUNS_SHA
    expected=read(inventory)
    need(expected['original_export_sha256']==ORIGINAL_AGG,'REFERENCE_EXPORT_BINDING')
    grid={(f,s) for f in FOLDS for s in SEEDS}
    def index(rows):
        need(isinstance(rows,list) and len(rows)==len(grid),'REFERENCE_GRID')
        result={(r['fold'],r['seed']):r for r in rows}
        need(set(result)==grid,'REFERENCE_GRID');return result
    orig=index(expected['runs'])
    completion=ref/'completion.json'
    need(completion.is_file() and not completion.is_symlink() and completion.resolve()==completion.absolute(),'REFERENCE_COMPLETION_PATH')
    local_digest=sha(completion);local=read(completion)
    need(local.get('status')=='TENSORS_COMPLETE' and local.get('artifact_type')=='TRCG_P4E4B2B_EHR_TENSORS_V1' and local.get('aggregate_only') is True,'REFERENCE_COMPLETION_STATUS')
    need(local.get('source_sha256')==PINS['TRCG_P4E4B2B_EHR_TENSOR_GENERATOR_V1.py'] and local.get('database_sha256')==expected['episode_database_sha256'],'REFERENCE_COMPLETION_SOURCE')
    need(index(local['runs'])==orig,'REFERENCE_RUN_CONTENT_MISMATCH')
    need(local.get('physical_verified_tensor_views')==29235 and local.get('logical_tensor_views')==87705 and local.get('logical_invalid_anchor_bypasses')==639,'REFERENCE_COMPLETION_COUNTS')
    caches=local['fold_caches'];need(set(caches)=={str(f) for f in FOLDS},'REFERENCE_CACHE_GRID')
    for f in FOLDS:
        need(caches[str(f)]['database_sha256']==OLD[f] and caches[str(f)]['verified_payloads']==9745,'REFERENCE_CACHE_BINDING')
        for seed in SEEDS:
            r=orig[f,seed];need(r['fold_tensor_database_sha256']==OLD[f],'REFERENCE_DATABASE_BINDING')
            marker=ref/f'fold{f}'/f'seed{seed}'/'binding.json'
            need(marker.is_file() and not marker.is_symlink() and marker.resolve()==marker.absolute(),'REFERENCE_SEED_BINDING_PATH')
            digest=sha(marker);need(read(marker)==r,'REFERENCE_SEED_BINDING_CONTENT');pin(marker,digest);pins[marker]=digest
    pin(completion,local_digest);pins[completion]=local_digest
    print('P11E_ARM_A_REFERENCE_CONTENT_PASS contexts=9',flush=True)
    return orig
def write_once(p,x):
    if p.exists():need(read(p)==x,'AGGREGATE_EXISTS_DIFFERENT');return
    tmp=p.with_name(p.name+'.partial')
    with tmp.open('x',encoding='utf-8') as f:json.dump(x,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    os.rename(tmp,p)
def load_modules(source):
    import importlib.util
    def load(n,file):
        s=importlib.util.spec_from_file_location(n,source/file);m=importlib.util.module_from_spec(s);sys.modules[n]=m;s.loader.exec_module(m);return m
    return [load('_p11e_a_'+name,f) for name,f in [('runner','TRCG_P4E5D_STAGE1_RUNNER_V1.py'),('core','TRCG_P4E5B_TRAINING_CORE_DRAFT_V1.py'),('journal','TRCG_P4E5C_STAGE1_INTEGRATION_DRAFT_V1.py'),('tensor','TRCG_P4E4B2B_EHR_TENSOR_GENERATOR_V1.py')]]

def synthetic_ehr(api,runner,core,j,g,device):
    import sqlite3
    ids={r:[] for r in ('fit','monitor')}
    with closing(sqlite3.connect(':memory:')) as c:
        c.execute(core.SCHEMA)
        for i,role in enumerate(['fit']*6+['monitor']*4):
            n=2+i%3;t=np.arange(1,n+1,dtype=np.float32);v=np.zeros((n,17),np.float32);m=v.copy();v[:,8]=i+np.arange(n);m[:,8]=1
            b,h=g.pack_tensor(dict(times=t,normalized_time=t/np.float32(48),values=v,categories=np.zeros_like(v,dtype=np.int64),mask=m,delta=np.zeros_like(v)),n)
            sid,sub,y=f's{i}',f'p{i}',i%2;ids[role].append((sid,sub,y));valid=int(i not in (0,6))
            c.execute('INSERT INTO tensors VALUES(?,?,?,?,?,?,?,?,?,?,?,?)',(i,sid,sub,role,y,'3600','1',valid,b,h,b if valid else None,h if valid else None))
        fit=core.CorrectedRoleDataset(c,'fit',ids['fit'],g.unpack_tensor);mon=core.CorrectedRoleDataset(c,'monitor',ids['monitor'],g.unpack_tensor)
        need(fit.rows[0][-1] is None and mon.rows[0][-1] is None,'SYNTHETIC_ANCHOR')
        try:core.CorrectedRoleDataset(c,'fit',ids['fit'][::-1],g.unpack_tensor)
        except ValueError:pass
        else:raise RuntimeError('SYNTHETIC_IDENTITY_REJECTION')
    er=dict(epoch_limit=2,patience=2,batch_size=2,accumulation_steps=2,learning_rate=.0003,weight_decay=.0001,amp_on_cuda=True)
    ct={'synthetic':True,'stage':'ehr','seed':42,'recipe':er}
    with tempfile.TemporaryDirectory(prefix='p11e_a_ehr_') as td:
        a=runner.ensure_dir(Path(td).resolve()/'full');b=runner.ensure_dir(Path(td).resolve()/'resume')
        m1,r1=runner.train_ehr(api,core,j,fit,mon,{},device,42,er,a,ct)
        need(runner.train_ehr(api,core,j,fit,mon,{},device,42,er,b,ct,interrupt_after=1)==(None,None),'SYNTHETIC_INTERRUPT')
        m2,r2=runner.train_ehr(api,core,j,fit,mon,{},device,42,er,b,ct)
        need(runner.same_state(m1.state_dict(),m2.state_dict()) and r1['history_sha256']==r2['history_sha256'] and r1['best_epoch']==r2['best_epoch'],'SYNTHETIC_RESUME')
        sa=torch.load(a/runner.committed(a,ct)['file'],map_location='cpu',weights_only=False);sb=torch.load(b/runner.committed(b,ct)['file'],map_location='cpu',weights_only=False)
        need(all(runner.same_tree(sa[k],sb[k]) for k in ('model','optimizer','scaler','best','history','rng')),'SYNTHETIC_JOURNAL')
        _,r3=runner.train_ehr(api,core,j,fit,mon,{},device,42,er,b,ct);need(r3==r2,'SYNTHETIC_RELOAD')
        need(len(list(b.glob('epoch-*.pt')))==1,'SYNTHETIC_PRUNING')
        p=b/'best.pt';p.write_bytes(p.read_bytes()+b'corrupt')
        try:runner.train_ehr(api,core,j,fit,mon,{},device,42,er,b,ct)
        except ValueError:pass
        else:raise RuntimeError('SYNTHETIC_CORRUPTION')
    return {'resume_exact':True,'optimizer_scaler_rng_exact':True,'completed_reload':True,'corruption_rejected':True,'ordered_identity_rejected':True,'invalid_anchor_verified':True,'journal_pruning_verified':True}

def inputs(args):
    global STAGE
    repo=args.repo.resolve(strict=True);source=args.source.resolve(strict=True);results=args.results.resolve(strict=True)
    pins={source/n:h for n,h in PINS.items()};pins[results/'p11e_arm_a_dev_tensors_aggregate_v1.json']=AGG;seal(pins)
    schedule=read(source/'TRCG_P4E5_TRAINING_SCHEDULE_PENDING_V3.json');need(schedule['status']=='PENDING' and not schedule['executable'] and not any(schedule['authorization'].values()),'REFERENCE_SCHEDULE_STATUS')
    # Historical schedule supplies recipes only; it is not a new clinical authorization.
    recipe=schedule['original_recipes_scalar_subset']['ehr_encoder'];runner,core,j,g=load_modules(source)
    for n,h in {**schedule['reviewed_source_hashes'],**core.EXTRA_PINS}.items():pins[repo/n]=h
    # Pin all additional source files from the authenticated replay archive.
    with zipfile.ZipFile(source/'TRCG_AVAILABILITY_REPLAY_SOURCE.zip') as z:
        for n in z.namelist():
            rel=n.replace('\\','/');h=hashlib.sha256(z.read(n)).hexdigest();p=repo/rel
            need(p not in pins or pins[p]==h,'SOURCE_PIN_CONFLICT');pins[p]=h
    seal(pins);sys.path.insert(0,str(repo));sys.dont_write_bytecode=True;os.chdir(repo);api=runner.import_api()
    agg=read(results/'p11e_arm_a_dev_tensors_aggregate_v1.json');need(agg['status']=='COMPLETE' and agg['training'] is False and agg['logical_seed_contexts']==9 and agg['physical_view_slots']==29448,'ARM_A_GATE')
    runs={x['fold']:x for x in agg['runs']};need(set(runs)==set(FOLDS),'FOLD_GRID')
    ref=repo/'p4e1/generated/corrected-availability-v1/ehr-tensors-v1';root=repo/'phase3_p11e_arm_a_v1/private_work'
    STAGE='reference_completion_content';orig=reference_inventory(source,ref,pins)
    STAGE='corrected_and_reference_database_pins'
    for f in FOLDS:
        r=runs[f];base=root/f'fold{f}';pins[base/'tensors.sqlite3']=r['database_sha256'];pins[base/'PRIVATE_fit.json']=r['fit_file_sha256'];pins[ref/f'fold{f}'/'tensors.sqlite3']=OLD[f]
        for s in SEEDS:
            q=orig[f,s];need(q['fold_tensor_database_sha256']==OLD[f],'REFERENCE_DATABASE_BINDING');p=ref/f'fold{f}'/f'seed{s}'/'ehr_preprocessor.json';pins[p]=q['preprocessor_file_sha256']
    seal(pins)
    return repo,results,pins,recipe,runner,core,j,g,api,agg,runs,orig,root,ref

def fold_data(f,state,full):
    repo,results,pins,recipe,runner,core,j,g,api,agg,runs,orig,root,ref=state
    base=root/f'fold{f}';r=runs[f];need(read(base/'completion.json')==r,'FOLD_COMPLETION')
    fp=read(base/'PRIVATE_fit.json');need(canonical(fp['fit'])==fp['fit_sha256'] and fp['binding']==canonical({'base':agg['binding_sha256'],'fold':f}) and r['binding']==canonical({'base':fp['binding'],'fit':fp['fit_sha256']}),'FIT_BINDING')
    fit=fp['fit'];need(fit['fit_stays']==r['roles']['fit'],'FIT_SCOPE');vocab=fit['categorical_vocab'];need(isinstance(vocab,dict),'VOCAB')
    for s in SEEDS:
        oldfit=read(ref/f'fold{f}'/f'seed{s}'/'ehr_preprocessor.json');need(oldfit['categorical_vocab']==vocab,'VOCAB_MISMATCH')
        ch=sorted(k for k,v in fit['numeric_stats'].items() if v!=oldfit['numeric_stats'][k]);need(ch==r['changed_normalization_variables'],'NORMALIZATION_BINDING')
        need(orig[f,s]['ordered_role_identity_sha256']==orig[f,42]['ordered_role_identity_sha256'] and orig[f,s]['effective_transform_sha256']==orig[f,42]['effective_transform_sha256'],'SEED_SHARING')
    d=base/'tensors.sqlite3';o=ref/f'fold{f}'/'tensors.sqlite3'
    for p in (d,o):need(not any(Path(str(p)+x).exists() for x in ('-wal','-shm','-journal')),'SQLITE_SIDECAR')
    data={};counts={}
    with closing(g.open_db(d)) as c,closing(g.open_db(o)) as old:
        need(dict(c.execute('SELECT k,v FROM materialization_meta'))=={'binding':r['binding'],'status':'COMPLETE'},'DATABASE_BINDING')
        q='SELECT ordinal,stay_id,subject_id,label,cxr_elapsed_num,cxr_elapsed_den,anchor_valid FROM tensors WHERE role=? ORDER BY ordinal'
        for role in ('fit','monitor'):
            rows=c.execute(q,(role,)).fetchall();need(rows==old.execute(q,(role,)).fetchall(),'REFERENCE_ROLE_IDENTITY')
            n=len(rows);subjects={x[2] for x in rows};deaths=sum(x[3] for x in rows);invalid=sum(1-x[6] for x in rows);cnt=dict(stays=n,subjects=len(subjects),deaths=deaths,invalid_anchors=invalid)
            need(n==r['roles'][role] and all(cnt==orig[f,s]['roles'][role] for s in SEEDS),'ROLE_COUNTS');need({x[3] for x in rows}=={0,1},'ROLE_CLASSES');counts[role]=cnt
            if full:
                data[role]=core.CorrectedRoleDataset(c,role,[(x[1],x[2],x[3]) for x in rows],g.unpack_tensor)
            else:
                # Bounded authentic decoding with both classes and an invalid anchor.
                chosen={0,n-1,next(i for i,x in enumerate(rows) if x[3]==0),next(i for i,x in enumerate(rows) if x[3]==1),next(i for i,x in enumerate(rows) if not x[6])}
                for i in sorted(chosen):
                    blob,h,anchor,ah=c.execute('SELECT ehr48,ehr48_sha,ehrcxr,ehrcxr_sha FROM tensors WHERE ordinal=?',(rows[i][0],)).fetchone();core.decode(blob,h,g.unpack_tensor)
                    if rows[i][6]:core.decode(anchor,ah,g.unpack_tensor)
                    else:need(anchor is None and ah is None,'INVALID_ANCHOR')
            if role=='fit':fit_subjects=subjects
            else:need(not fit_subjects&subjects,'PATIENT_ROLE_OVERLAP')
        if full:core.check_roles(data['fit'],data['monitor']);need(len(api.b1_ehr_collate([data['fit'][0],data['fit'][-1]])[1])==2,'AUTHENTIC_COLLATE')
    return data,vocab,counts

def main():
    global STAGE
    p=argparse.ArgumentParser(allow_abbrev=False);p.add_argument('--mode',choices=['preflight','run'],required=True);p.add_argument('--repo',type=Path,required=True);p.add_argument('--source',type=Path,required=True);p.add_argument('--results',type=Path,required=True);p.add_argument('--approve-arm-a-ehr-only',action='store_true');a=p.parse_args()
    need(a.approve_arm_a_ehr_only==(a.mode=='run'),'EXPLICIT_LOCAL_EXECUTION_GATE');need(torch.cuda.is_available(),'CUDA_REQUIRED');device=torch.device('cuda:0')
    STAGE='source_and_materialization_pins';state=inputs(a);repo,results,pins,recipe,runner,core,j,g,api,agg,runs,orig,root,ref=state
    outroot=runner.ensure_dir(repo/'phase3_p11e_arm_a_v1/private_ehr_training_v1');need(shutil.disk_usage(outroot).free>=2*(1<<30),'DISK_SPACE')
    prepath=results/'p11e_arm_a_ehr_preflight_v1.json';out=results/'p11e_arm_a_ehr_training_aggregate_v1.json'
    base={'runner_sha256':sha(__file__),'arm_a_aggregate_sha256':AGG,'reference_run_inventory_sha256':REFERENCE_RUNS_SHA,'source_inventory_sha256':canonical({str(k.relative_to(repo)).replace('\\','/'):v for k,v in pins.items() if k.is_relative_to(repo)}),'schedule_sha256':PINS['TRCG_P4E5_TRAINING_SCHEDULE_PENDING_V3.json'],'environment':runner.environment(device),'recipe':recipe,'scope':'arm_a_ehr_fit_monitor_only'}
    with runner.writer_lock(outroot):
        if a.mode=='preflight':
            STAGE='cuda_synthetic_resume';checks=synthetic_ehr(api,runner,core,j,g,device)
            STAGE='authentic_fit_monitor_bounded';counts={str(f):fold_data(f,state,False)[2] for f in FOLDS};seal(pins)
            result={**base,'status':'PASS','aggregate_only':True,'checks':checks,'roles':counts,'clinical_training':False,'calibration':False,'outer_evaluation':False,'historical_holdout_access':False};write_once(prepath,result);print('P11E_ARM_A_EHR_PREFLIGHT_PASS',flush=True);return
        STAGE='local_preflight_gate';pre=read(prepath);need(all(pre.get(k)==v for k,v in base.items()) and pre['status']=='PASS' and set(pre['checks'])=={'resume_exact','optimizer_scaler_rng_exact','completed_reload','corruption_rejected','ordered_identity_rejected','invalid_anchor_verified','journal_pruning_verified'} and all(pre['checks'].values()),'PREFLIGHT_BINDING')
        pre_sha=sha(prepath);completed=[]
        for f in FOLDS:
            STAGE=f'fold_{f}_data';data,vocab,counts=fold_data(f,state,True);need(pre['roles'][str(f)]==counts,'PREFLIGHT_ROLE_COUNTS')
            for s in SEEDS:
                STAGE=f'ehr_f{f}_s{s}';seal(pins);pin(prepath,pre_sha);need(shutil.disk_usage(outroot).free>=1<<30,'DISK_SPACE')
                dest=runner.ensure_dir(outroot/f'fold{f}'/f'seed{s}'/'ehr')
                contract={**base,'preflight_sha256':pre_sha,'fold':f,'seed':s,'stage':'ehr','roles':['fit','monitor'],'role_counts':counts,'tensor_database_sha256':runs[f]['database_sha256'],'fit_file_sha256':runs[f]['fit_file_sha256'],'original_role_identity_sha256':orig[f,s]['ordered_role_identity_sha256']}
                print(f'P11E_ARM_A_EHR_START fold={f} seed={s}',flush=True)
                model,r=runner.train_ehr(api,core,j,data['fit'],data['monitor'],vocab,device,s,recipe,dest,contract)
                completed.append({'fold':f,'seed':s,'roles':counts,**{k:r[k] for k in ('best_epoch','epochs_completed','best_sha256','contract_sha256','history_sha256')}});del model;torch.cuda.empty_cache();print(f'P11E_ARM_A_EHR_COMPLETE fold={f} seed={s} completed={len(completed)}/9',flush=True)
            del data
        STAGE='final_seal';seal(pins);pin(prepath,pre_sha);need(len(completed)==9,'TRAINING_GRID')
        result={**base,'status':'COMPLETE','aggregate_only':True,'preflight_sha256':pre_sha,'completed_contexts':9,'runs':completed,'raw_scan':False,'cxr_training':False,'alignment_training':False,'fusion_training':False,'calibration':False,'outer_evaluation':False,'historical_holdout_access':False,'limitations':['Arm A EHR encoders only; no final model performance evidence.','No upstream discarded-row recovery.','Reference training recipe retained; runtime differences may affect numerical reproducibility.']};write_once(out,result);print('UPLOAD: '+str(out),flush=True)
if __name__=='__main__':
    try:main()
    except Exception as e:
        # Do not expose private paths, data, or model values in terminal error output.
        print(json.dumps({'status':'STOPPED','stage':STAGE,'exception':type(e).__name__,'category':str(e) if type(e) is RuntimeError and str(e).replace('_','').isalnum() and str(e).isupper() else 'LOCAL_CHECK_FAILED','frames':[{'file':Path(f.filename).name,'function':f.name,'line':f.lineno} for f in traceback.extract_tb(e.__traceback__)[-5:]]}),file=sys.stderr,flush=True);sys.exit(1)
