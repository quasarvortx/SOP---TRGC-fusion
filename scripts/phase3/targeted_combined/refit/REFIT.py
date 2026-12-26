"""T3A authenticated preflight, T3B pilot, and T4 remaining refits.
No calibration/outer predictions, no historical model evaluation. No writes to
reference repository. Original trainers reused without modifying recipe.
"""
from __future__ import annotations
import argparse,ast,copy,hashlib,importlib.util,json,os,shutil,sys,zipfile
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from collections import Counter
import numpy as np
import pandas as pd
MODELS=('frozen_mlp','safe_trcg','p4_null_w','p4_a_w')
GRID={(f,s) for f in (2,3,4) for s in (42,43,44)}
ROLES=('fit','monitor','calibration','outer_evaluation')
T2='de955de22c46eded3ee7aed7fe8f8024e88d2f42e03bba94ce3ed66eddaebc6f'
MANIFEST='a65bad5050f30d6ef9418b9ac726e57640900f24bc36682bf8c29d885db9b54c'
STAGE='startup'
def need(ok,tag):
    if not ok:raise RuntimeError(tag)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def canon(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def pin(p,h):
    p=Path(p);need(p.is_file() and not p.is_symlink() and sha(p)==h,'PIN_MISMATCH_'+p.name)
def load(name,p):
    spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
def atomic(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+'.tmp')
    with q.open('w',encoding='utf-8') as f:json.dump(x,f,sort_keys=True,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    os.replace(q,p)
def files_dict(p):
    tree=ast.parse(p.read_text(encoding='utf-8-sig'))
    for n in tree.body:
        if isinstance(n,ast.Assign) and any(isinstance(x,ast.Name) and x.id=='FILES' for x in n.targets):return ast.literal_eval(n.value)
    raise RuntimeError('SOURCE_FILES_SCHEMA')
def recover(a):
    # Use the previously authenticated private inventory, rehash bytes before import.
    bm=a.bundle/'SHA256.json';pin(bm,MANIFEST)
    for n,h in read(bm).items():pin(a.bundle/n,h)
    files=files_dict(a.bundle/'vendor/reference/replay.py')
    inv=read(a.work/'PRIVATE_reference_file_inventory.json')
    loc={(x['name'],x['sha256']):x['location'] for x in inv['matches']}
    dst=a.work/'refit_evidence';dst.mkdir(exist_ok=True)
    for k,(n,h) in files.items():
        p=dst/n
        if not p.exists():
            need((n,h) in loc,'INVENTORY_MISSING_'+n);src=loc[n,h]
            if '::' in src:
                z,member=src.split('::',1)
                with zipfile.ZipFile(z) as arc:
                    info=arc.getinfo(member);need(info.file_size<64<<20,'EVIDENCE_SIZE');data=arc.read(info)
            else:
                sp=Path(src);pin(sp,h);data=sp.read_bytes()
            need(hashlib.sha256(data).hexdigest()==h,'SOURCE_RECOVERY_HASH')
            q=p.with_suffix(p.suffix+'.tmp');q.write_bytes(data);os.replace(q,p)
        pin(p,h);setattr(a,k,str(p))
    return files
def grid(z):
    x={(r['fold'],r['seed']):r for r in z['runs']};need(set(x)==GRID and len(z['runs'])==9,'GRID');return x
def role_ids(frame,role):
    return [(str(x.stay_id),str(x.subject_id),int(x.label)) for x in frame.loc[frame.role.eq(role)].itertuples(index=False)]
def bind_fold(c,frame,report):
    rows=c.execute('SELECT ordinal,stay_id,subject_id,role,label,anchor_valid FROM tensors ORDER BY ordinal').fetchall()
    expected=[(str(x.stay_id),str(x.subject_id),str(x.role),int(x.label)) for x in frame.itertuples(index=False)]
    need(len(rows)==4908 and [(str(x[1]),str(x[2]),x[3],x[4]) for x in rows]==expected,'CORRECTED_ROLE_IDENTITY')
    need(dict(Counter(x[3]+'|'+str(x[-1]) for x in rows))==report['anchor_counts'],'CORRECTED_ANCHORS')
    need(c.execute('PRAGMA integrity_check').fetchone()==('ok',),'CORRECTED_SQLITE')
def main(a):
    global STAGE
    import torch
    torch.set_num_threads(1);need(torch.cuda.is_available(),'CUDA_REQUIRED');device=torch.device('cuda:0')
    STAGE='recover_sources';files=recover(a)
    s1=load('_target_s1',a.stage1_source);fusion=s1.load('_target_fusion',a.fusion_source)
    repo,pins,schedule,preflight,core,g,old,j,api=s1.verified_inputs(a);fapi=fusion.import_fusion_api()
    for k,(_,h) in files.items():pins[Path(getattr(a,k))]=h
    STAGE='bind_corrected_tensors'
    t2=read(a.results/'T2_TENSORS.json');need(canon(t2)==T2 and t2['status']=='PASS' and t2['models_trained'] is False,'T2_REPORT_PIN')
    corrected={r['fold']:r for r in t2['folds']};need(set(corrected)=={2,3,4},'T2_FOLDS')
    new={};vocabs={}
    for f,q in corrected.items():
        root=a.work/'combined_tensors'/f'fold{f}';db=root/'tensors.sqlite3';fp=root/'PRIVATE_fit.json'
        need(read(root/'completion.json')==q,'FOLD_COMPLETION');pin(db,q['database_sha256']);pin(fp,q['fit_file_sha256'])
        need(not any(Path(str(db)+x).exists() for x in ('-wal','-shm','-journal')),'SQLITE_SIDECAR')
        p=read(fp);need(p['binding']==q['binding'] and canon(p['fit'])==p['fit_sha256'] and p['fit']['fit_stays']==q['fit_stays'],'FIT_BINDING')
        new[f]=db;vocabs[f]=p['fit']['categorical_vocab'];pins[db]=q['database_sha256'];pins[fp]=q['fit_file_sha256']
    STAGE='bind_reference_context'
    from p5.production_runtime import build_authorized_runtime,require_context
    from p5.production_execution import _compat_context,_verify_upstream_wrapper,_completion_contract
    from p5.production_artifacts import verify_stage_completion
    from p4.v2_artifacts import stage_paths,load_completed_checkpoint
    from p4.v2_protocol import canonical_hash
    from src.models.trcg_encoders import CXRMortality
    old.verify_protected(repo);manifest,ledger,lsha,pf,_=old.official_preflight(repo,repo/'p1r/artifacts')
    t,c,r=map(read,(a.tensor_result,a.context_result,a.replay_result))
    need(t['status']=='TENSORS_COMPLETE' and c['status']==r['status']=='PASS' and r['controls_pass'] and r['control_joint_exact_rows']==81 and r['outer_joint_exact_rows']==8832,'REFERENCE_CXR_GATE')
    tm,cm,rm=map(grid,(t,c,r))
    source=pd.read_csv(pf.source_manifest_path,dtype={'stay_id':str,'subject_id':str});source=source.loc[source.split.eq('train')].reset_index(drop=True)
    need(len(source)==4908 and source.stay_id.is_unique and source.subject_id.nunique()==4406 and int(source.label.sum())==736,'DEV_POPULATION')
    root=repo/'p4e1/generated/corrected-availability-v1/ehr-tensors-v1'
    need(read(root/'completion.json')==t,'REFERENCE_TENSOR_COMPLETION')
    contexts={};report=[]
    for f,s in sorted(GRID):
        STAGE=f'context_f{f}_s{s}';tr,cr,rr=tm[f,s],cm[f,s],rm[f,s]
        # Verify reference versus corrected ordered patient partitions and vocab.
        basepre=root/f'fold{f}'/f'seed{s}'/'ehr_preprocessor.json';pin(basepre,tr['preprocessor_file_sha256'])
        need(read(basepre)['categorical_vocab']==vocabs[f],'VOCAB_CHANGED')
        rt=build_authorized_runtime(manifest,ledger,lsha,preflight=pf,outer_fold=f,seed=s);ctx=require_context(rt);compat=_compat_context(ctx)
        pin(ctx.role_manifest_path,tr['original_role_manifest_sha256']);pins[ctx.role_manifest_path]=tr['original_role_manifest_sha256']
        need(ctx.split_fingerprint==tr['original_split_fingerprint'],'SPLIT')
        frame=pd.read_csv(ctx.role_manifest_path,dtype={'stay_id':str,'subject_id':str})
        need(all(np.array_equal(frame[k].astype(str),source[k].astype(str)) for k in ('stay_id','subject_id','label','cxr_path')) and frame.groupby('subject_id').role.nunique().max()==1,'PATIENT_SPLIT_ISOLATION')
        need(canonical_hash(frame[['stay_id','subject_id','label','role','cxr_path']].astype(str).to_dict('records'))==tr['ordered_role_identity_sha256'],'ROLE_HASH')
        with closing(g.open_db(new[f])) as conn:bind_fold(conn,frame,corrected[f])
        _verify_upstream_wrapper(rt,ctx,compat,'cxr_encoder');cp=stage_paths(compat,'cxr_encoder')
        need(cr['cxr_checkpoint_sha256']==rr['cxr_checkpoint_sha256'],'CXR_CHECKPOINT_REPLAY')
        for path,h in ((cp.best,cr['cxr_checkpoint_sha256']),(cp.complete,cr['cxr_checkpoint_completion_sha256']),(cp.root/'p5.complete.json',cr['cxr_checkpoint_wrapper_sha256'])):pin(path,h);pins[path]=h
        cache={};summary={}
        for role in ROLES:
            ids=role_ids(frame,role);q=cr['roles'][role];rp=rr['roles'][role]
            need(len(ids)==tr['roles'][role]['stays'],'ROLE_COUNT')
            need(rp['reference_representation_sha256']==q['cxr_representation_sha256'],'CXR_REPRESENTATION_REPLAY')
            if role=='outer_evaluation':
                need(not q['explicit_p4_checkpoint_binding'] and rp['mode']=='full' and rp['rows']==rp['joint_exact_rows']==len(ids) and rp['max_embedding_abs_error']==rp['max_entropy_abs_error']==0,'OUTER_REPLAY')
            else:need(q['explicit_p4_checkpoint_binding'] and rp['joint_exact_rows']==3,'CONTROL_REPLAY')
            path=rt.run_root/'representations'/f'{role}.npz';marker=path.with_suffix('.complete.json')
            pin(path,q['cxr_representation_sha256']);pin(marker,q['cxr_completion_sha256']);pins[path]=q['cxr_representation_sha256'];pins[marker]=q['cxr_completion_sha256']
            verify_stage_completion(marker,payload_paths={'cache':path},expected_contract=_completion_contract(rt,ctx,stage='representations',role=role))
            cache[role]=path
            # No calibration or outer array decoding here (only byte hashing).
            if role in ('fit','monitor'):
                with np.load(path,allow_pickle=False) as z:j.cxr_fields(z,ids)
            summary[role]={'stays':len(ids),'valid_anchors':corrected[f]['anchor_counts'][role+'|1'],'cache_sha256':q['cxr_representation_sha256'],'fit_monitor_identity_decoded':role in ('fit','monitor')}
        contexts[f,s]=(rt,ctx,compat,frame,cache,cr)
        report.append({'fold':f,'seed':s,'cxr_checkpoint_sha256':cr['cxr_checkpoint_sha256'],'corrected_tensor_sha256':corrected[f]['database_sha256'],'corrected_fit_sha256':corrected[f]['fit_file_sha256'],'roles':summary})
        print('AUTHENTICATED_CONTEXT',f,s,flush=True)
    for p,h in pins.items():pin(p,h)
    old.verify_protected(repo)
    env=s1.environment(device)
    evidence={'status':'PASS','aggregate_only':True,'runner_sha256':sha(Path(__file__)),'T2_report_canonical_sha256':T2,'environment':env,'contexts':report,'historical_holdout_evaluation':False,'clinical_training':False,'calibration_or_outer_arrays_decoded':False}
    prepath=a.results/'T3A_REFIT_PREFLIGHT.json'
    if a.stage=='T3A':
        STAGE='synthetic_training_loops';checks=s1.synthetic_test(api,core,j,g,device);fchecks=fusion.synthetic(s1,j,fapi,api,device,models=MODELS)
        need(all(checks.values()) and all(fchecks.values()),'SYNTHETIC_LOOP_FAILURE')
        evidence['synthetic_stage1']=checks;evidence['synthetic_fusion']=fchecks
        evidence['environment']=s1.environment(device)
        atomic(prepath,evidence);print('UPLOAD:',prepath,flush=True);return
    # Explicit gating, plus compare all authenticated immutable inputs to reviewed preflight.
    reviewed=read(prepath);need(reviewed['status']=='PASS' and all(reviewed['synthetic_stage1'].values()) and set(reviewed['synthetic_fusion'])==set(MODELS) and all(reviewed['synthetic_fusion'].values()),'T3A_NEEDED')
    need(reviewed['runner_sha256']==evidence['runner_sha256'] and reviewed['T2_report_canonical_sha256']==T2 and reviewed['contexts']==report and reviewed['environment']==env,'T3A_BINDING')
    need(a.approve,'CLINICAL_TRAINING_FLAG_REQUIRED')
    keys={(2,42)} if a.stage=='T3B' else GRID-{(2,42)}
    if a.stage=='T4':
        pilot=read(a.results/'T3B_PILOT.json');need(pilot['status']=='PASS' and pilot['preflight_sha256']==sha(prepath) and pilot['completed_contexts']==1 and pilot['runs'][0]['fold']==2 and pilot['runs'][0]['seed']==42,'PILOT_REQUIRED')
        for name,q in pilot['runs'][0]['models'].items():
            pin(a.work/'refit_models/fold2/seed42'/name/'best.pt',q['best_sha256'])
    runs=[];out=s1.ensure_dir(a.work/'refit_models')
    need(shutil.disk_usage(out).free>=4*(1<<30),'INSUFFICIENT_DISK')
    recipes=schedule['original_recipes_scalar_subset']
    def mark(r):return {k:r[k] for k in ('best_epoch','epochs_completed','best_sha256','contract_sha256','history_sha256')}
    with s1.writer_lock(out):
        for f,s in sorted(keys):
            STAGE=f'prepare_f{f}_s{s}';rt,ctx,compat,frame,cache,cr=contexts[f,s];q=corrected[f]
            pin(new[f],q['database_sha256']);ds={};visual={}
            with closing(g.open_db(new[f])) as conn:
                for role in ('fit','monitor'):
                    ids=role_ids(frame,role);ds[role]=core.CorrectedRoleDataset(conn,role,ids,g.unpack_tensor)
                    need(len(ds[role])==len(ids) and sum(x[-1] is not None for x in ds[role].rows)==q['anchor_counts'][role+'|1'],'DATASET_ANCHOR')
                    pin(cache[role],cr['roles'][role]['cxr_representation_sha256'])
                    with np.load(cache[role],allow_pickle=False) as z:visual[role]=j.cxr_fields(z,ids)
            core.check_roles(ds['fit'],ds['monitor'])
            context_contract={'protocol':'targeted-combined-v1','runner_sha256':sha(Path(__file__)),'schedule_sha256':s1.SCHEDULE,'preflight_sha256':sha(prepath),'fold':f,'seed':s,'tensor_database_sha256':q['database_sha256'],'fit_file_sha256':q['fit_file_sha256'],'cxr_checkpoint_sha256':cr['cxr_checkpoint_sha256'],'cxr_role_hashes':{role:cr['roles'][role]['cxr_representation_sha256'] for role in ('fit','monitor')},'role_manifest_sha256':tm[f,s]['original_role_manifest_sha256'],'environment':env,'roles':['fit','monitor']}
            dest=s1.ensure_dir(out/f'fold{f}'/f'seed{s}')
            STAGE=f'ehr_f{f}_s{s}';er=recipes['ehr_encoder'];ehr,em=s1.train_ehr(api,core,j,ds['fit'],ds['monitor'],vocabs[f],device,s,er,s1.ensure_dir(dest/'ehr'),{**context_contract,'stage':'ehr','recipe':er})
            STAGE=f'embeddings_f{f}_s{s}'
            fr=core.representations(api,ehr,ds['fit'],visual['fit'],device);mr=core.representations(api,ehr,ds['monitor'],visual['monitor'],device)
            fusion.verify_arrays(fr);fusion.verify_arrays(mr);rh=fusion.representation_hashes(fr,mr)
            for role,z in [('fit',fr),('monitor',mr)]:
                need(int(z['anchor_valid'].sum())==q['anchor_counts'][role+'|1'],'REPRESENTATION_ANCHORS')
            STAGE=f'alignment_f{f}_s{s}';ar=recipes['temporal_alignment'];al,am=s1.train_alignment(api,core,j,fr,mr,device,s,ar,s1.ensure_dir(dest/'alignment'),{**context_contract,'stage':'alignment','recipe':ar,'ehr_best_sha256':em['best_sha256'],'representation_hashes':rh})
            cp=stage_paths(compat,'cxr_encoder');pin(cp.best,cr['cxr_checkpoint_sha256']);cxr=CXRMortality(None);load_completed_checkpoint(compat,component='cxr_encoder',model=cxr,supervised=True);cxr.requires_grad_(False).eval()
            dep={'ehr_head_state':s1.state_cpu(ehr.head),'cxr_head_state':s1.state_cpu(cxr.head),'alignment_state':s1.state_cpu(al),'ehr_head':copy.deepcopy(ehr.head).cpu(),'alignment':copy.deepcopy(al).cpu(),'clinical_dim':10,'quality_dim':10}
            del ds,visual,ehr,al,cxr;torch.cuda.empty_cache();models={'ehr':mark(em),'alignment':mark(am)}
            for name in MODELS:
                STAGE=f'{name}_f{f}_s{s}';recipe=recipes[name]
                fc={**context_contract,'stage':'fusion','model':name,'recipe':recipe,'stage1_ehr_sha256':em['best_sha256'],'stage1_alignment_sha256':am['best_sha256'],'representation_hashes':rh}
                model,m=fusion.train_fusion(s1,j,fapi,name,dep,fr,mr,device,s,recipe,s1.ensure_dir(dest/name),fc)
                models[name]=mark(m);del model
            old.verify_protected(repo);need(require_context(rt).metadata==ctx.metadata,'REFERENCE_CONTEXT_CHANGED')
            runs.append({'fold':f,'seed':s,'models':models,'fit_stays':q['fit_stays'],'fit_valid_anchors':q['anchor_counts']['fit|1'],'monitor_valid_anchors':q['anchor_counts']['monitor|1']})
            del fr,mr,dep;torch.cuda.empty_cache();print('REFIT_COMPLETE',f,s,flush=True)
        for p,h in pins.items():pin(p,h)
        old.verify_protected(repo)
    filename='T3B_PILOT.json' if a.stage=='T3B' else 'T4_REFITS.json'
    atomic(a.results/filename,{'status':'PASS','aggregate_only':True,'preflight_sha256':sha(prepath),'runner_sha256':sha(Path(__file__)),'completed_contexts':len(runs),'runs':runs,'calibration_or_outer_evaluation':False,'historical_holdout_evaluation':False,'frozen_cxr_reused':True})
    print('UPLOAD:',a.results/filename,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['T3A','T3B','T4']);p.add_argument('--approve',action='store_true')
    for n in ('repo','bundle','work','results'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args()
    try:
        need(not a.work.resolve().is_relative_to(a.repo.resolve()) and not a.results.resolve().is_relative_to(a.repo.resolve()),'REFERENCE_WRITE_BOUNDARY')
        main(a)
    except Exception as e:
        # Pin/contract failures are useful; never print clinical row contents or traceback.
        msg=str(e);safe=msg if isinstance(e,(ValueError,RuntimeError)) and msg.replace('_','').replace('.','').replace('-','').isalnum() and len(msg)<150 else 'LOCAL_REVIEW_REQUIRED'
        print('STOPPED',STAGE,type(e).__name__,safe,file=sys.stderr,flush=True);sys.exit(1)
