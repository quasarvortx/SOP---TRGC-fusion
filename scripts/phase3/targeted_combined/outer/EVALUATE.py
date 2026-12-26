"""Frozen development outer scoring; authentication derived from successful T5. No training, calibration fitting, or historical scoring."""
from __future__ import annotations
import argparse,ast,copy,hashlib,importlib.util,json,os,shutil,sys,zipfile
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from collections import Counter
import numpy as np
import pandas as pd
REFIT_SHA="060a7cf57fd9ab6ee61c0064532eda7ac67b4338f297cce4d7cdc6403208c926"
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
    evidence={'status':'PASS','aggregate_only':True,'runner_sha256':REFIT_SHA,'T2_report_canonical_sha256':T2,'environment':env,'contexts':report,'historical_holdout_evaluation':False,'clinical_training':False,'calibration_or_outer_arrays_decoded':False}
    prepath=a.results/'T3A_REFIT_PREFLIGHT.json'
    # Explicit gating, plus compare all authenticated immutable inputs to reviewed preflight.
    reviewed=read(prepath);need(reviewed['status']=='PASS' and all(reviewed['synthetic_stage1'].values()) and set(reviewed['synthetic_fusion'])==set(MODELS) and all(reviewed['synthetic_fusion'].values()),'T3A_NEEDED')
    need(reviewed['runner_sha256']==evidence['runner_sha256'] and reviewed['T2_report_canonical_sha256']==T2 and reviewed['contexts']==report and reviewed['environment']==env,'T3A_BINDING')
    need(a.approve,'OUTER_EVALUATION_APPROVAL_REQUIRED')
    STAGE='authenticate_refit_reports'
    # All reviewed report hashes are exact byte hashes, not silently replaced pins.
    report_hashes={'T3A_REFIT_PREFLIGHT.json':'d481778e328b6d12767e19610e27637f021493e6e70138b734ef71efab323789',
                   'T3B_PILOT.json':'d79da5b6238425a89decf5028df4c893f03ab18442c5bafe0f5e831ff678b0e0',
                   'T4_REFITS.json':'b1310ecb6d2a0175e76fd9a7f4fd7cfea451c140e6a1f35957fcea194a0ab6b7'}
    for n,h in report_hashes.items():pin(a.results/n,h);pins[a.results/n]=h
    trained=review_runs(read(a.results/'T3B_PILOT.json'),read(a.results/'T4_REFITS.json'),sha(prepath))
    calpath=a.bundle/'vendor/reference/TRCG_P4E7A_CALIBRATION_RUNNER_V1.py'
    pin(calpath,read(a.bundle/'SHA256.json')[str(calpath.relative_to(a.bundle)).replace(os.sep,'/')])
    cal=load('_target_calibration_original',calpath)
    from p5.calibration import PlattCalibrator, raw_probabilities
    from p5.hashing import ordered_string_hash, seal_record, verify_record_seal
    recipes=schedule['original_recipes_scalar_subset']
    model_names=('ehr',)+MODELS
    # Validate all 54 best checkpoints and completion contracts before cal decoding.
    contracts={}
    for f,s in sorted(GRID):
        rt,ctx,compat,frame,cache,cr=contexts[f,s];q=corrected[f]
        r=trained[f,s];need(r['fit_stays']==q['fit_stays'] and r['fit_valid_anchors']==q['anchor_counts']['fit|1'] and r['monitor_valid_anchors']==q['anchor_counts']['monitor|1'],'REFIT_COUNTS')
        base={'protocol':'targeted-combined-v1','runner_sha256':REFIT_SHA,'schedule_sha256':s1.SCHEDULE,'preflight_sha256':sha(prepath),'fold':f,'seed':s,'tensor_database_sha256':q['database_sha256'],'fit_file_sha256':q['fit_file_sha256'],'cxr_checkpoint_sha256':cr['cxr_checkpoint_sha256'],'cxr_role_hashes':{role:cr['roles'][role]['cxr_representation_sha256'] for role in ('fit','monitor')},'role_manifest_sha256':tm[f,s]['original_role_manifest_sha256'],'environment':env,'roles':['fit','monitor']}
        dest=a.work/'refit_models'/f'fold{f}'/f'seed{s}';m=r['models']
        ec={**base,'stage':'ehr','recipe':recipes['ehr_encoder']}
        ac={**base,'stage':'alignment','recipe':recipes['temporal_alignment'],'ehr_best_sha256':m['ehr']['best_sha256']}
        aln=verify_completion(dest/'alignment',m['alignment'],ac,pins);rh=aln['representation_hashes'];need(set(rh)=={'fit','monitor'},'ALIGNMENT_REPRESENTATION_CONTRACT')
        req={'ehr':ec,'alignment':{**ac,'representation_hashes':rh}}
        for name in MODELS:
            req[name]={**base,'stage':'fusion','model':name,'recipe':recipes[name],'stage1_ehr_sha256':m['ehr']['best_sha256'],'stage1_alignment_sha256':m['alignment']['best_sha256'],'representation_hashes':rh}
        for name,c in req.items(): need(verify_completion(dest/name,m[name],c,pins)==c,'REFIT_EXACT_CONTRACT')
        contracts[f,s]=req
    STAGE='authenticate_calibrators'
    t5path=a.results/'T5_CALIBRATION.json';pin(t5path,T5_SHA);pins[t5path]=T5_SHA
    t5=read(t5path)
    need(t5['status']=='PASS' and t5['protocol']=='targeted-combined-v1' and t5['runner_sha256']==CAL_SHA and t5['refit_runner_sha256']==REFIT_SHA and t5['refit_reports_sha256']==report_hashes and t5['completed_calibration_fits']==45 and t5['aggregate_only'] is True and all(t5[k] is False for k in ('historical_holdout_evaluation','outer_payloads_decoded','weights_trained')),'CALIBRATION_REPORT')
    need(t5['synthetic_checks']=={'calibration_role_guard':True,'invalid_anchor_bypass':True,'frozen_forward':True,'subject_overlap_rejected':True,'positive_platt_fits':6,'cxr_entropy_control':True},'CALIBRATION_SYNTHETIC_REPORT')
    calreports=grid(t5);bundles={}
    calroot=a.work/'combined_calibration_v1'
    for f,s in sorted(GRID):
        rt,ctx,compat,frame,cache,cr=contexts[f,s];q=corrected[f];m=trained[f,s]['models'];r=calreports[f,s];tr=tm[f,s]
        counts=tr['roles']['calibration']
        conf={name:canon({'protocol':'targeted-combined-v1','schedule_sha256':s1.SCHEDULE,'refit_contract_sha256':m[name]['contract_sha256'],'calibration_method':'p5-positive-affine-platt-v1'}) for name in SCORE_MODELS}
        expected={'protocol':'targeted-combined-v1','fold':f,'seed':s,'calibration_rows':counts['stays'],'subjects':counts['subjects'],'deaths':counts['deaths'],'valid_anchors':q['anchor_counts']['calibration|1'],'split_fingerprint':ctx.split_fingerprint,'tensor_database_sha256':q['database_sha256'],'fit_file_sha256':q['fit_file_sha256'],'calibration_cxr_sha256':cr['roles']['calibration']['cxr_representation_sha256'],'runner_sha256':CAL_SHA,'refit_reports_sha256':report_hashes,'configurations':conf}
        # The exact T5 aggregate binds each sealed private bundle and raw checkpoint.
        path=calroot/f'fold{f}'/f'seed{s}'/'calibrators.json';pin(path,r['calibrator_bundle_sha256']);pins[path]=r['calibrator_bundle_sha256']
        md={'role_manifest_sha256':tr['original_role_manifest_sha256'],'split_fingerprint':ctx.split_fingerprint,'code_sha256':CAL_SHA,'record_count':counts['stays'],'subject_count':counts['subjects'],'calibration_subject_hash':ctx.metadata['role_subject_hashes']['calibration'],'fit_role':'calibration','sample_weighting':'equal_total_weight_per_subject','outer_evaluation_accessed':False,'historical_validation_accessed':False,'historical_test_accessed':False}
        bundles[f,s]=check_calibration(read(path),r,m,expected,md,conf,verify_record_seal)
    STAGE='authenticate_reference_scores'
    refpath=Path(__file__).resolve().parent/'REFERENCE_OUTER.json';pin(refpath,REFERENCE_SHA);reference=read(refpath);pins[refpath]=REFERENCE_SHA
    refroot=repo/'p4e1/generated/corrected-availability-v1/stage4-outer-evaluation-v1'
    need(reference['status']=='OUTER_EVALUATION_COMPLETE' and reference['population']=={'stays':2944,'subjects':2648,'deaths':442,'invalid_anchors':40} and reference['schedule_sha256']==s1.SCHEDULE,'REFERENCE_REPORT')
    need(read(refroot/'evaluation.complete.json')==reference,'REFERENCE_MARKER')
    refidx=grid(reference);refpoolpath=refroot/'pooled_seed_mean.npz';pin(refpoolpath,reference['pooled_prediction_sha256']);pins[refpoolpath]=reference['pooled_prediction_sha256']
    # Authenticate reference score payloads now, before decoding any corrected outer tensors.
    for f,s in sorted(GRID):
        path=refroot/f'fold{f}_seed{s}.npz';pin(path,refidx[f,s]['prediction_payload_sha256']);pins[path]=refidx[f,s]['prediction_payload_sha256']
    outerpath=a.bundle/'vendor/reference/TRCG_P4E7B_OUTER_EVALUATION_V1.py'
    pin(outerpath,read(a.bundle/'SHA256.json')[str(outerpath.relative_to(a.bundle)).replace(os.sep,'/')])
    outer=load('_target_outer_original',outerpath)
    STAGE='synthetic_outer'
    original_models=fusion.MODELS
    try:
        fusion.MODELS=MODELS
        checks=outer.synthetic(api,core,g,fusion,fapi,device,old.metric_values)
    finally:fusion.MODELS=original_models
    need(checks==dict(outer.CHECKS,frozen_model_forward_count=6) and all(checks.values()),'SYNTHETIC_OUTER')
    print('SYNTHETIC_OUTER_PASS',flush=True)
    STAGE='read_reference_pool';oldpool=arrays(refpoolpath)
    # All reference probabilities used below are individually pinned, and pooled
    # against the previously reported reference ensemble and metric values.
    out=s1.ensure_dir(a.work/'combined_outer_v1');runs=[];newitems={};olditems={}
    with s1.writer_lock(a.work/'refit_models'),s1.writer_lock(calroot),s1.writer_lock(out):
        for f,s in sorted(GRID):
            STAGE=f'outer_f{f}_s{s}'
            rt,ctx,compat,frame,cache,cr=contexts[f,s];q=corrected[f];m=trained[f,s]['models'];req=contracts[f,s];role='outer_evaluation'
            ids=role_ids(frame,role);fr=frame.loc[frame.role.eq(role)]
            forbidden=set(frame.loc[~frame.role.eq(role),'subject_id'].astype(str));expected=ctx.metadata['role_subject_hashes'][role]
            need(ordered_string_hash(fr.subject_id)==expected and not forbidden&set(fr.subject_id),'OUTER_ISOLATION')
            pin(new[f],q['database_sha256'])
            with closing(g.open_db(new[f])) as conn:ds=outer.OuterDataset(conn,role,ids,g.unpack_tensor)
            valid=sum(x[-1] is not None for x in ds.rows);counts=tm[f,s]['roles'][role]
            need(len(ds)==counts['stays']==(980 if f==3 else 982) and len(ds.subjects)==counts['subjects'] and int(ds.labels.sum())==counts['deaths'] and valid==q['anchor_counts'][role+'|1'],'OUTER_POPULATION')
            pin(cache[role],cr['roles'][role]['cxr_representation_sha256'])
            with np.load(cache[role],allow_pickle=False) as z:visual=j.cxr_fields(z,ids)
            dest=a.work/'refit_models'/f'fold{f}'/f'seed{s}'
            ehr=api.EHRMortality(vocabs[f]).to(device);al=api.AlignmentProjectors();cxr=CXRMortality(None)
            cal.load_best(s1,dest/'ehr',m['ehr'],ehr,req['ehr'],pins);cal.load_best(s1,dest/'alignment',m['alignment'],al,req['alignment'],pins)
            load_completed_checkpoint(compat,component='cxr_encoder',model=cxr,supervised=True);cxr.requires_grad_(False).eval()
            arr=outer.representations(api,ehr,ds,visual,device);fusion.verify_arrays(arr)
            need([(str(x),str(y),int(z)) for x,y,z in zip(arr['stay_id'],arr['subject_id'],arr['label'])]==ids and int(arr['anchor_valid'].sum())==valid,'OUTER_ORDER')
            logits={'ehr':outer.ehr_logits(api,ehr,ds)}
            _,error=outer.cxr_logits(cxr.head,arr)
            dep={'ehr_head_state':s1.state_cpu(ehr.head),'cxr_head_state':s1.state_cpu(cxr.head),'alignment_state':s1.state_cpu(al),'ehr_head':copy.deepcopy(ehr.head).cpu(),'alignment':copy.deepcopy(al).cpu(),'clinical_dim':10,'quality_dim':10}
            for name in MODELS:
                model=fusion.build_model(fapi,name,s,dep,torch.device('cpu'))
                cal.load_best(s1,dest/name,m[name],model,req[name],pins)
                logits[name]=outer.fusion_logits(model,fusion.features(fapi,name,arr));del model
            raw,prob=score_probabilities(logits,bundles[f,s],PlattCalibrator,raw_probabilities,verify_record_seal)
            payload={k:arr[k] for k in ('stay_id','subject_id','label','anchor_valid')}
            for scale,vals in [('raw',raw),('calibrated',prob)]:
                for name,v in vals.items():payload[f'{scale}__{name}']=v
            # Authenticate and align original reference shard to the exact same ordered stays.
            oldpath=refroot/f'fold{f}_seed{s}.npz';pin(oldpath,refidx[f,s]['prediction_payload_sha256']);oldsource=arrays(oldpath)
            prior={k:oldsource[k] for k in payload}
            need(all(np.array_equal(prior[k],payload[k]) for k in ID_KEYS) and np.isin(prior['anchor_valid'],[0,1]).all() and int(prior['anchor_valid'].sum())==refidx[f,s]['valid_anchors'],'REFERENCE_IDENTITY')
            for name in SCORE_MODELS:
                for scale in ('raw','calibrated'):
                    key=f'{scale}__{name}';need(prior[key].shape==(len(ds),) and np.isfinite(prior[key]).all() and ((prior[key]>=0)&(prior[key]<=1)).all(),'REFERENCE_SCORE_RANGE')
                    met=old.metric_values(prior['label'],prior[key]);target=reference['per_run'][f'{f}:{s}'][name][scale]
                    need(all(np.isclose(met[k],target[k],rtol=1e-7,atol=3e-8) for k in met),'REFERENCE_RUN_METRICS')
            ph=save_checked(out/f'fold{f}_seed{s}.npz',payload,outer.save_private);rh=save_checked(out/f'PRIVATE_representations_f{f}_s{s}.npz',arr,outer.save_private)
            pins[out/f'fold{f}_seed{s}.npz']=ph;pins[out/f'PRIVATE_representations_f{f}_s{s}.npz']=rh
            newitems[f,s]=payload;olditems[f,s]=prior
            runs.append({'fold':f,'seed':s,'stays':len(ds),'subjects':len(ds.subjects),'deaths':int(ds.labels.sum()),'valid_anchors':valid,'reference_valid_anchors':int(prior['anchor_valid'].sum()),'common_valid_anchors':int(np.sum((prior['anchor_valid']==1)&(payload['anchor_valid']==1))),'prediction_payload_sha256':ph,'representation_payload_sha256':rh,'reference_prediction_sha256':refidx[f,s]['prediction_payload_sha256'],'calibrator_bundle_sha256':calreports[f,s]['calibrator_bundle_sha256'],'cxr_entropy_max_abs_error':error,'metrics':score_table(payload,old.metric_values)})
            need(require_context(rt).metadata==ctx.metadata,'REFERENCE_CONTEXT_CHANGED')
            del arr,ds,visual,logits,ehr,al,cxr,dep,oldsource;torch.cuda.empty_cache()
            print('OUTER_COMPLETE',f,s,flush=True)
        STAGE='pool_and_bind'
        after,popa,pooled_after,fold_after=pool_scores(newitems,old.metric_values)
        before,popb,pooled_before,fold_before=pool_scores(olditems,old.metric_values)
        need(popa=={'stays':2944,'subjects':2648,'deaths':442,'invalid_anchors':42} and popb==reference['population'],'OUTER_POOLED_POPULATION')
        need(all(np.array_equal(before[k],after[k]) for k in (*ID_KEYS,'fold','models','seeds')),'PAIRED_SCORE_IDENTITY')
        # Recreate original pooled score means exactly, not only aggregate metrics.
        for k in (*ID_KEYS,'fold','anchor_valid'):
            need(np.array_equal(before[k],oldpool[k]),'REFERENCE_POOLED_IDENTITY')
        for scale in ('raw','calibrated'):
            stack=before['p'] if scale=='calibrated' else before['raw_p']
            for i,name in enumerate(SCORE_MODELS):
                need(np.array_equal(stack[:,i,:].mean(0),oldpool[f'{scale}__{name}']),'REFERENCE_POOLED_SCORE_PARITY')
                got=pooled_before[name][scale];exp=reference['pooled'][name][scale]
                need(all(np.isclose(got[k],exp[k],rtol=1e-7,atol=3e-8) for k in got),'REFERENCE_POOLED_METRICS')
        common=(before['anchor_valid']==1)&(after['anchor_valid']==1)
        support={str(f):{'stays':int(np.sum(after['fold']==f)),'reference_valid':int(np.sum((after['fold']==f)&(before['anchor_valid']==1))),'corrected_valid':int(np.sum((after['fold']==f)&(after['anchor_valid']==1))),'common_valid':int(np.sum((after['fold']==f)&common)),'lost':int(np.sum((after['fold']==f)&(before['anchor_valid']==1)&(after['anchor_valid']==0))),'gained':int(np.sum((after['fold']==f)&(before['anchor_valid']==0)&(after['anchor_valid']==1)))} for f in (2,3,4)}
        need(int(common.sum())==2902,'EXPECTED_COMMON_ANCHORS')
        for name,data in [('PRIVATE_before.npz',before),('PRIVATE_after.npz',after)]:
            pins[out/name]=save_checked(out/name,data,outer.save_private)
        for p,h in pins.items():pin(p,h)
        old.verify_protected(repo)
        result={'status':'PASS','aggregate_only':True,'protocol':'targeted-combined-v1','runner_sha256':sha(__file__),'calibration_report_sha256':T5_SHA,'reference_aggregate_sha256':REFERENCE_SHA,'completed_contexts':len(runs),'completed_model_contexts':len(runs)*len(SCORE_MODELS),'logical_outer_stays':sum(x['stays'] for x in runs),'models':list(SCORE_MODELS),'synthetic_checks':checks,'population_before':popb,'population_after':popa,'anchor_support_by_fold':support,'common_valid_anchors':int(common.sum()),'common_valid_subjects':len(set(after['subject_id'][common])),'before_metrics':pooled_before,'after_metrics':pooled_after,'before_per_fold':fold_before,'after_per_fold':fold_after,'runs':runs,'private_before_sha256':pins[out/'PRIVATE_before.npz'],'private_after_sha256':pins[out/'PRIVATE_after.npz'],'reference_pooled_exact':True,'weights_trained':False,'calibration_refitted':False,'historical_holdout_evaluation':False,'substitution_evaluated':False,'paired_statistics_computed':False,'classification':'retrospective_development_sensitivity_not_independent_external_test'}
        atomic(a.results/'T6_OUTER_EVALUATION.json',result)
    print('UPLOAD:',a.results/'T6_OUTER_EVALUATION.json',flush=True)

T5_SHA='ada8a1c892b5918b5853084f9b310a0a9e023bf744d6d31d88881af20e7dfb59'
CAL_SHA='8803c5c5538595849a9409de345b57729f484ca124fc238009f38c9fe7bd879a'
REFERENCE_SHA='5025a979a6311e65dc03f1a8e734ab9ed979f5b542009135693cea26ed9ba1b9'
SCORE_MODELS=('ehr','safe_trcg','frozen_mlp','p4_null_w','p4_a_w')
ID_KEYS=('stay_id','subject_id','label')
SCALES=('raw','calibrated')
def arrays(path):
    with np.load(path,allow_pickle=False) as z:return {k:z[k] for k in z.files}
def check_calibration(bundle,r,trained,expected,metadata,conf,verify):
    verify(bundle,label='targeted_calibration_bundle')
    need(all(bundle.get(k)==v for k,v in expected.items()),'CALIBRATOR_BUNDLE_BINDING')
    need(all(r[k]==expected[b] for k,b in [('fold','fold'),('seed','seed'),('stays','calibration_rows'),('subjects','subjects'),('deaths','deaths'),('valid_anchors','valid_anchors')]),'CALIBRATOR_REPORT_COUNTS')
    records=bundle['calibrators'];need(set(records)==set(r['models'])==set(SCORE_MODELS),'CALIBRATOR_MODEL_SET')
    for name,v in records.items():
        verify(v,label='targeted_platt');m=v['metadata'];q=r['models'][name]
        need(all(v[k]==q[k] for k in ('slope','intercept','seal_sha256')) and m['raw_checkpoint_sha256']==q['raw_checkpoint_sha256']==trained[name]['best_sha256'],'CALIBRATOR_CHECKPOINT')
        need(v['calibrator_version']=='p5-positive-affine-platt-v1' and v['method']=='positive_slope_affine_platt' and np.isfinite([v['slope'],v['intercept']]).all() and v['slope']>0 and v['optimization']['converged'] is True,'CALIBRATOR_PARAMETERS')
        need(all(m.get(k)==x for k,x in metadata.items()) and m['configuration_sha256']==conf[name],'CALIBRATOR_METADATA')
    return records
def score_probabilities(logits,records,Platt,raw_prob,verify):
    need(set(logits)==set(records)==set(SCORE_MODELS),'SCORE_MODEL_SET')
    raw={};prob={}
    for name in SCORE_MODELS:
        r=records[name];verify(r,label='frozen_targeted_platt')
        need(np.isfinite(logits[name]).all(),'LOGITS_NONFINITE')
        raw[name]=raw_prob(logits[name]);prob[name]=Platt(r['slope'],r['intercept'],r['metadata'],r['optimization']).predict_proba(logits[name])
    need(all(np.isfinite(v).all() and ((v>=0)&(v<=1)).all() for v in (*raw.values(),*prob.values())),'PROBABILITY_RANGE')
    return raw,prob
def score_table(payload,metric):
    return {name:{s:metric(payload['label'],payload[f'{s}__{name}']) for s in SCALES} for name in SCORE_MODELS}
def pool_scores(items,metric):
    need(set(items)==GRID,'POOL_GRID');parts=[];seen=set();stays=set();foldmetrics={}
    for f in (2,3,4):
        rr=[items[f,s] for s in (42,43,44)];ref=rr[0];n=len(ref['label'])
        need(all(np.array_equal(x[k],ref[k]) for x in rr for k in (*ID_KEYS,'anchor_valid')),'POOL_SEED_IDENTITY')
        sub=set(ref['subject_id']);stay=set(ref['stay_id']);need(len(stay)==n and not stays&stay and not seen&sub,'POOL_PATIENT_OVERLAP')
        seen|=sub;stays|=stay
        p={k:ref[k] for k in (*ID_KEYS,'anchor_valid')};p['fold']=np.full(n,f,dtype=np.int64)
        for scale,key in [('calibrated','p'),('raw','raw_p')]:
            p[key]=np.stack([np.stack([x[f'{scale}__{name}'] for name in SCORE_MODELS]) for x in rr])
            need(p[key].shape==(3,5,n) and np.isfinite(p[key]).all() and ((p[key]>=0)&(p[key]<=1)).all(),'POOL_SCORE_SHAPE')
        foldmetrics[str(f)]={name:{scale:metric(p['label'],p[key][:,i,:].mean(0)) for scale,key in [('calibrated','p'),('raw','raw_p')]} for i,name in enumerate(SCORE_MODELS)}
        parts.append(p)
    out={k:np.concatenate([p[k] for p in parts],axis=-1) for k in parts[0]}
    out['models']=np.asarray(SCORE_MODELS);out['seeds']=np.asarray([42,43,44])
    pop={'stays':len(out['label']),'subjects':len(seen),'deaths':int(out['label'].sum()),'invalid_anchors':int((out['anchor_valid']==0).sum())}
    pooled={name:{scale:metric(out['label'],out[key][:,i,:].mean(0)) for scale,key in [('calibrated','p'),('raw','raw_p')]} for i,name in enumerate(SCORE_MODELS)}
    return out,pop,pooled,foldmetrics
def save_checked(path,data,save):
    if path.exists():
        need(path.is_file() and not path.is_symlink() and not path.with_name(path.name+'.partial').exists(),'EXISTING_PRIVATE_PAYLOAD')
        old=arrays(path);need(set(old)==set(data) and all(np.array_equal(old[k],data[k]) for k in data),'EXISTING_PRIVATE_MISMATCH')
        return sha(path)
    return save(path,data)

def review_runs(pilot,remaining,prehash):
    out={}
    for d,keys in [(pilot,{(2,42)}),(remaining,GRID-{(2,42)})]:
        need(d['status']=='PASS' and d['aggregate_only'] is True and d['completed_contexts']==len(d['runs'])==len(keys) and {(r['fold'],r['seed']) for r in d['runs']}==keys,'REFIT_REPORT_GRID')
        need(d['runner_sha256']==REFIT_SHA and d['preflight_sha256']==prehash and d['frozen_cxr_reused'] is True and d['calibration_or_outer_evaluation'] is False and d['historical_holdout_evaluation'] is False,'REFIT_REPORT_SCOPE')
        for r in d['runs']:
            need(set(r['models'])==set(MODELS)|{'ehr','alignment'},'REFIT_MODEL_SET')
            for m in r['models'].values():
                need(1<=m['best_epoch']<=m['epochs_completed'] and all(isinstance(m[k],str) and len(m[k])==64 and all(c in '0123456789abcdef' for c in m[k]) for k in ('best_sha256','contract_sha256','history_sha256')),'REFIT_REPORT_FIELDS')
            out[r['fold'],r['seed']]=r
    need(set(out)==GRID,'REFIT_FULL_GRID');return out

def verify_completion(path,q,required,pins):
    marker=path/'complete.json';need(marker.is_file() and not marker.is_symlink() and not list(path.glob('*.partial')),'REFIT_COMPLETION')
    m=read(marker);c=m['contract'];need(m['status']=='COMPLETE' and canon(c)==q['contract_sha256'] and all(m[k]==q[k] for k in q),'REFIT_MARKER_MATCH')
    need(all(c.get(k)==v for k,v in required.items()) and 1<=m['best_epoch']<=m['epochs_completed']<=c['recipe']['epoch_limit'],'REFIT_CONTRACT')
    pin(path/'best.pt',q['best_sha256']);pins[path/'best.pt']=q['best_sha256'];pins[marker]=sha(marker)
    return c

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['T6']);p.add_argument('--approve',action='store_true')
    for n in ('repo','bundle','work','results'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args()
    try:
        need(a.approve,'OUTER_EVALUATION_APPROVAL_REQUIRED')
        need(not a.work.resolve().is_relative_to(a.repo.resolve()) and not a.results.resolve().is_relative_to(a.repo.resolve()),'REFERENCE_WRITE_BOUNDARY')
        main(a)
    except Exception as e:
        msg=str(e);safe=msg if isinstance(e,(ValueError,RuntimeError)) and msg.replace('_','').replace('.','').replace('-','').isalnum() and len(msg)<150 else 'LOCAL_REVIEW_REQUIRED'
        print('STOPPED',STAGE,type(e).__name__,safe,file=sys.stderr,flush=True);sys.exit(1)
