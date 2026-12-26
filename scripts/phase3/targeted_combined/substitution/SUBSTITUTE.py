"""T8 frozen CXR substitution; reuse T6 representations and T5 calibrators. No training, calibration fitting, or historical scoring."""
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
    need(a.approve,'SUBSTITUTION_APPROVAL_REQUIRED')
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
    STAGE='T6_T7_AUTHENTICATION'
    t6path=a.results/'T6_OUTER_EVALUATION.json';pin(t6path,T6_SHA);pins[t6path]=T6_SHA;t6=read(t6path)
    t7path=a.results/'T7_PAIRED_STATISTICS.json';pin(t7path,T7_SHA);pins[t7path]=T7_SHA;t7=read(t7path)
    need(t6['status']==t7['status']=='PASS' and t6['runner_sha256']==T6_RUNNER and t6['calibration_report_sha256']==T5_SHA and t7['T6_report_sha256']==T6_SHA and t6['reference_pooled_exact'] is True and t6['aggregate_only'] is True and t7['aggregate_only'] is True and t6['completed_contexts']==9 and t6['completed_model_contexts']==45 and t6['common_valid_anchors']==2902 and t6['common_valid_subjects']==2615,'T6_T7_SCOPE')
    need(all(t6[k] is False for k in ('historical_holdout_evaluation','weights_trained','calibration_refitted','substitution_evaluated')) and t7['historical_holdout_evaluation'] is False and t7['weights_trained'] is False and t7['bootstrap_replicates']==1999,'T6_T7_NO_LEAKAGE')
    plan=Path(__file__).resolve().parent/'PLAN.md';pin(plan,PLAN_SHA);pins[plan]=PLAN_SHA
    sp=a.bundle/'targeted_statistics.py';pin(sp,STATS_SHA);pins[sp]=STATS_SHA;stats=load('_target_stats',sp)
    need(stats.MODELS==SCORE_MODELS and stats.DRAWS==200 and stats.SEED==20261219 and stats.B==1999,'STATISTICS_PROTOCOL')
    outerpath=a.bundle/'vendor/reference/TRCG_P4E7B_OUTER_EVALUATION_V1.py'
    pin(outerpath,read(a.bundle/'SHA256.json')[str(outerpath.relative_to(a.bundle)).replace(os.sep,'/')]);outer=load('_target_outer_original',outerpath)
    tt=grid(t6);outerroot=a.work/'combined_outer_v1'
    beforepath=outerroot/'PRIVATE_before.npz';afterpath=outerroot/'PRIVATE_after.npz'
    for p,key in [(beforepath,'private_before_sha256'),(afterpath,'private_after_sha256')]:
        pin(p,t6[key]);pins[p]=t6[key];need(t7[key]==t6[key],'T7_SCORE_BIND')
    before=stats.load(beforepath);after=stats.load(afterpath);stats.same(before,after)
    need(len(after['label'])==2944 and len(set(after['subject_id']))==2648 and int(after['label'].sum())==442,'OUTER_POPULATION')
    need(all(np.isin(z['anchor_valid'],[0,1]).all() for z in (before,after)) and int(before['anchor_valid'].sum())==2904 and int(after['anchor_valid'].sum())==2902,'ANCHOR_COUNTS')
    common=(before['anchor_valid']==1)&(after['anchor_valid']==1);need(int(common.sum())==2902 and len(set(after['subject_id'][common]))==2615,'COMMON_SUPPORT')
    # Rebind original donor map chain through the original pinned score report.
    STAGE='ORIGINAL_MAP_CHAIN'
    priorwork=repo/'p4e1/generated/p12-p15-draft-v1'
    priorreports=a.results.parent/'TRCG_Phase3_Results/P12_P15_DRAFT_V1'
    scorepath=priorreports/'score.json';pin(scorepath,PRIOR_SCORE_SHA);pins[scorepath]=PRIOR_SCORE_SHA
    score=read(scorepath);need(score['status']=='PASS' and score['stage']=='score' and score['implementation']==PRIOR_IMPLEMENTATION,'PRIOR_SCORE_REPORT')
    mapsha=score['input_reports']['maps'];mappath=priorreports/'maps.json';pin(mappath,mapsha);pins[mappath]=mapsha
    mapreport=read(mappath);need(mapreport['status']=='PASS' and mapreport['stage']=='maps' and mapreport['implementation']==PRIOR_IMPLEMENTATION and mapreport['assignments_per_condition']==200,'PRIOR_MAP_REPORT')
    oldmapidx={(r['fold'],r['condition']):r for r in mapreport['records'] if r['support']=='primary'};need(set(oldmapidx)=={(f,c) for f in (2,3,4) for c in CONDITIONS},'PRIOR_MAP_GRID')
    for f,c in sorted(oldmapidx):
        p=priorwork/f'map_{f}_primary_{c}.npz';pin(p,oldmapidx[f,c]['sha256']);pins[p]=oldmapidx[f,c]['sha256']
    # Authenticate all representation and prediction shards before any scoring.
    rep={};scores={}
    for f,s in sorted(GRID):
        r=tt[f,s];need(r['calibrator_bundle_sha256']==calreports[f,s]['calibrator_bundle_sha256'],'T6_CALIBRATOR_LINK')
        rp=outerroot/f'PRIVATE_representations_f{f}_s{s}.npz';pp=outerroot/f'fold{f}_seed{s}.npz'
        pin(rp,r['representation_payload_sha256']);pin(pp,r['prediction_payload_sha256']);pins[rp]=r['representation_payload_sha256'];pins[pp]=r['prediction_payload_sha256']
        x=arrays(rp);p=arrays(pp);fusion.verify_arrays(x);mask=after['fold']==f
        need(all(np.array_equal(x[k],p[k]) and np.array_equal(p[k],after[k][mask]) for k in ('stay_id','subject_id','label','anchor_valid')),'REPRESENTATION_IDENTITY')
        for i,name in enumerate(SCORE_MODELS):
            need(np.array_equal(p[f'calibrated__{name}'],after['p'][s-42,i,mask]),'T6_SEED_SCORE_PARITY')
        need(len(p['label'])==r['stays'] and int(p['anchor_valid'].sum())==r['valid_anchors'],'T6_SHARD_COUNTS')
        rep[f,s]=rp;scores[f,s]=pp
    out=s1.ensure_dir(a.work/'combined_substitution_v1');maprecords=[];maps={}
    with s1.writer_lock(a.work/'refit_models'),s1.writer_lock(calroot),s1.writer_lock(outerroot),s1.writer_lock(out):
        # Use original exact age and patient order from authenticated reference tensor DB.
        STAGE='COMMON_DONOR_MAPS'
        from fractions import Fraction
        for f in (2,3,4):
            mask=after['fold']==f;sub=after['subject_id'][mask];oldvalid=before['anchor_valid'][mask].astype(bool);valid=common[mask]
            db=root/f'fold{f}'/'tensors.sqlite3';h=tm[f,42]['fold_tensor_database_sha256'];pin(db,h);pins[db]=h
            need(not any(Path(str(db)+tail).exists() for tail in ('-wal','-journal','-shm')),'REFERENCE_SQLITE_SIDECAR')
            with closing(g.open_db(db)) as conn:rows=conn.execute("SELECT stay_id,subject_id,label,anchor_valid,cxr_elapsed_num,cxr_elapsed_den FROM tensors WHERE role='outer_evaluation' ORDER BY ordinal").fetchall()
            for j,k in enumerate(('stay_id','subject_id','label','anchor_valid')):need(np.array_equal(np.asarray([r[j] for r in rows]),before[k][mask]),'ORIGINAL_MAP_ORDER')
            age=np.array([float((172800-Fraction(int(r[4]),int(r[5])))/3600) for r in rows],np.float32)
            need(np.isfinite(age).all() and ((age>=0)&(age<=48)).all(),'ORIGINAL_MAP_AGE')
            for s in (42,43,44):
                ar=arrays(rep[f,s]);need(np.array_equal(age,ar['cxr_age']),'AGE_UNCHANGED_ACROSS_VERSIONS')
            # Two affected folds require new draws; fold 4 retains exact original arrays.
            for cond in CONDITIONS:
                oldpath=priorwork/f'map_{f}_primary_{cond}.npz';oldmap=arrays(oldpath)
                check_map(oldmap,sub,age,oldvalid,cond)
                changed=not np.array_equal(valid,oldvalid)
                path=out/f'map_{f}_{cond}.npz';receipt=path.with_suffix('.json')
                binding={'runner_sha256':sha(__file__),'T6_sha256':T6_SHA,'old_map_sha256':oldmapidx[f,cond]['sha256'],'fold':f,'condition':cond,'support_changed':changed}
                if receipt.exists():
                    mr=read(receipt);need(mr['binding']==binding,'MAP_RECEIPT_BINDING');pin(path,mr['sha256']);newmap=arrays(path)
                else:
                    need(not path.exists(),'MAP_ORPHAN_REVIEW')
                    newmap=stats.donor_maps(sub,age,valid,f,cond,old=None if changed else oldmap)
                    mh=outer.save_private(path,newmap);atomic(receipt,{'binding':binding,'sha256':mh})
                check_map(newmap,sub,age,valid,cond)
                if not changed:need(all(np.array_equal(newmap[k],oldmap[k]) for k in ('recipients','donors')),'UNCHANGED_MAP_EXACT_REUSE')
                else:need(f in (2,3),'UNEXPECTED_CHANGED_FOLD')
                pins[path]=sha(path);pins[receipt]=sha(receipt);maps[f,cond]=path
                ix=newmap['recipients'];donors=newmap['donors'];gaps=np.abs(age[ix][None,:]-age[donors])
                maprecords.append({'fold':f,'condition':cond,'strategy':'regenerated_same_seeded_protocol' if changed else 'exact_original_assignments_reused','recipients':len(ix),'assignments':len(donors),'distinct_assignments':len(np.unique(donors,axis=0)),'mean_gap_hours':float(gaps.mean()),'max_gap_hours':float(gaps.max()),'original_map_sha256':oldmapidx[f,cond]['sha256'],'map_payload_sha256':pins[path]})
                print('MAP_COMPLETE',f,cond,flush=True)
        # Authentication and matched parity use T6 saved representations; no EHR encoding.
        runs=[];shards={}
        for f,s in sorted(GRID):
            STAGE=f'MODELS_f{f}_s{s}'
            rt,ctx,compat,frame,cache,cr=contexts[f,s];m=trained[f,s]['models'];req=contracts[f,s]
            pin(rep[f,s],tt[f,s]['representation_payload_sha256']);pin(scores[f,s],tt[f,s]['prediction_payload_sha256'])
            arr=arrays(rep[f,s]);payload=arrays(scores[f,s]);fusion.verify_arrays(arr)
            dest=a.work/'refit_models'/f'fold{f}'/f'seed{s}'
            ehr=api.EHRMortality(vocabs[f]);al=api.AlignmentProjectors();cxr=CXRMortality(None)
            cal.load_best(s1,dest/'ehr',m['ehr'],ehr,req['ehr'],pins);cal.load_best(s1,dest/'alignment',m['alignment'],al,req['alignment'],pins)
            load_completed_checkpoint(compat,component='cxr_encoder',model=cxr,supervised=True);cxr.requires_grad_(False).eval()
            dep={'ehr_head_state':s1.state_cpu(ehr.head),'cxr_head_state':s1.state_cpu(cxr.head),'alignment_state':s1.state_cpu(al),'ehr_head':copy.deepcopy(ehr.head).cpu(),'alignment':copy.deepcopy(al).cpu(),'clinical_dim':10,'quality_dim':10}
            models={}
            for n in MODELS:
                model=fusion.build_model(fapi,n,s,dep,torch.device('cpu'));cal.load_best(s1,dest/n,m[n],model,req[n],pins);models[n]=model
            del ehr,al,cxr,dep;torch.cuda.empty_cache()
            records=bundles[f,s];calibrators={n:PlattCalibrator(records[n]['slope'],records[n]['intercept'],records[n]['metadata'],records[n]['optimization']) for n in MODELS}
            ix=arrays(maps[f,'random'])['recipients'];base={k:v[ix] for k,v in arr.items()}
            saved=np.stack([payload[f'calibrated__{n}'][ix] for n in SCORE_MODELS])
            def predict(donor):
                b=replace_image(base,arr,donor)
                pred=[saved[0]]
                for n in SCORE_MODELS[1:]:
                    z=outer.fusion_logits(models[n],fusion.features(fapi,n,b));pred.append(calibrators[n].predict_proba(z))
                result=np.stack(pred);need(result.shape==(5,len(ix)) and np.isfinite(result).all() and ((result>=0)&(result<=1)).all(),'SUBSTITUTION_PROBABILITY')
                return result
            own=predict(ix);error=float(np.max(np.abs(own-saved)));need(error<=1e-6,'MATCHED_SUBSET_FORWARD_PARITY')
            for cond in CONDITIONS:
                STAGE=f'SUBSTITUTION_f{f}_s{s}_{cond}'
                mapfile=maps[f,cond];pin(mapfile,pins[mapfile]);d=arrays(mapfile);need(np.array_equal(d['recipients'],ix),'CONDITION_SUPPORT')
                path=out/f'PRIVATE_scores_f{f}_s{s}_{cond}.npz';receipt=path.with_suffix('.json')
                bind={'runner_sha256':sha(__file__),'T6_sha256':T6_SHA,'map_sha256':pins[mapfile],'representation_sha256':tt[f,s]['representation_payload_sha256'],'matched_prediction_sha256':tt[f,s]['prediction_payload_sha256'],'calibrator_bundle_sha256':tt[f,s]['calibrator_bundle_sha256'],'checkpoints':{n:m[n]['best_sha256'] for n in (*SCORE_MODELS,'alignment')},'fold':f,'seed':s,'condition':cond}
                if receipt.exists():
                    rc=read(receipt);need(rc['binding']==bind,'SHARD_RECEIPT_CONFLICT');pin(path,rc['sha256']);data=arrays(path)
                else:
                    need(not path.exists(),'SHARD_ORPHAN_REVIEW')
                    p=np.empty((201,5,len(ix)),dtype=np.float64);p[0]=own
                    for j,donor in enumerate(d['donors'],1):
                        p[j]=predict(donor)
                        if j%50==0:print('DONOR_DRAWS',f,s,cond,j,'/ 200',flush=True)
                    data={'p':p,'ix':ix};hh=outer.save_private(path,data);atomic(receipt,{'binding':bind,'sha256':hh})
                validate_shard(data,ix,own,saved[0]);pins[path]=sha(path);pins[receipt]=sha(receipt);shards[f,s,cond]=path
                runs.append({'fold':f,'seed':s,'condition':cond,'recipients':len(ix),'donor_draws':200,'matched_forward_max_abs_error':error,'map_sha256':pins[mapfile],'score_sha256':pins[path]})
                print('SUBSTITUTION_CONTEXT_COMPLETE',f,s,cond,flush=True)
            need(require_context(rt).metadata==ctx.metadata,'REFERENCE_CONTEXT_CHANGED')
            del arr,payload,models,calibrators,base,saved,own,data
        STAGE='AGGREGATE_INFERENCE'
        need(len(shards)==18,'SUBSTITUTION_SHARD_GRID')
        result_arrays={}
        for cond in CONDITIONS:
            parts=[]
            for f in (2,3,4):
                mask=after['fold']==f;ix=arrays(maps[f,cond])['recipients'];p=np.stack([arrays(shards[f,s,cond])['p'] for s in (42,43,44)])
                need(p.shape==(3,201,5,len(ix)),'SUBSTITUTION_POOLED_SHAPE')
                parts.append({'p':p,**{k:after[k][mask][ix] for k in ('stay_id','subject_id','fold','label')}})
            q={k:np.concatenate([x[k] for x in parts],axis=-1) for k in parts[0]};q['models']=np.asarray(SCORE_MODELS);q['seeds']=np.asarray([42,43,44])
            need(len(q['label'])==2902 and len(set(q['subject_id']))==2615 and all(np.array_equal(q[k],after[k][common]) for k in ('stay_id','subject_id','fold','label')),'POOLED_COMMON_IDENTITY')
            path=out/f'PRIVATE_pooled_{cond}.npz';pins[path]=save_checked(path,q,outer.save_private);result_arrays[cond]=stats.load(path,sub=True)
        result=stats.substitution(result_arrays['random'],result_arrays['age_matched'])
        need(result['support_stays']==2902 and result['patient_clusters']==2615 and len(result['tests'])==9 and len(result['descriptive'])==10,'SUBSTITUTION_RESULT_INVENTORY')
        for p,h in pins.items():pin(p,h)
        old.verify_protected(repo)
        final={**result,'status':'PASS','aggregate_only':True,'protocol':'targeted-combined-v1','classification':'retrospective_development_sensitivity_not_independent_external_test','runner_sha256':sha(__file__),'T6_report_sha256':T6_SHA,'T7_report_sha256':T7_SHA,'calibration_report_sha256':T5_SHA,'statistics_sha256':STATS_SHA,'interpretation_plan_sha256':PLAN_SHA,'original_score_report_sha256':PRIOR_SCORE_SHA,'original_map_report_sha256':mapsha,'anchor_support_by_fold':t6['anchor_support_by_fold'],'maps':maprecords,'runs':runs,'completed_model_contexts':45,'completed_condition_contexts':18,'bootstrap_replicates':1999,'confidence_interval':'nominal 95% percentile, not simultaneous','substitution_fields':['cxr embedding','cxr prediction entropy'],'recipient_fields_unchanged':['EHR representations','EHR quality','anchor validity','recorded recipient image age'],'private_pooled_score_hashes':{cond:pins[out/f'PRIVATE_pooled_{cond}.npz'] for cond in CONDITIONS},'reference_substitution_repeated':False,'reference_comparison_limitation':'earlier reference substitution used 2904 anchors and a larger comparator family; changed support and regenerated donor assignments preclude a direct paired pre/post substitution contrast','no_training_or_calibration_refit':True,'historical_holdout_evaluation':False}
        atomic(a.results/'T8_SUBSTITUTION.json',final)
    print('UPLOAD:',a.results/'T8_SUBSTITUTION.json',flush=True)

T6_SHA='c76b91b4f8ce31387fe5b92b88255380f16735ec04fbe2813f1622d0dfe42c7d'
T7_SHA='fab52951727391e3dfbfbd4b3def871875597cfbfd5e02b42fe015ffd37c03a0'
T6_RUNNER='81e03113593ce518eecb70f1af80b05d973f1c9475d245fe53619a532f12d522'
STATS_SHA='ee2191639cf9a86a44f48f7c82e958c5055afa4e41f03026e52de7e38c651c76'
PLAN_SHA='1e55174b09f7390820030bfe065d2a5afef32adbb353679d6e9e81c7043cd61e'
PRIOR_SCORE_SHA='3d4219780da8304d69d69152d174013400964738ca28118de0b12fcde27da6b7'
PRIOR_IMPLEMENTATION='0136c1296659dbb97626db15bf51e14fa4e643b2c9c8ebd81122df1d11f8ab58'
CONDITIONS=('random','age_matched')
def check_map(q,sub,age,valid,condition,draws=200):
    need(condition in CONDITIONS and set(q)=={'recipients','donors'},'MAP_SCHEMA')
    ix=q['recipients'];d=q['donors'];expected=np.flatnonzero(valid)
    need(np.issubdtype(ix.dtype,np.integer) and np.issubdtype(d.dtype,np.integer) and np.array_equal(ix,expected) and len(ix)>1 and d.shape==(draws,len(ix)),'MAP_SHAPE_SUPPORT')
    need((d>=0).all() and (d<len(sub)).all(),'MAP_BOUNDS')
    need(np.all(np.sort(d,axis=1)==ix[None,:]) and np.all(sub[d]!=sub[ix][None,:]),'MAP_CROSS_PATIENT_BIJECTION')
    if condition=='age_matched':need(np.all(np.abs(age[d]-age[ix][None,:])<=2.0),'MAP_AGE_CALIPER')
def replace_image(base,arr,donor):
    # Original controlled substitution protocol keeps recipient image age, EHR,
    # quality and anchor validity. Donor supplies embedding and entropy only.
    return {**base,'cxr':arr['cxr'][donor],'cxr_prediction_entropy':arr['cxr_prediction_entropy'][donor]}
def validate_shard(data,ix,own,ehr,draws=200):
    need(set(data)=={'p','ix'} and np.array_equal(data['ix'],ix),'SHARD_SUPPORT')
    p=data['p'];need(p.shape==(draws+1,5,len(ix)) and np.isfinite(p).all() and ((p>=0)&(p<=1)).all(),'SHARD_PROBABILITIES')
    need(np.array_equal(p[0],own) and np.array_equal(p[:,0,:],np.broadcast_to(ehr,p[:,0,:].shape)),'SHARD_MATCHED_OR_EHR_INVARIANCE')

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
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['T8']);p.add_argument('--approve',action='store_true')
    for n in ('repo','bundle','work','results'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args()
    try:
        need(a.approve,'SUBSTITUTION_APPROVAL_REQUIRED')
        need(not a.work.resolve().is_relative_to(a.repo.resolve()) and not a.results.resolve().is_relative_to(a.repo.resolve()),'REFERENCE_WRITE_BOUNDARY')
        main(a)
    except Exception as e:
        msg=str(e);safe=msg if isinstance(e,(ValueError,RuntimeError)) and msg.replace('_','').replace('.','').replace('-','').isalnum() and len(msg)<150 else 'LOCAL_REVIEW_REQUIRED'
        print('STOPPED',STAGE,type(e).__name__,safe,file=sys.stderr,flush=True);sys.exit(1)
