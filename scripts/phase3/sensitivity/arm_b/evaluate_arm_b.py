#!/usr/bin/env python3
"""P11E Arm B: compare original frozen predictions with 4 masked-alignment fusion heads.
Uses the original reference EHR tensor roles and EHR/CXR encoders, and reuses all
unaffected original predictions. No fitting, model selection or historical access.
"""
from __future__ import annotations
import argparse,copy,hashlib,importlib.util,json,sys,traceback,os,math
from pathlib import Path
from types import SimpleNamespace
from contextlib import closing
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
STAGE='setup'
BALIGN='f0c85e3d7874d5a10869ee543e216990b5ac33b99065c2681a982cfc3c2a98aa'
BFUSION='e5b5db9599709a80509009c00e0167eb0babc2ba8e5e959cbee48d1599bb5905'
BCAL='2c665d05257a9739a8dc6e38c2aa07a014d5b761a091394d7c43764ee7e8fd3f'
BALIGN_RUNNER='834b4ac4e5e4a5cb633dd7345d484569541cc5ae921a9f3ab4381afb81bb5e7b'
BFUSION_RUNNER='e62e97a0370e29dd86903f8c00e88eeff10d6f56ce316728eac7ebd5f27cb33d'
BCAL_RUNNER='d3718967acb4d8c3d395ec8c830ee877be03d1b8e785eabeff979b4b305951cf'
ORIGINAL_SOURCE='91ba9f21ae6ce042647119d870008b695f8028784fc9549cc37009233a94ca0b'
METRIC_SOURCE='8f7192ed31a46a96c808db5c70c845de9aeaaa9189f9e5dbe4614867f4a452f3'
BMODELS=('safe_trcg','p4_null_w','p4_a_w','p5_null_u')
GRID={(f,s) for f in (2,3,4) for s in (42,43,44)}

def need(v,tag):
    if not v:raise RuntimeError(tag)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as fh:
        for b in iter(lambda:fh.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def pin(p,h):
    p=Path(p);need(p.is_file() and not p.is_symlink() and sha(p)==h,'PIN_MISMATCH');return p
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def load(name,p,h):
    pin(p,h);spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
def idx(a):
    d={(r['fold'],r['seed']):r for r in a};need(len(a)==len(d)==9 and set(d)==GRID,'CONTEXT_GRID');return d

def verify_aggregates(dl):
    res=dl/'TRCG_Phase3_Results';paths=[res/'p11e_arm_b_alignment_aggregate_v1.json',res/'p11e_arm_b_fusion_aggregate_v1.json',res/'p11e_arm_b_calibration_aggregate_v1.json']
    for p,h in zip(paths,(BALIGN,BFUSION,BCAL)):pin(p,h)
    a,f,c=map(read,paths)
    need(all(x['status']=='COMPLETE' and x['aggregate_only'] and x['completed_contexts']==9 for x in (a,f,c)),'UPSTREAM_NOT_COMPLETE')
    need(a['runner_sha256']==BALIGN_RUNNER and f['runner_sha256']==BFUSION_RUNNER and c['runner_sha256']==BCAL_RUNNER,'SOURCE_LINEAGE')
    need(f['alignment_aggregate_sha256']==BALIGN and c['alignment_aggregate_sha256']==BALIGN and c['fusion_aggregate_sha256']==BFUSION,'AGGREGATE_LINEAGE')
    need(a['same_subject_masking'] and f['same_subject_masking'] and not a['unit_repairs'] and not f['unit_repairs'],'ARM_B_ONLY')
    need(set(f['models'])==set(c['models'])==set(BMODELS) and f['completed_training_stages']==c['completed_calibration_fits']==36,'MODEL_FIT_GRID')
    ar,fr,cr=(idx(x['runs']) for x in (a,f,c));need(c['logical_calibration_stays']==7065,'CAL_POPULATION')
    for key in GRID:
        x,y,z=ar[key],fr[key],cr[key]
        need(y['alignment_best_sha256']==x['best_sha256'] and y['ehr_best_sha256']==x['ehr_best_sha256'] and y['cxr_checkpoint_sha256']==x['cxr_checkpoint_sha256'],'ALIGNMENT_LINEAGE')
        need(x['representation_sha256']==y['representation_sha256'],'REPRESENTATION_LINEAGE')
        need(set(z['models'])==set(y['models'])==set(BMODELS) and z['role_counts']['stays']==785,'CAL_GRID')
        for n in BMODELS:
            q=y['models'][n];t=z['models'][n];need(q['best_sha256']==t['raw_checkpoint_sha256'] and 1<=q['best_epoch']<=q['epochs_completed']<=30 and (q['epochs_completed']==30 or q['epochs_completed']-q['best_epoch']==6),'FUSION_CKPT')
            need(t['slope']>0 and np.isfinite([t['slope'],t['intercept']]).all(),'CAL_PARAMETERS')
    return a,f,c,ar,fr,cr

def verified_outer_cxr_inputs(al, base, cr, rr, ds, j):
    """Full development-outer CXR replay: original P4E7B protocol, not fit/monitor."""
    role='outer_evaluation'
    q=cr['roles'][role]
    r=rr['roles'][role]
    need(cr['cxr_checkpoint_sha256']==rr['cxr_checkpoint_sha256'],'CXR_CHECKPOINT_BINDING')
    need(q['explicit_p4_checkpoint_binding'] is False and r['mode']=='full'
         and r['rows']==r['joint_exact_rows']==len(ds.rows)
         and r['max_embedding_abs_error']==r['max_entropy_abs_error']==0
         and r['reference_representation_sha256']==q['cxr_representation_sha256'],
         'CXR_OUTER_REPLAY_BINDING')
    cp=base/'context/b2/cxr_encoder'
    vp=base/'representations/outer_evaluation.npz'
    marker=vp.with_suffix('.complete.json')
    pins={cp/'best.pt':cr['cxr_checkpoint_sha256'],
          cp/'complete.json':cr['cxr_checkpoint_completion_sha256'],
          cp/'p5.complete.json':cr['cxr_checkpoint_wrapper_sha256'],
          vp:q['cxr_representation_sha256'],marker:q['cxr_completion_sha256']}
    for f,h in pins.items():pin(f,h)
    ids=[(str(x[0]),str(x[1]),int(x[2])) for x in ds.rows]
    with np.load(vp,allow_pickle=False) as z:
        visual=j.cxr_fields(z,ids)
    need(len(visual)==len(ds.rows),'OUTER_VISUAL_COUNT')
    for f,h in pins.items():pin(f,h)
    return visual,pins

def main():
    global STAGE
    p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--downloads',type=Path,required=True);p.add_argument('--mode',choices=('preflight','run'),required=True);p.add_argument('--approve-arm-b-outer-only',action='store_true');args=p.parse_args()
    need(args.approve_arm_b_outer_only==(args.mode=='run'),'EXECUTION_SCOPE')
    repo=args.repo.resolve(strict=True);dl=args.downloads.resolve(strict=True);results=dl/'TRCG_Phase3_Results';device=torch.device('cuda:0');need(torch.cuda.is_available(),'CUDA_REQUIRED')
    STAGE='aggregate_authentication';ba,bf,bc,ar,fr,cr=verify_aggregates(dl)
    apkg=dl/'TRCG_P11E_ARM_A_EHR_TRAINING_V11';fpkg=dl/'TRCG_P11E_ARM_A_FUSION_V1';bpkg=dl/'TRCG_P11E_ARM_B_ALIGNMENT_V1'
    # Original exact and locally authenticated code. No model code is reimplemented.
    STAGE='source_authentication';fw=load('_arm_b_orig_fusion_wrapper',fpkg/'train_arm_a_fusion.py','904af600749bb8850ac3b466be805d0ff9198cef6efb4a308031ebc6ccf5e2b1')
    al=load('_arm_b_original_align_adapter',dl/'TRCG_P11E_ARM_A_ALIGNMENT_V1.py',fw.ALIGNMENT_RUNNER)
    fu=load('_arm_b_orig_fusion',fpkg/'TRCG_P4E6_FUSION_RUNNER_V1.py',fw.FUSION_SOURCE)
    old=load('_arm_b_old_alignment',bpkg/'train_arm_b.py',BALIGN_RUNNER)
    outer=load('_arm_b_orig_outer',HERE/'TRCG_P4E7B_OUTER_EVALUATION_V1.py',ORIGINAL_SOURCE)
    e=al.load(apkg/'train_arm_a_ehr.py');state=e.inputs(SimpleNamespace(repo=repo,source=apkg/'source',results=results));repo,results,pins,_,s1,core,j,g,api,material,runs,orig,armaroot,ref=state
    from p5.production_context import production_run_root
    from p5.hashing import verify_record_seal,ordered_string_hash,seal_record
    from p5.calibration import PlattCalibrator,raw_probabilities
    from src.models.trcg_encoders import CXRMortality
    # Original complete outer output is immutable input, not an evaluation target.
    base=repo/'p4e1/generated/corrected-availability-v1';oldstage=base/'stage1-training-v1';referenceouter=base/'stage4-outer-evaluation-v1';originalresult=read(referenceouter/'evaluation.complete.json')
    need(originalresult['status']=='OUTER_EVALUATION_COMPLETE' and originalresult['source_sha256']==ORIGINAL_SOURCE and originalresult['population']=={'stays':2944,'subjects':2648,'deaths':442,'invalid_anchors':40} and len(originalresult['runs'])==9,'ORIGINAL_OUTER_AUTHORITY')
    originalruns=idx(originalresult['runs'])
    historic_ref=originalresult['pooled']['safe_trcg']['calibrated']
    for name,expected in (('auroc',0.798013173),('auprc',0.436433314),('brier',0.105104511),('log_loss',0.345532096)):
        need(abs(float(historic_ref[name])-expected)<2e-6,'REFERENCE_METRIC_MISMATCH')
    # Recovered original Stage1 checkpoint inventory from exact pinned source export.
    prior=[]
    for n,h in [('task1_p4e5d_stage1_pilot_f2_s42_v1.json','0d307d2a4a49890e11b9ce0e5e30dfdb7cd1c0e978a95bcb0ca934d7cc2f42c5'),('task1_p4e5d_stage1_remaining_v1.json','c9c8a4702a20cf6b3753e16edcc9ac321764144b887106d544dc36a1bd5152ba')]:
        pp=pin(bpkg/n,h);prior+=read(pp)['runs']
    originalprior=idx(prior)
    cr0,rr0=[al.proof(n,dl,repo) for n in al.PROOFS];cm,rm=fw.index(cr0['runs']),fw.index(rr0['runs']);need(cr0['status']==rr0['status']=='PASS' and rr0['outer_joint_exact_rows']==8832,'CXR_PROVENANCE')
    mp=pin(repo/'p4/evaluation_statistics.py',METRIC_SOURCE);module=load('_arm_b_metric',mp,METRIC_SOURCE)
    def metric(y,v):
        z=module.metric_values(np.asarray(y,dtype=np.int64),np.asarray(v,dtype=np.float64));return {k:float(z[k]) for k in ('auroc','auprc','brier','log_loss')}
    outroot=repo/'phase3_p11e_arm_b_v1/private_outer_evaluation_v1';outroot.mkdir(parents=True,exist_ok=True)
    pre=results/'p11e_arm_b_outer_preflight_v1.json';output=results/'p11e_arm_b_outer_evaluation_aggregate_v1.json';basebind={'scope':'arm_b_development_outer_evaluation_only','alignment_aggregate_sha256':BALIGN,'fusion_aggregate_sha256':BFUSION,'calibration_aggregate_sha256':BCAL,'original_outer_source_sha256':ORIGINAL_SOURCE,'metric_source_sha256':METRIC_SOURCE,'original_outer_result_sha256':sha(referenceouter/'evaluation.complete.json'),'runner_sha256':sha(__file__),'environment':bc['environment']}
    need(s1.environment(device)==bc['environment']==bf['environment'],'ENVIRONMENT_MISMATCH')
    from p5.production_artifacts import verify_stage_completion
    from p5.production_execution import _completion_contract
    from p5.production_runtime import build_authorized_runtime,require_context
    from p5.production_execution import _compat_context
    STAGE='metadata_preflight';records={};rowsbyfold={}
    for fold in (2,3,4):
        with closing(g.open_db(ref/f'fold{fold}'/'tensors.sqlite3')) as cdb:
            rs=cdb.execute('SELECT stay_id,subject_id,label FROM tensors WHERE role=? ORDER BY ordinal',('outer_evaluation',)).fetchall()
        rowsbyfold[fold]=rs
        need(len(rs)==(980 if fold==3 else 982),'ORIGINAL_OUTER_ROLE')
        for seed in (42,43,44):
            key=(fold,seed);b=cr[key];origc=orig[key];need(b['role_counts']==origc['roles']['calibration'],'CALIBRATION_ROLE_IDENTITY')
            dest=repo/'phase3_p11e_arm_b_v1/private_calibration_v1'/f'fold{fold}'/f'seed{seed}'/'calibrators.json'
            pin(dest,b['bundle_sha256']);z=read(dest);verify_record_seal(z,label='arm_b_calibration_bundle');need(z['cxr_entropy_max_abs_error']==b['cxr_entropy_max_abs_error'] and set(z['calibrators'])==set(BMODELS),'CALIBRATION_BUNDLE')
            for n,v in z['calibrators'].items():
                verify_record_seal(v,label='arm_b_platt');m=v['metadata'];q=b['models'][n]
                need(v['slope']==q['slope'] and v['intercept']==q['intercept'] and v['seal_sha256']==q['seal_sha256'] and m['raw_checkpoint_sha256']==q['raw_checkpoint_sha256'] and v['slope']>0 and v['optimization']['converged'] and m['fit_role']=='calibration' and m['record_count']==785 and not m['outer_evaluation_accessed'],'CALIBRATOR_BINDING')
            records[key]=z['calibrators']
            pp=referenceouter/f'fold{fold}_seed{seed}.npz';pin(pp,originalruns[key]['prediction_payload_sha256'])
            if args.mode=='preflight':print(f'P11E_ARM_B_OUTER_BIND_PASS fold={fold} seed={seed}',flush=True)
    if args.mode=='preflight':
        STAGE='synthetic_outer';fapi=fu.import_fusion_api();checks=outer.synthetic(api,core,g,fu,fapi,device,metric)
        need(checks==outer.CHECKS,'SYNTHETIC_OUTER_FAILED')
        if pre.exists():need(read(pre)=={**basebind,'status':'PASS','checks':checks},'PREFLIGHT_REUSE_CONFLICT')
        else:e.write_once(pre,{**basebind,'status':'PASS','checks':checks})
        print('P11E_ARM_B_OUTER_PREFLIGHT_PASS',flush=True);return
    need(pre.exists() and read(pre)=={**basebind,'status':'PASS','checks':outer.CHECKS},'PREFLIGHT_REQUIRED')
    STAGE='clinical_outer';fapi=fu.import_fusion_api();j.os=fw.JournalOS();items=[];finished=[]
    with s1.writer_lock(outroot):
        for fold in (2,3,4):
            with closing(g.open_db(ref/f'fold{fold}'/'tensors.sqlite3')) as db:
                ds=outer.OuterDataset(db,'outer_evaluation',rowsbyfold[fold],g.unpack_tensor)
            for seed in (42,43,44):
                key=(fold,seed);q=ar[key];f=fr[key];cal=cr[key];oldrun=originalprior[key];orun=originalruns[key];tag=f'fold{fold}_seed{seed}'
                STAGE='outer_'+tag;path=outroot/(tag+'.npz');mark=outroot/(tag+'.json')
                if not mark.exists():
                    need(not path.exists() and not Path(str(path)+'.partial').exists(),'PARTIAL_REVIEW_REQUIRED')
                    basepred=referenceouter/(tag+'.npz')
                    with np.load(basepred,allow_pickle=False) as z:pred={k:z[k].copy() for k in z.files}
                    need(set(pred)=={'stay_id','subject_id','label','anchor_valid'}|{x+'__'+n for x in ('raw','calibrated') for n in outer.ALL_MODELS},'REFERENCE_FIELDS')
                    need(list(zip(pred['stay_id'].astype(str),pred['subject_id'].astype(str),pred['label'].astype(int)))==[(str(a),str(b),int(c)) for a,b,c in rowsbyfold[fold]],'REFERENCE_IDENTITY')
                    originalroot=oldstage/f'fold{fold}'/f'seed{seed}';vocab=read(ref/f'fold{fold}'/f'seed{seed}'/'ehr_preprocessor.json')['categorical_vocab'];api.configure_reproducibility(seed,device=device)
                    ehr,_=old.completed_original(s1,originalroot/'ehr',oldrun['ehr'],api.EHRMortality(vocab).to(device))
                    alignment=api.AlignmentProjectors().to(device)
                    alroot=repo/'phase3_p11e_arm_b_v1/private_alignment_v1'/f'fold{fold}'/f'seed{seed}'/'alignment';pin(alroot/'best.pt',q['best_sha256']);complete=read(alroot/'complete.json');need(complete['contract_sha256']==q['contract_sha256'] and fw.canon(complete['contract'])==q['contract_sha256'],'MASKED_ALIGNMENT_COMPLETION');r=s1.finished(alroot,complete['contract'],alignment);need(r is not None and r['best_sha256']==q['best_sha256'],'MASKED_ALIGNMENT_RELOAD')
                    visual,localpins=verified_outer_cxr_inputs(al,production_run_root(outer_fold=fold,seed=seed),cm[key],rm[key],ds,j)
                    cp=production_run_root(outer_fold=fold,seed=seed)/'context/b2/cxr_encoder/best.pt';pin(cp,q['cxr_checkpoint_sha256']);cxr=CXRMortality(None);payload=torch.load(cp,map_location='cpu',weights_only=True);cxr.load_state_dict(payload['model'],strict=True);cxr.requires_grad_(False).eval()
                    arr=al.build_rep(outer,api,ehr,ds,visual,device,tag);al.check_rep(arr,ds,visual);fu.verify_arrays(arr)
                    dep={'ehr_head_state':s1.state_cpu(ehr.head),'cxr_head_state':s1.state_cpu(cxr.head),'alignment_state':s1.state_cpu(alignment),'ehr_head':copy.deepcopy(ehr.head).cpu(),'alignment':copy.deepcopy(alignment).cpu(),'clinical_dim':10,'quality_dim':10}
                    for n in BMODELS:
                        model=fu.build_model(fapi,n,seed,dep,torch.device('cpu'));row=f['models'][n];modelpath=repo/'phase3_p11e_arm_b_v1/private_fusion_v1'/f'fold{fold}'/f'seed{seed}'/n
                        contract=outer.load_best(s1,modelpath,row,model,{},localpins)
                        need(contract.get('fold')==fold and contract.get('seed')==seed and contract.get('model')==n and (contract.get('alignment_best_sha256',q['best_sha256'])==q['best_sha256']),'FUSION_DEPENDENCY')
                        logits=outer.fusion_logits(model,fu.features(fapi,n,arr));v=records[key][n];prob=raw_probabilities(logits);pc=PlattCalibrator(v['slope'],v['intercept'],v['metadata'],v['optimization']).predict_proba(logits)
                        need(np.isfinite(prob).all() and np.isfinite(pc).all() and len(prob)==len(ds) and ((prob>=0)&(prob<=1)).all() and ((pc>=0)&(pc<=1)).all(),'PROBABILITY_BOUND')
                        pred['raw__'+n]=prob;pred['calibrated__'+n]=pc
                    # Critical negative control: all six unaffected models must match original bytes.
                    for n in (set(outer.ALL_MODELS)-set(BMODELS)):
                        for scale in ('raw','calibrated'):
                            with np.load(basepred,allow_pickle=False) as z:need(np.array_equal(z[scale+'__'+n],pred[scale+'__'+n]),'UNCHANGED_MODEL')
                    h=outer.save_private(path,pred);e.write_once(mark,seal_record({'binding':{**basebind,'fold':fold,'seed':seed,'calibration_bundle_sha256':cal['bundle_sha256'],'original_prediction_sha256':orun['prediction_payload_sha256']},'payload_sha256':h}))
                    del ehr,alignment,cxr,arr,dep;torch.cuda.empty_cache()
                b=read(mark);verify_record_seal(b,label='arm_b_outer_seal');need(b['binding']=={**basebind,'fold':fold,'seed':seed,'calibration_bundle_sha256':cal['bundle_sha256'],'original_prediction_sha256':orun['prediction_payload_sha256']},'OUTER_BINDING');pin(path,b['payload_sha256'])
                with np.load(path,allow_pickle=False) as z:pred={k:z[k] for k in z.files}
                need(list(zip(pred['stay_id'].astype(str),pred['subject_id'].astype(str),pred['label'].astype(int)))==[(str(a),str(b),int(c)) for a,b,c in rowsbyfold[fold]],'PREDICTION_IDENTITY')
                items.append((fold,seed,pred));finished.append({'fold':fold,'seed':seed,'prediction_payload_sha256':b['payload_sha256'],'reference_prediction_sha256':orun['prediction_payload_sha256'],'calibration_bundle_sha256':cal['bundle_sha256']});print(f'P11E_ARM_B_OUTER_COMPLETE fold={fold} seed={seed} completed={len(finished)}/9',flush=True)
        pooled,pop,metrics,perfold,perrun=outer.combine(items,metric,{'stays':2944,'subjects':2648,'deaths':442,'invalid_anchors':40})
        final=outroot/'pooled_seed_mean.npz'
        if final.exists():
            with np.load(final,allow_pickle=False) as z:need(set(z.files)==set(pooled) and all(np.array_equal(z[k],v) for k,v in pooled.items()),'POOLED_CONFLICT')
            h=sha(final)
        else:h=outer.save_private(final,pooled)
        obj={**basebind,'status':'COMPLETE','aggregate_only':True,'completed_contexts':9,'completed_model_contexts':90,'changed_model_contexts':36,'population':pop,'runs':finished,'pooled':metrics,'per_fold':perfold,'per_run':perrun,'pooled_prediction_sha256':h,'training':False,'calibration_refit':False,'historical_holdout_access':False,'raw_scan':False,'limitations':['Retrospective development outer evaluation, not independent validation.','Only four masked-alignment-dependent models recomputed; all six unaffected models reuse original sealed predictions.','No bootstrap significance tests in this stage.']}
        if output.exists():need(read(output)==obj,'AGGREGATE_CONFLICT')
        else:e.write_once(output,obj)
        print('UPLOAD: '+str(output),flush=True)

if __name__=='__main__':
    try:main()
    except Exception as ex:
        print(json.dumps({'status':'STOPPED','stage':STAGE,'exception':type(ex).__name__,'category':str(ex) if type(ex) is RuntimeError and str(ex).isupper() and str(ex).replace('_','').isalnum() else 'LOCAL_CHECK_FAILED','frames':[{'file':Path(f.filename).name,'function':f.name,'line':f.lineno} for f in traceback.extract_tb(ex.__traceback__)[-5:]]}),file=sys.stderr,flush=True);sys.exit(1)
