#!/usr/bin/env python3
"""P7B7A test-union frozen CXR representations, only after verified P7B6 seal and explicit authorization.
Original frozen encoder, original preprocessing and AMP replay; no fit or metrics.
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, os, re, shutil, sys, tempfile, traceback
from pathlib import Path
from contextlib import closing
import numpy as np
import torch

STAGE='setup'
GRID=[(f,s) for f in (2,3,4) for s in (42,43,44)]
ROLES=('fit','monitor','calibration')
PROTOCOL='4ad291da9fb4293a50acbb02f524f663e2c5e669dd6d026cf781c32ac403eae6'
EPISODES='e1fca8afcbd37ef311d48eb7f075548fc352182ce6e661c9f8cbd37f356546b4'
TENSORS='a5dc5b0d7685ba398c324d8fca8e7907adb78bd2f99db9791afff8d24e1abe1b'
TENSOR_VER='6c47649acaf2cf5d97c71b05f91f156716a3cff2ba7bb14b54bc15faaba894bd'
TENSOR_AUTH='8ac02cdd24af9b472d2e10039c56196300d2d1e17383ae64e543791ee931d869'
PFILE='TRCG_P7B_HISTORICAL_PAIRED_PROTOCOL_PENDING_V1.json'
EFILE='task1_p7b2_historical_episodes_v1.json'
TFILE='task1_p7b3_historical_ehr_tensors_v1.json'
VFILE='task1_p7b3_windows_verification_v1.json'
AFILE='TRCG_P7B3_TENSOR_AUTHORIZATION_V1.json'
B3='TRCG_P7B3_HISTORICAL_EHR_TENSOR_RUNNER_V1.py'
REPLAY='TRCG_P4E4B4_CXR_PROVENANCE_REPLAY_V1.py'
RFILE='task1_p4e4b4_cxr_provenance_replay_v1.json'
CFILE='task1_p4e4b3_model_context_preflight_v1.json'
PRIOR='TRCG_PHASE2_TASK1_REPLAY_PREFLIGHT_V1.py'
OLD='TRCG_PHASE2_TASK4_STATISTICS_CALIBRATION_V1.py'
SCHEDULE='TRCG_P4E5_TRAINING_SCHEDULE_PENDING_V3.json'
TDEV='task1_p4e4b2b_ehr_tensors_v1.json'
URL='https://download.pytorch.org/models/resnet34-b627a593.pth'
PINS={'TRCG_P7B_HISTORICAL_PAIRED_PROTOCOL_PENDING_V1.json': '4ad291da9fb4293a50acbb02f524f663e2c5e669dd6d026cf781c32ac403eae6', 'TRCG_P4E4B4_CXR_PROVENANCE_REPLAY_V1.py': '5f721b906404e19e51924b78c6bc122ca8774a6b2e9a7178c1856c0e0f924375', 'task1_p4e4b4_cxr_provenance_replay_v1.json': '92bd325e19218fb394099ba240bcaf7cf1e7d3d17252b8f72bdd2ae68c3f3c1a', 'task1_p4e4b3_model_context_preflight_v1.json': 'b7c2c9e437079b64e82cc9b7b54c72c619e0470a517603ff88e94ec8cbc5dc2f', 'TRCG_PHASE2_TASK1_REPLAY_PREFLIGHT_V1.py': '1baadf838e58fe9a5ac586c384b11a94486f748240397f7641b6e715729e5c54', 'TRCG_PHASE2_TASK4_STATISTICS_CALIBRATION_V1.py': '9d8e7d86620ca982e91662a9929e045e38fd9b121198223dc0e9156bf38fee5f', 'TRCG_P4E5_TRAINING_SCHEDULE_PENDING_V3.json': '95be5423dc63e2472ae3fe36c3c2795574688844dad230a4628428ecda70f9be', 'task1_p4e4b2b_ehr_tensors_v1.json': '2a369f5a8899fd05fc2a488a00c41bcec69a629082afa89f81d69c4bb609f8ff', 'task1_p7b2_historical_episodes_v1.json': 'e1fca8afcbd37ef311d48eb7f075548fc352182ce6e661c9f8cbd37f356546b4', 'task1_p7b3_historical_ehr_tensors_v1.json': 'a5dc5b0d7685ba398c324d8fca8e7907adb78bd2f99db9791afff8d24e1abe1b', 'task1_p7b3_windows_verification_v1.json': '6c47649acaf2cf5d97c71b05f91f156716a3cff2ba7bb14b54bc15faaba894bd', 'TRCG_P7B3_HISTORICAL_EHR_TENSOR_RUNNER_V1.py': '77cc78c33ab4c2ddf61e68b008848d337aa7c8f1aab3beeaf08bd94264b7252c', 'TRCG_P7B3_TENSOR_AUTHORIZATION_V1.json': '8ac02cdd24af9b472d2e10039c56196300d2d1e17383ae64e543791ee931d869'}

def need(ok,tag):
    if not ok: raise RuntimeError(tag)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''): h.update(b)
    return h.hexdigest()
def canon(o):return hashlib.sha256(json.dumps(o,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def pin(p,h):need(Path(p).is_file() and not Path(p).is_symlink() and sha(p)==h,'pin:'+Path(p).name)
def write(p,o):
    with Path(p).open('x',encoding='utf-8',newline='\n') as f:json.dump(o,f,sort_keys=True,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
def load(n,p):
    spec=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(spec);sys.modules[n]=m;spec.loader.exec_module(m);return m
def grid(rows):
    m={(r['fold'],r['seed']):r for r in rows};need(len(rows)==len(m)==9 and set(m)==set(GRID),'context_grid');return m
def provenance(cp):
    p=cp['provenance'];i=p['initialization'];h=i['source_sha256'];need(i['kind']=='imagenet_resnet34' and i['uses_development_labels'] is False and i['patient_overlap']=='none' and i['source_url']==URL and isinstance(h,str) and re.fullmatch(r'b627a593[0-9a-f]{56}',h) is not None,'imagenet_provenance');need(p['historical_validation_accessed'] is False and p['historical_test_accessed'] is False,'historical_provenance');return h
def test_scope(rows,n):
    need(len(rows)==n and len({r['stay_id'] for r in rows})==n and all(r['split']=='test' and type(r['primary']) is bool for r in rows),'test_only')
def arrays(rows):
    test_scope(rows,len(rows));return {'stay_id':np.asarray([r['stay_id'] for r in rows],dtype=str),'subject_id':np.asarray([r['subject_id'] for r in rows],dtype=str),'label':np.asarray([r['label'] for r in rows],dtype=np.int64),'image_sha256':np.asarray([r['image_sha256'] for r in rows],dtype=str)}
def verify_rep(path,rows,v,e):
    a=arrays(rows);n=len(rows)
    with np.load(path,allow_pickle=False) as z:
        need(set(z.files)==set(a)|{'cxr','cxr_prediction_entropy'},'representation_schema');need(all(np.array_equal(z[k],x) and z[k].dtype==x.dtype for k,x in a.items()),'representation_identity');need(z['cxr'].shape==(n,512) and z['cxr_prediction_entropy'].shape==(n,) and z['cxr'].dtype==z['cxr_prediction_entropy'].dtype==np.float32,'representation_shape');need(np.isfinite(z['cxr']).all() and np.isfinite(z['cxr_prediction_entropy']).all() and np.all((z['cxr_prediction_entropy']>=0)&(z['cxr_prediction_entropy']<=1.000001)),'representation_values');need(np.array_equal(z['cxr'],v) and np.array_equal(z['cxr_prediction_entropy'],e),'representation_roundtrip')
def save_rep(path,rows,v,e):
    with Path(path).open('xb') as f:np.savez_compressed(f,**arrays(rows),cxr=v,cxr_prediction_entropy=e);f.flush();os.fsync(f.fileno())
    verify_rep(path,rows,v,e)
def require_exact(out,n):
    need(out['rows']==out['joint_exact_rows']==out['exact_embedding_rows']==out['exact_entropy_rows']==n and out['max_embedding_abs_error']==out['max_entropy_abs_error']==0.,'control_replay_mismatch')
def reject(fn,gate):
    try:fn()
    except RuntimeError as e:need(str(e)==gate,'wrong_synthetic_gate')
    else:raise RuntimeError('missing_synthetic_rejection')
def synthetic(replay):
    class M(torch.nn.Module):
        def __init__(self):
            super().__init__();self.encoder=torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d((1,1)),torch.nn.Flatten(),torch.nn.Linear(3,512));self.head=torch.nn.Linear(512,1)
    torch.manual_seed(42);m=M().eval();img=torch.zeros(3,224,224);v,e=replay.forward_visual(m,img,torch.device('cpu'));v2,e2=replay.forward_visual(m,img,torch.device('cpu'));o=replay.blank();replay.compare(o,v,e,v2,e2);require_exact(o,1);checks={'original_forward_exact_repeat':True};v2=v2.copy();v2[0]+=1;replay.compare(o,v,e,v2,e2);reject(lambda:require_exact(o,2),'control_replay_mismatch');checks['control_mismatch_blocks']=True
    r=[dict(stay_id='1',subject_id='2',label=0,split='test',primary=True,image_sha256='a'*64)];test_scope(r,1);reject(lambda:test_scope([{**r[0],'split':'val'}],1),'test_only');reject(lambda:test_scope(r+r,2),'test_only');checks['test_scope_and_duplicate_guard']=True
    cp={'provenance':{'initialization':{'kind':'imagenet_resnet34','uses_development_labels':False,'patient_overlap':'none','source_url':URL,'source_sha256':'b627a593'+'0'*56},'historical_validation_accessed':False,'historical_test_accessed':False}};provenance(cp);bad=json.loads(json.dumps(cp));bad['provenance']['initialization']['kind']='random';reject(lambda:provenance(bad),'imagenet_provenance');bad=json.loads(json.dumps(cp));bad['provenance']['historical_test_accessed']=True;reject(lambda:provenance(bad),'historical_provenance');checks['serialized_pretraining_guard']=True
    with tempfile.TemporaryDirectory() as td:
        path=Path(td)/'x.npz';vv=v.reshape(1,512);ee=np.asarray([e],dtype=np.float32);save_rep(path,r,vv,ee);checks['private_representation_roundtrip']=True;reject(lambda:verify_rep(path,[{**r[0],'subject_id':'3'}],vv,ee),'representation_identity');checks['identity_mismatch_rejected']=True;reject(lambda:verify_rep(path,r,vv+1,ee),'representation_roundtrip');checks['payload_mismatch_rejected']=True
        try:save_rep(path,r,vv,ee)
        except FileExistsError:checks['no_overwrite']=True
        else:raise RuntimeError('overwrite_guard')
    # An ambiguous positive remains in the test union and must survive serialization.
    mixed=r+[{**r[0],'stay_id':'4','subject_id':'5','label':1,'primary':False,'image_sha256':'b'*64}]
    test_scope(mixed,2)
    with tempfile.TemporaryDirectory() as td:
        path=Path(td)/'union.npz';save_rep(path,mixed,np.stack([v,v]),np.array([e,e],dtype=np.float32))
        with np.load(path,allow_pickle=False) as z:need(z['label'].tolist()==[0,1] and z['stay_id'].tolist()==['1','4'],'union_retention')
    checks['ambiguity_union_retention']=True
    need(replay.controls(785)==(0,392,784),'control_indices');checks['original_control_sampling']=True
    return checks

SEAL_RESULT='task1_p7b6_historical_validation_seal_v1.json'
SEAL_VER='task1_p7b6_windows_verification_v1.json'
SEAL_AUTH='TRCG_P7B6_VALIDATION_SEAL_AUTHORIZATION_V1.json'
SEAL_RUNNER='TRCG_P7B6_HISTORICAL_VALIDATION_SEAL_RUNNER_V1.py'
VAL_RESULT='task1_p7b5_historical_validation_inference_v1.json'
VAL_CXR='task1_p7b4_historical_validation_cxr_v1.json'
SEAL_HASH='1dc13390bbb10b5faa1beb72dc37d83637c215959a64019b8833c9d4e593c5fe'
SEAL_CANON='5f75caacf2cc9f25ce9ecc4e3928fd23d492229e86ae22a4039918ee28d7383a'
SEAL_COMPLETION='43d7791b767da19ece3f2c588fb3fb5a36828b8b08251b1da16e00174d5003cb'
PINS.update({'task1_p7b6_historical_validation_seal_v1.json': '1dc13390bbb10b5faa1beb72dc37d83637c215959a64019b8833c9d4e593c5fe', 'task1_p7b6_windows_verification_v1.json': 'c8a1d5e35830ccd06cbd412265c82342e10b7852f9f259a10624d54b48884dcc', 'TRCG_P7B6_HISTORICAL_VALIDATION_SEAL_RUNNER_V1.py': 'e21db987222318afb789387cbb7d3f224c5d03b05ab0da6e3e3215e6402a9225', 'task1_p7b5_historical_validation_inference_v1.json': 'cc0547b9323141c8946eacc516dfcfce7524901ed5fd404ba31c00def0045a82', 'task1_p7b4_historical_validation_cxr_v1.json': '4755454b588ed4dcac5907726ae4fd27da18f62c8b0f5b32e19b88bff3a0f63f', 'TRCG_P7B4_HISTORICAL_VALIDATION_CXR_RUNNER_V1.py': '6d42e75213567a5a543f3fc2ab6cba5370e65d197564ee001ae75b3e20ef54f9', 'TRCG_P7B6_VALIDATION_SEAL_AUTHORIZATION_V1.json': '3814d762f04a21c40a9184177a9326156e6356195e5af0b79247e892cfc94441'})

def check_seal_record(r,marker):
    need(r['status']=='VALIDATION_SEALED' and r['test_execution_authorized'] is False and r['test_inference_rows']==0 and r['no_test_payload_access_model_inference_training_calibration_fit_or_model_selection'] is True,'validation_seal_scope')
    need(marker=={k:v for k,v in r.items() if k!='completion_file_sha256'},'validation_seal_marker')
    need(marker['seal_sha256']==canon({k:v for k,v in marker.items() if k!='seal_sha256'}),'validation_seal_canonical')

def sealed_validation(d,repo,pins):
    r=read(d/SEAL_RESULT);v=read(d/SEAL_VER);vr=read(d/VAL_RESULT);b6=load('_p7b7a_b6',d/SEAL_RUNNER)
    need(v['status']=='PASS' and len(v['checks'])==13 and all(x is True for x in v['checks'].values()) and v['protocol_sha256']==PROTOCOL and v['source_sha256']==PINS[SEAL_RUNNER] and v['validation_result_sha256']==PINS[VAL_RESULT],'validation_seal_verification')
    need(read(d/SEAL_AUTH)==b6.auth(d/SEAL_VER),'validation_seal_authorization')
    need(r['verification_sha256']==PINS[SEAL_VER] and r['authorization_sha256']==PINS[SEAL_AUTH] and r['source_sha256']==PINS[SEAL_RUNNER] and r['protocol_sha256']==PROTOCOL and r['validation_result_sha256']==PINS[VAL_RESULT] and r['seal_sha256']==SEAL_CANON and r['completion_file_sha256']==SEAL_COMPLETION,'validation_seal_binding')
    need(r['final_calibrator_records_verified']==9 and r['context_prediction_payloads_verified']==9 and r['ensemble_probability_vectors_verified']==30 and r['maximum_objective_abs_error']<=1e-12 and r['original_p5_protected_pins_verified'] is True,'validation_seal_counts')
    need(all(r[k]==vr[k] for k in ('final_calibrator_bundle_sha256','final_calibrator_bundle_seal_sha256','validation_membership_sha256','validation_subject_sha256','validation_ensemble_payload_sha256','validation_population')) and r['final_calibrator_seals']=={k:q['seal_sha256'] for k,q in vr['final_calibrators'].items()},'frozen_calibration_binding')
    root=repo/'p4e1/generated/historical-paired-evaluation-v1';marker=root/'validation-seal-v1/completion.json';pin(marker,SEAL_COMPLETION);check_seal_record(r,read(marker));pins[marker]=SEAL_COMPLETION
    need(len(r['local_artifact_sha256'])==40,'validation_inventory')
    for rel,h in r['local_artifact_sha256'].items():
        path=root/rel;need(path.resolve()==path and path.is_relative_to(root) and 'test' not in Path(rel).parts,'validation_inventory_path');pin(path,h);pins[path]=h
    for rel in ('cxr-representations-v1/test','cxr-representations-v1/test.partial','test-inference-v1','test-inference-v1.partial','test-evaluation-v1','test-evaluation-v1.partial'):
        need(not (root/rel).exists(),'test_artifact_exists')
    return r

def seal_synthetic():
    a=dict(status='VALIDATION_SEALED',test_execution_authorized=False,test_inference_rows=0,no_test_payload_access_model_inference_training_calibration_fit_or_model_selection=True)
    m={**a,'seal_sha256':canon(a)};r={**m,'completion_file_sha256':'a'*64};check_seal_record(r,m)
    reject(lambda:check_seal_record({**r,'test_execution_authorized':True},m),'validation_seal_scope')
    reject(lambda:check_seal_record(r,{**m,'test_inference_rows':1}),'validation_seal_marker')
    bad={**m,'seal_sha256':'0'*64};reject(lambda:check_seal_record({**bad,'completion_file_sha256':'a'*64},bad),'validation_seal_canonical')
    return {'validation_seal_scope_guard':True,'validation_seal_tamper_guard':True}

def auth(ver):return {'artifact_type':'TRCG_P7B7A_TEST_CXR_AUTHORIZATION_V1','runner_sha256':sha(__file__),'protocol_sha256':PROTOCOL,'tensor_result_sha256':TENSORS,'validation_seal_result_sha256':SEAL_HASH,'validation_seal_sha256':SEAL_CANON,'verification_sha256':sha(ver),'test_cxr_representation_generation':True,'development_control_replay':True,'model_deserialization':True,'test_image_decode':True,'validation_image_decode':False,'test_classifier_evaluation':False,'training':False,'calibration_fit':False,'model_selection':False,'evaluation':False}
def main():
    global STAGE
    p=argparse.ArgumentParser(allow_abbrev=False);p.add_argument('--inputs',type=Path,required=True);p.add_argument('--repo',type=Path);m=p.add_mutually_exclusive_group(required=True);m.add_argument('--local-synthetic',action='store_true');m.add_argument('--self-test',action='store_true');m.add_argument('--execute-test-cxr',action='store_true');p.add_argument('--verification',type=Path);p.add_argument('--authorization',type=Path);p.add_argument('--approve-local-test-cxr',action='store_true');a=p.parse_args();d=a.inputs.resolve(strict=True);sys.dont_write_bytecode=True
    pin(d/REPLAY,PINS[REPLAY]);replay=load('_p7b4_replay',d/REPLAY);STAGE='synthetic';checks=synthetic(replay);checks.update(seal_synthetic())
    if a.local_synthetic:print(json.dumps({'status':'PASS','checks':checks,'source_sha256':sha(__file__)},sort_keys=True));return
    STAGE='upstream_bindings';repo=a.repo.resolve(strict=True);os.chdir(repo);sys.path.insert(0,str(repo));pins={d/k:h for k,h in PINS.items()};[pin(k,h) for k,h in pins.items()];cfg=read(d/PFILE);need(cfg['executable'] is False and not any(cfg['authorization'].values()),'nonexecutable_protocol');pins.update({d/k:h for k,h in cfg['evidence_sha256'].items()});[pin(k,h) for k,h in pins.items()];prior=load('_p7b4_prior',d/PRIOR);pins.update({repo/k:h for k,h in {**prior.SOURCE_PINS,**read(d/SCHEDULE)['reviewed_source_hashes']}.items()});[pin(k,h) for k,h in pins.items()]
    ep=read(d/EFILE);tr=read(d/TFILE);tv=read(d/VFILE);b3=load('_p7b4_b3',d/B3);need(read(d/AFILE)==b3.auth_expected(d/VFILE),'tensor_authorization');need(tr['status']=='TENSORS_COMPLETE' and tv['status']=='PASS' and len(tv['checks'])==13 and all(x is True for x in tv['checks'].values()) and tr['bindings']==tv['bindings'] and tr['verification_sha256']==TENSOR_VER and tr['authorization_sha256']==TENSOR_AUTH and tr['episode_result_sha256']==EPISODES and tr['protocol_sha256']==PROTOCOL,'tensor_gate');need(all(tr[k]==ep[k] for k in ('population','membership_sha256','image_identity_chain_sha256')),'episode_tensor_identity');need(tr['physical_final_tensors']==5142 and tr['physical_anchor_tensors']==5070 and tr['logical_invalid_anchor_bypasses']==216,'tensor_counts');checks['upstream_tensor_and_protocol_bindings']=True
    old=load('_p7b4_old',d/OLD);old.verify_protected(repo);checks['protected_p5_pins']=True;seal=sealed_validation(d,repo,pins);checks['sealed_validation_artifacts']=True
    import pandas as pd
    import torchvision
    from p4.v2_pipeline import B1ImageDataset,configure_reproducibility
    from p4.v2_artifacts import stage_paths,load_completed_checkpoint
    from p5.production_execution import _compat_context,_completion_contract,_verify_upstream_wrapper
    from p5.production_runtime import build_authorized_runtime,require_context
    from p5.production_artifacts import verify_stage_completion
    from src.models.trcg_encoders import CXRMortality
    need(torch.cuda.is_available() and torch.get_autocast_dtype('cuda')==torch.float16,'cuda_fp16_required');device=torch.device('cuda:0');env={'torch':str(torch.__version__),'torchvision':str(torchvision.__version__),'cuda':str(torch.version.cuda),'device':torch.cuda.get_device_name(device),'amp_dtype':'float16','batch_size':1};checks['cuda_fp16_available']=True
    ver={'artifact_type':'TRCG_P7B7A_WINDOWS_VERIFICATION_V1','status':'PASS','source_sha256':sha(__file__),'protocol_sha256':PROTOCOL,'tensor_result_sha256':TENSORS,'validation_seal_result_sha256':SEAL_HASH,'validation_seal_sha256':SEAL_CANON,'checks':checks,'environment':env,'no_clinical_image_decode_or_checkpoint_deserialization_or_inference':True}
    if a.self_test:print(json.dumps(ver,indent=2,sort_keys=True));return
    STAGE='authorization';need(a.approve_local_test_cxr and a.verification and a.authorization,'authorization_required');need(read(a.verification)==ver and read(a.authorization)==auth(a.verification),'authorization_binding');pins[a.verification]=sha(a.verification);pins[a.authorization]=sha(a.authorization)
    root=repo/'p4e1/generated/historical-paired-evaluation-v1';src=root/'episodes-v1';ts=root/'tensors-v1';parent=root/'cxr-representations-v1';dest=parent/'test';partial=parent/'test.partial';b3.safe_dirs(repo,[root.parent.parent,root.parent,root,src,ts,src/'test',ts/'test',parent,dest,partial]);need(not dest.exists() and not partial.exists(),'destination_exists');need(shutil.disk_usage(root).free>=2*(1<<30),'disk_space')
    STAGE='test_manifest';need(read(src/'completion.json')==ep and read(ts/'completion.json')==tr,'upstream_completion');pins[src/'completion.json']=sha(src/'completion.json');pins[ts/'completion.json']=sha(ts/'completion.json');mp=src/'test/manifest.json';pins[mp]=ep['splits']['test']['manifest_file_sha256'];pin(mp,pins[mp]);rows=b3.manifest(read(mp),'test',ep);test_scope(rows,1227);need(len({r['cxr_path'] for r in rows})==1227,'test_image_inventory');vr=b3.manifest(read(src/'val/manifest.json'),'val',ep);need(not ({r['subject_id'] for r in rows}&{r['subject_id'] for r in vr}) and not ({r['stay_id'] for r in rows}&{r['stay_id'] for r in vr}),'validation_test_overlap')
    # Test payload access begins only after seal verification and explicit test CXR authorization.
    for fold in (2,3,4):
        q=tr['splits']['test'][str(fold)];folder=ts/'test'/f'fold{fold}';b3.safe_dirs(repo,[folder]);db=folder/'tensors.sqlite3';binding=folder/'binding.json';pins[db]=q['database_sha256'];pins[binding]=q['binding_file_sha256'];pin(db,pins[db]);pin(binding,pins[binding]);need(db.stat().st_size==q['database_bytes'],'tensor_db_size')
        with closing(b3.ro(db)) as c:
            got=list(c.execute('SELECT stay_id,subject_id,label,primary_member,cxr_elapsed_num,cxr_elapsed_den FROM tensors ORDER BY ordinal'));need(got==[b3.metadata(r) for r in rows],'test_tensor_identity')
    for r in rows:pin(Path(r['cxr_path']),r['image_sha256'])
    STAGE='frozen_cxr_inventory';manifest,ledger,ledger_sha,pf,_=old.official_preflight(repo,repo/'p1r/artifacts');rm=grid(read(d/CFILE)['runs']);tm=grid(read(d/TDEV)['runs']);previous=read(d/RFILE);pm=grid(previous['runs']);fg=grid(cfg['frozen_grid']);need(previous['status']=='PASS' and previous['control_joint_exact_rows']==81 and previous['outer_joint_exact_rows']==8832,'prior_replay_gate');source=pd.read_csv(pf.source_manifest_path,dtype={'stay_id':str,'subject_id':str});source=source.loc[source.split.eq('train')].reset_index(drop=True);need(len(source)==4908 and source.stay_id.is_unique and source.subject_id.nunique()==4406 and int(source.label.sum())==736,'development_population');need(not (set(source.subject_id)&{r['subject_id'] for r in rows}),'development_test_overlap');contexts={};out={};image_pins={}
    for key in GRID:
        f,s=key;STAGE=f'authenticate_f{f}_s{s}';r=rm[key];t=tm[key];rt=build_authorized_runtime(manifest,ledger,ledger_sha,preflight=pf,outer_fold=f,seed=s);ctx=require_context(rt);compat=_compat_context(ctx);frame=pd.read_csv(ctx.role_manifest_path,dtype={'stay_id':str,'subject_id':str});replay.identity(frame,source);need(np.array_equal(frame.cxr_path.astype(str),source.cxr_path.astype(str)) and frame.groupby('subject_id').role.nunique().max()==1,'role_image_binding');need(ctx.split_fingerprint==t['original_split_fingerprint'],'split_binding');pins[ctx.role_manifest_path]=t['original_role_manifest_sha256'];pin(ctx.role_manifest_path,pins[ctx.role_manifest_path]);_verify_upstream_wrapper(rt,ctx,compat,'cxr_encoder');cp=stage_paths(compat,'cxr_encoder');need(r['cxr_checkpoint_sha256']==fg[key]['models']['cxr']['checkpoint_sha256']==pm[key]['cxr_checkpoint_sha256'],'cxr_checkpoint_binding')
        for path,h in ((cp.best,r['cxr_checkpoint_sha256']),(cp.complete,r['cxr_checkpoint_completion_sha256']),(cp.root/'p5.complete.json',r['cxr_checkpoint_wrapper_sha256'])):pins[path]=h;pin(path,h)
        for role in ROLES:
            rec=r['roles'][role];need(rec['explicit_p4_checkpoint_binding'] and rec['stays']==t['roles'][role]['stays'] and rec['cxr_representation_sha256']==pm[key]['roles'][role]['reference_representation_sha256'],'control_role_binding');path=rt.run_root/'representations'/f'{role}.npz';marker=path.with_suffix('.complete.json');pins[path]=rec['cxr_representation_sha256'];pins[marker]=rec['cxr_completion_sha256'];pin(path,pins[path]);pin(marker,pins[marker]);verify_stage_completion(marker,payload_paths={'cache':path},expected_contract=_completion_contract(rt,ctx,stage='representations',role=role));b1=ctx.cache_paths[role];pins[b1]=ctx.metadata['cache_sha256'][role];pin(b1,pins[b1])
        contexts[key]=(rt,ctx,compat,frame,ctx.metadata);out[key]={'fold':f,'seed':s,'cxr_checkpoint_sha256':r['cxr_checkpoint_sha256'],'controls':{}}
    def model(key):
        f,s=key;rt,ctx,compat,_,_=contexts[key];configure_reproducibility(s,device=device);m=CXRMortality(None);cp=load_completed_checkpoint(compat,component='cxr_encoder',model=m,supervised=True);h=provenance(cp);return m.requires_grad_(False).to(device).eval(),h
    # All nine control sets and serialized provenance must pass before any test decode.
    for key in GRID:
        f,s=key;STAGE=f'controls_f{f}_s{s}';rt,ctx,compat,frame,_=contexts[key];m,h=model(key);out[key]['imagenet_source_sha256']=h
        for role in ROLES:
            fr=frame.loc[frame.role.eq(role)].reset_index(drop=True);n=len(fr);need(n==rm[key]['roles'][role]['stays'],'role_count')
            with np.load(ctx.cache_paths[role],allow_pickle=False) as z:data={k:z[k].copy() for k in ('stay_id','subject_id','label','cxr_path')};replay.identity(data,fr);need(np.array_equal(data['cxr_path'].astype(str),fr.cxr_path.astype(str)),'control_path')
            with np.load(rt.run_root/'representations'/f'{role}.npz',allow_pickle=False) as z:replay.identity(z,fr);v=z['cxr'].copy();e=z['cxr_prediction_entropy'].copy()
            need(v.shape==(n,512) and e.shape==(n,) and v.dtype==e.dtype==np.float32,'reference_contract');ds=B1ImageDataset(data,augment=False);o=replay.blank();chain=hashlib.sha256()
            for i in replay.controls(n):
                path=Path(data['cxr_path'][i]);need(path.is_file() and not path.is_symlink(),'control_image_path');h=sha(path);need(image_pins.setdefault(path,h)==h,'control_image_changed');img,label,sid=ds[i];need(str(sid)==str(data['stay_id'][i]) and float(label)==float(data['label'][i]),'dataset_order');pin(path,h);chain.update(bytes.fromhex(h));rv,re=replay.forward_visual(m,img,device);replay.compare(o,rv,re,v[i],e[i])
            require_exact(o,3);need(chain.hexdigest()==pm[key]['roles'][role]['present_day_image_digest_chain'],'control_image_chain');out[key]['controls'][role]={**o,'image_digest_chain':chain.hexdigest()}
        del m;print(f'P7B7A_CONTROLS_PASS fold={f} seed={s}',file=sys.stderr,flush=True)
    valruns=grid(read(d/VAL_CXR)['runs']);need(all(out[k]['controls']==valruns[k]['controls'] and out[k]['imagenet_source_sha256']==valruns[k]['imagenet_source_sha256'] and out[k]['cxr_checkpoint_sha256']==valruns[k]['cxr_checkpoint_sha256'] for k in GRID),'validation_control_provenance_match');need(len({r['imagenet_source_sha256'] for r in out.values()})==1,'imagenet_source_disagreement');need(sum(x['joint_exact_rows'] for r in out.values() for x in r['controls'].values())==81,'control_count');old.verify_protected(repo);[pin(k,h) for k,h in pins.items()]
    STAGE='test_generation';decoded=0;parent.mkdir(exist_ok=True);partial.mkdir();data={**arrays(rows),'cxr_path':np.asarray([r['cxr_path'] for r in rows],dtype=str)};ds=B1ImageDataset(data,augment=False);chain=canon(sorted((r['stay_id'],r['image_sha256']) for r in rows));n=len(rows)
    for key in GRID:
        f,s=key;STAGE=f'test_f{f}_s{s}';m,h=model(key);need(h==out[key]['imagenet_source_sha256'],'imagenet_reload');v=np.empty((n,512),dtype=np.float32);e=np.empty(n,dtype=np.float32)
        for i,r in enumerate(rows):
            path=Path(r['cxr_path']);pin(path,r['image_sha256']);img,label,sid=ds[i];need(str(sid)==r['stay_id'] and float(label)==float(r['label']),'test_dataset_identity');pin(path,r['image_sha256']);v[i],e[i]=replay.forward_visual(m,img,device);decoded+=1
        folder=partial/f'fold{f}'/f'seed{s}';folder.mkdir(parents=True);path=folder/'representations.npz';save_rep(path,rows,v,e);rec=out[key];rec.update({'stays':n,'embedding_rows':n,'entropy_rows':n,'representation_sha256':sha(path),'representation_bytes':path.stat().st_size,'test_image_chain_sha256':chain});binding={'artifact_type':'TRCG_P7B7A_TEST_CXR_CONTEXT_V1','split':'test','protocol_sha256':PROTOCOL,'tensor_result_sha256':TENSORS,'episode_result_sha256':EPISODES,'test_membership_sha256':tr['membership_sha256']['test_union'],'test_primary_membership_sha256':tr['membership_sha256']['test_conservative_primary'],'validation_seal_result_sha256':SEAL_HASH,'validation_seal_sha256':SEAL_CANON,'context':rec};binding['seal_sha256']=canon(binding);write(folder/'binding.json',binding);rec['binding_file_sha256']=sha(folder/'binding.json');del m;print(f'P7B7A_TEST_COMPLETE fold={f} seed={s} rows={n}',file=sys.stderr,flush=True)
    STAGE='final_integrity';[pin(k,h) for k,h in {**pins,**image_pins}.items()];[pin(Path(r['cxr_path']),r['image_sha256']) for r in rows];need(all(require_context(rt).metadata==meta for rt,ctx,compat,frame,meta in contexts.values()),'context_changed');old.verify_protected(repo)
    for (f,s),r in out.items():
        folder=partial/f'fold{f}'/f'seed{s}';pin(folder/'representations.npz',r['representation_sha256']);pin(folder/'binding.json',r['binding_file_sha256'])
    need(decoded==sum(r['embedding_rows'] for r in out.values())==11043 and not dest.exists() and all(not (root/x).exists() for x in ('test-inference-v1','test-inference-v1.partial','test-evaluation-v1','test-evaluation-v1.partial')),'completion_inventory');report={'artifact_type':'TRCG_P7B7A_HISTORICAL_TEST_CXR_V1','status':'TEST_CXR_COMPLETE','source_sha256':sha(__file__),'protocol_sha256':PROTOCOL,'episode_result_sha256':EPISODES,'tensor_result_sha256':TENSORS,'verification_sha256':sha(a.verification),'authorization_sha256':sha(a.authorization),'test_population':tr['population']['test_union'],'test_primary_population':tr['population']['test_conservative_primary'],'test_primary_membership_sha256':tr['membership_sha256']['test_conservative_primary'],'validation_seal_result_sha256':SEAL_HASH,'validation_seal_sha256':SEAL_CANON,'validation_completion_file_sha256':SEAL_COMPLETION,'test_membership_sha256':tr['membership_sha256']['test_union'],'test_image_chain_sha256':chain,'control_rows':81,'control_joint_exact_rows':81,'serialized_imagenet_provenance_verified':9,'test_contexts':9,'test_embedding_rows':11043,'test_entropy_rows':11043,'test_image_context_decodes':decoded,'test_classifier_evaluation_rows':0,'test_cxr_head_used_for_entropy':True,'runs':list(out.values()),'environment':env,'aggregate_only':True,'original_p5_protected_pins_verified':True,'no_validation_image_decode_training_calibration_fit_model_selection_or_test_classifier_evaluation':True,'limitations':['Serialized checkpoint initialization provenance, not independent original ImageNet dataset audit.','Image bytes and acquisition identity do not establish historical clinical availability.']};write(partial/'completion.json',report);os.rename(partial,dest);print(json.dumps(report,sort_keys=True,indent=2,allow_nan=False))

if __name__=='__main__':
    try:main()
    except Exception as e:
        msg=str(e);safe=type(e) is RuntimeError and len(msg)<100 and all(c.isalnum() or c in '_.:-' for c in msg);print(json.dumps({'status':'STOPPED','stage':STAGE,'exception':type(e).__name__,'gate':msg if safe else None,'frames':[{'file':Path(f.filename).name,'function':f.name,'line':f.lineno} for f in traceback.extract_tb(e.__traceback__)][-6:]}),file=sys.stderr);sys.exit(1)
