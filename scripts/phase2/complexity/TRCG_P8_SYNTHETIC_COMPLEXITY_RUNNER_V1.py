#!/usr/bin/env python3
"""P8 synthetic-only architecture complexity. No checkpoint loading, patient inputs, training or calibration.
Original source is copied into an isolated temporary import root after byte authentication.
"""
from __future__ import annotations
import argparse, ast, copy, hashlib, json, math, os, platform, statistics, sys, tempfile, time
from pathlib import Path
REPO_PINS={'src/models/trcg_fusion.py': '9cfa039bb49049a93f30fee13a5fee51ed6b1c710198222379e28723c0345d8e', 'src/models/trcg_encoders.py': 'b76d7182c3a383a1751b4c7a94cb914b6afc8f6a3c28fd021fc5068c660045e2', 'p3/models.py': '0deda727bb8d791417c0fcba5a4614d7d1bcf8c76436e29fa5ee6a1822393463', 'p4/reliability_models.py': 'd63d6bc02335e3c806147ddcf447eb416c5ec54fab86a1f4e495aaa69caaa7d7', 'p5/modeling.py': 'e5111ebc80b952ae440a1df64edcfc72ecdf5915d5acb64690f4695388323705', 'p3/clean_pipeline.py': '55c753e230ffd24a52832ffda3f8339432280ba5c3e68cf6a904f914f9cee4c7'}
EVIDENCE_PINS={'TRCG_P4E6_FUSION_RUNNER_V1.py': '82b499525db97ae3bfc7cfdc4b30ee5ebe230e8a312b5abf2d9923429322d8b3', 'task1_p7b7c_historical_test_statistics_v1.json': '8b0124e14fa5bb88f2ae5a170a348820e19d834493cd65e3c292c90a2fc15d78', 'task1_p7b3_historical_ehr_tensors_v1.json': 'a5dc5b0d7685ba398c324d8fca8e7907adb78bd2f99db9791afff8d24e1abe1b', 'TRCG_P7B_HISTORICAL_PAIRED_PROTOCOL_PENDING_V1.json': '4ad291da9fb4293a50acbb02f524f663e2c5e669dd6d026cf781c32ac403eae6'}
PROTECTED={'p5/protocol/p5-clean-v6-training-path-fixed.APPROVED.json': 'ed93c7ae86208f8781da3019e44037b2c5a751f30dafba6dfd17b2eb489d90cc', 'p5/protocol/examined_folds.v2.REVIEWED.json': '74bec9eedf2ac1b6acf255cfd784be782bf8592436454348212248c19be7fc62', 'p5/generated/p5-clean-v4-pretraining-verified/sealed_evaluation/evaluation.complete.json': '1e8d08d6305557d507e82508e4c9b5472c5e85aa59dc2b9a481cd1293397c045', 'professor_tasks/generated/task3_evaluation_release/evaluation.claim.json': '610d3c6f5b7e485a47a248fe9974ba27d7135f2dc180e9dd36ff5f801d0bcc5d', 'professor_tasks/generated/task3_recovery_release/recovery.claim.json': '46aa26969ba3ac1a2342b56217d2a5ef03cd49844bf779e22576fb5011550660', 'professor_tasks/generated/task3_recovery_release/release.complete/aggregate.json': '0ac8ef1335fda51bce7907711b89cfaf46e08db459581f1e6c09813805ef0e3a', 'professor_tasks/remaining_tasks_2026/task4_case_strata.py': '8d88b79ae338522dc3ea0a3d0d0e4c2a053436b2cb448e39608eae7eb0528796'}
VOCAB_PINS=[(2, 42, '9fed81d3958fba93bda639572d739c4757b0282c92d1121311921f3d246086ae'), (2, 43, '0fc0d60523f9ef3be4ca222978bc9980b11788935a02fbf747f9bd8f42820bb8'), (2, 44, '01c34c788dc4d394f5cf9c65e66e4b57b4ec3e18ad45a288e4b1ccd05b8e0400'), (3, 42, '37c4d179cdc2ce0accf6675754b4c8e1ed1afe13f034e53aa8a8e2219c1ff09a'), (3, 43, '84c3aacd32f1ac436916217be08d8ab6cf4187ddaf9c77962c5e37c5e1222537'), (3, 44, '6ad5f6b51a8376791cfbe81a4dc6bcd63895ce62e3ae42dff0db70c268288c4d'), (4, 42, '349f3c20b0b04eb54e20dfdb617408d91886b66418d2f632fd64e42ab5150c12'), (4, 43, '644795b7ba1f88ffa591efce60dbf32d22ccc5aec5a35a344845d56a218546dd'), (4, 44, 'a1fc205221bca5f2091dfa24795766b38f9f5aee9f8f1e5959875d500fb656d6')]
MODELS=('ehr','cxr','frozen_mlp','safe_trcg','p4_null_w','p4_a_w','p5_null_u','attention','medfuse_style','late_fusion')
GATED={'safe_trcg','p4_null_w','p4_a_w','p5_null_u'}
COUNTS={'frozen_mlp':(197889,197889),'safe_trcg':(628502,578324),'p4_null_w':(357523,240913),'p4_a_w':(357523,240913),'p5_null_u':(357523,240913),'attention':(57922,57922),'medfuse_style':(1380993,1380993)}
CATS=('Capillary refill rate','Glascow coma scale eye opening','Glascow coma scale motor response','Glascow coma scale verbal response')
SETTINGS={'batch_size':1,'final_tokens':128,'anchor_tokens':64,'warmup':5,'repeats':20,'cpu_threads':1,'dtype':'float32','tf32':False,'valid_anchor':True,'seed':42,'input_transfer_excluded':True,'calibration_excluded':True,'preprocessing_excluded':True}
class GateError(RuntimeError):pass
def need(x,tag):
    if not x: raise GateError(tag)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def pin(p,h):need(p.is_file() and not p.is_symlink() and sha(p)==h,'pin:'+p.name)
def write(p,o):
    # Exclusive partial creation and atomic no-replace publication.
    partial=p.with_name(p.name+'.partial');need(not p.exists() and not partial.exists(),'output_or_partial_exists')
    with partial.open('x',encoding='utf-8') as f:json.dump(o,f,sort_keys=True,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    os.link(partial,p);partial.unlink()
def pins(repo,d):
    out={repo/k:v for k,v in REPO_PINS.items()};out.update({d/k:v for k,v in EVIDENCE_PINS.items()});out.update({repo/k:v for k,v in PROTECTED.items()})
    for f,s,h in VOCAB_PINS:out[repo/'p4e1/generated/corrected-availability-v1/ehr-tensors-v1'/f'fold{f}'/f'seed{s}'/'ehr_preprocessor.json']=h
    return out
def check_pins(p):
    for k,h in p.items():pin(k,h)
def vocab_sizes(repo):
    out=[]
    for f,s,h in VOCAB_PINS:
        p=repo/'p4e1/generated/corrected-availability-v1/ehr-tensors-v1'/f'fold{f}'/f'seed{s}'/'ehr_preprocessor.json';pin(p,h);v=read(p)['categorical_vocab'];need(isinstance(v,dict),'vocab')
        # Only cardinalities are retained; actual vocabulary strings never exported.
        sizes=[len(v.get(k,{})) for k in CATS];need(all(isinstance(v.get(k,{}),dict) for k in CATS),'vocab_schema');out.append((f,s,sizes))
    return out
def extract_classes(path,names,ns):
    tree=ast.parse(path.read_text(encoding='utf-8-sig'));nodes=[x for x in tree.body if isinstance(x,ast.ClassDef) and x.name in names];need({x.name for x in nodes}==set(names),'class_inventory');exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),ns)
def api(repo,d,root):
    import torch
    from torch import nn
    from torch.nn import functional as F
    for rel in ('src/models/trcg_fusion.py','src/models/trcg_encoders.py','p3/models.py','p4/reliability_models.py','p5/modeling.py'):
        p=root/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes((repo/rel).read_bytes());pin(p,REPO_PINS[rel])
    # Force isolated package imports rather than importing any unrelated production workflow.
    for rel in ('src','src/models','p3','p4','p5'):(root/rel/'__init__.py').touch()
    sys.path.insert(0,str(root));sys.dont_write_bytecode=True
    from src.models.trcg_encoders import EHRMortality,CXRMortality
    from p5.modeling import build_primary_model
    ns={'torch':torch,'nn':nn,'F':F,'math':math};extract_classes(repo/'p3/clean_pipeline.py',{'AlignmentProjectors'},ns);extract_classes(d/'TRCG_P4E6_FUSION_RUNNER_V1.py',{'AttentionFusion','MedFuseStyle'},ns)
    return EHRMortality,CXRMortality,build_primary_model,ns

def count(m):return sum(x.numel() for x in m.parameters())
def trainable(m):return sum(x.numel() for x in m.parameters() if x.requires_grad)
def make(api_,sizes):
    import torch
    E,C,b,ns=api_;torch.manual_seed(42)
    vocab={k:{str(i):i+1 for i in range(n)} for k,n in zip(CATS,sizes)};e=E(vocab);c=C(None);a=ns['AlignmentProjectors']();dep={'ehr_head':e.head,'alignment':a,'ehr_head_state':e.head.state_dict(),'cxr_head_state':c.head.state_dict(),'alignment_state':a.state_dict(),'clinical_dim':10,'quality_dim':10}
    mods={k:ns['AttentionFusion']() if k=='attention' else ns['MedFuseStyle']() if k=='medfuse_style' else b(k,seed=42,dependencies=copy.deepcopy(dep)) for k in COUNTS}
    need(count(e)==274561 and count(c)==21285185 and count(a)==116481,'encoder_count');need(all((count(m),trainable(m))==COUNTS[k] for k,m in mods.items()),'fusion_counts')
    return e,c,mods

def inventory(e,c,mods):
    n_e,n_c=count(e),count(c);rows={}
    for k in MODELS:
        module=mods.get(k);head=count(module) if module is not None else 0;tr=trainable(module) if module is not None else 0
        full=(n_e if k=='ehr' else n_c if k=='cxr' else n_e+n_c+head)
        # Copied classifier weights are logically identical upstream weights, but distinct storage in the original modules.
        duplicated=642 if k=='safe_trcg' else 129 if k in GATED else 0
        rows[k]={'fusion_module_parameters':head,'fusion_stage_requires_grad_parameters':tr,'allocated_complete_wrappers_plus_fusion_parameters':full,'logical_parameters_counting_copied_frozen_heads_once':full-duplicated,'nine_context_allocated_parameter_slots':9*full,'nine_context_logical_parameter_slots':9*(full-duplicated),'classifier_copy_parameters':duplicated,'fusion_children':{n:{'allocated':count(m),'requires_grad':trainable(m)} for n,m in module.named_children()} if module is not None else {}}
    return rows

def inputs(device):
    import torch
    torch.manual_seed(42)
    target=device;device=torch.device('cpu')
    def ehr(n):
        return {'values':torch.randn(1,n,17,device=device),'mask':torch.ones(1,n,17,device=device),'delta':torch.zeros(1,n,17,device=device),'categories':torch.zeros(1,n,17,dtype=torch.long,device=device),'times':torch.linspace(0,48,n,device=device).reshape(1,n),'lengths':torch.tensor([n],device=device)}
    final,anchor=ehr(128),ehr(64);anchor['times']*=.5
    b={'ehr_at_48':torch.randn(1,128,device=device),'ehr_at_cxr':torch.randn(1,128,device=device),'cxr':torch.randn(1,512,device=device),'cxr_age':torch.tensor([24.],device=device),'anchor_valid':torch.ones(1,device=device),'ehr_quality':torch.tensor([[.5,.2,.1,.1,.8]],device=device),'cxr_entropy':torch.tensor([.5],device=device)}
    image=torch.randn(1,3,224,224,device=device)
    return ({k:v.to(target) for k,v in final.items()},{k:v.to(target) for k,v in anchor.items()},image.to(target),{k:v.to(target) for k,v in b.items()})

def paths(k,e,c,m,x):
    import torch
    final,anchor,image,b=x
    def sig(x):return torch.sigmoid(x.float())
    def cached():
        if k=='ehr':return sig(e.head(b['ehr_at_48']).reshape(-1))
        if k=='cxr':return sig(c.head(b['cxr']).reshape(-1))
        if k=='late_fusion':return .5*(sig(e.head(b['ehr_at_48']).reshape(-1))+sig(c.head(b['cxr']).reshape(-1)))
        return sig(m(b)['logits'])
    def full():
        if k=='ehr':return sig(e(final))
        if k=='cxr':return sig(c(image))
        z=e.encoder(final);v=c.encoder(image)
        if k=='late_fusion':return .5*(sig(e.head(z).reshape(-1))+sig(c.head(v).reshape(-1)))
        q={**b,'ehr_at_48':z,'cxr':v}
        if k in GATED:q['ehr_at_cxr']=e.encoder(anchor)
        if k=='safe_trcg':
            p=sig(c.head(v).reshape(-1)).clamp(1e-7,1-1e-7);q['cxr_entropy']=-(p*p.log()+(1-p)*(1-p).log())/math.log(2)
        return sig(m(q)['logits'])
    return cached,full

def measure(fn,device,warmup=5,repeats=20):
    import torch
    sync=lambda:torch.cuda.synchronize(device) if device.type=='cuda' else None
    with torch.inference_mode():
        for _ in range(warmup):y=fn();need(y.shape==(1,) and bool(torch.isfinite(y).all()),'synthetic_forward')
        del y;sync()
        base=peak=reserved=None
        if device.type=='cuda':
            base=torch.cuda.memory_allocated(device);torch.cuda.reset_peak_memory_stats(device)
        times=[]
        for _ in range(repeats):
            sync();t=time.perf_counter_ns();y=fn();sync();times.append((time.perf_counter_ns()-t)/1e6);del y
        if device.type=='cuda':peak=torch.cuda.max_memory_allocated(device);reserved=torch.cuda.max_memory_reserved(device)
    ordered=sorted(times);return {'median_ms':statistics.median(times),'mean_ms':statistics.mean(times),'sample_sd_ms':statistics.stdev(times) if repeats>1 else 0.,'p90_ms':ordered[math.ceil(.9*repeats)-1],'min_ms':min(times),'max_ms':max(times),'repeats':repeats,'cuda_baseline_allocated_bytes':base,'cuda_peak_allocated_bytes':peak,'cuda_peak_increment_bytes':None if peak is None else peak-base,'cuda_peak_reserved_bytes':reserved}

def benchmark(e,c,mods,devices,warmup=5,repeats=20):
    import torch,gc
    result={}
    for device in devices:
        device=torch.device(device);result[str(device)]={}
        for k in MODELS:
            m=mods.get(k);active=([e] if k=='ehr' else [c] if k=='cxr' else [e,c]+([m] if m is not None else []))
            for v in active:v.eval().requires_grad_(False).to(device)
            x=inputs(device);cached,full=paths(k,e,c,m,x)
            # Head-only phase keeps full wrappers allocated; memory is reported as baseline+increment, not pure head residency.
            result[str(device)][k]={'cached_feature_prediction':measure(cached,device,warmup,repeats),'encoder_inclusive_prediction':measure(full,device,warmup,repeats)}
            del cached,full,x
            for v in active:v.cpu()
            gc.collect()
            if device.type=='cuda':torch.cuda.empty_cache()
            print('P8 synthetic benchmark:',str(device),k,flush=True)
    return result

def authorization(verification):return {'artifact_type':'TRCG_P8_SYNTHETIC_COMPLEXITY_AUTHORIZATION_V1','runner_sha256':sha(Path(__file__)),'verification_sha256':sha(verification),'settings':SETTINGS,'synthetic_random_initialization_forward_only':True,'clinical_payload_access':False,'checkpoint_deserialization':False,'training':False,'calibration_fit':False,'clinical_inference':False,'evaluation':False}
def main():
    p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--downloads',type=Path,required=True);p.add_argument('--mode',choices=['verify','benchmark'],required=True);a=p.parse_args();repo=a.repo.resolve();d=a.downloads.resolve();v=d/'task1_p8_windows_verification_v1.json';auth=d/'TRCG_P8_SYNTHETIC_COMPLEXITY_AUTHORIZATION_V1.json';out=d/'task1_p8_synthetic_complexity_v1.json';need(not out.exists() and not any(x.with_name(x.name+'.partial').exists() for x in (v,auth,out)),'output_or_partial_exists');pp=pins(repo,d);check_pins(pp)
    import torch,torchvision
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    env={'python':platform.python_version(),'platform':platform.platform(),'processor':platform.processor(),'torch':torch.__version__,'torchvision':torchvision.__version__,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,'torch_threads':torch.get_num_threads()}
    need(torch.cuda.is_available(),'cuda_required_for_comparable_benchmark')
    verified={'artifact_type':'TRCG_P8_WINDOWS_VERIFICATION_V1','status':'PASS','runner_sha256':sha(Path(__file__)),'source_pins':REPO_PINS,'evidence_pins':EVIDENCE_PINS,'protected_pins_verified':True,'nine_preprocessor_hashes_verified':True,'environment':env,'settings':SETTINGS,'no_model_forward_or_clinical_payload_access':True}
    if a.mode=='verify':
        need(not auth.exists(),'authorization_exists');
        if v.exists():need(read(v)==verified,'verification_changed')
        else:write(v,verified)
        print('P8_WINDOWS_VERIFICATION: PASS');return
    need(v.is_file() and read(v)==verified and read(auth)==authorization(v),'authorization_binding')
    sizes=vocab_sizes(repo)
    with tempfile.TemporaryDirectory(prefix='trcg-p8-source-') as tmp:
        api_=api(repo,d,Path(tmp));e,c,mods=make(api_,sizes[0][2]);E=api_[0]
        for f,s,sz in sizes:
            obj=E({k:{str(i):i+1 for i in range(n)} for k,n in zip(CATS,sz)});need(count(obj)==274561,'context_parameter_count');del obj
        inv=inventory(e,c,mods);times=benchmark(e,c,mods,['cpu','cuda:0'])
    check_pins(pp);need(read(auth)==authorization(v),'authorization_changed');need(not out.exists(),'output_exists')
    report={'artifact_type':'TRCG_P8_SYNTHETIC_COMPLEXITY_V1','status':'SYNTHETIC_COMPLEXITY_COMPLETE','runner_sha256':sha(Path(__file__)),'verification_sha256':sha(v),'authorization_sha256':sha(auth),'source_pins':REPO_PINS,'evidence_pins':EVIDENCE_PINS,'environment':env,'settings':SETTINGS,'parameter_counts':inv,'ehr_full_parameters':274561,'cxr_full_parameters':21285185,'alignment_parameters':116481,'ehr_context_parameter_counts_verified':9,'timings':times,'flops_macs':None,'flops_limitation':'No complete supported operator accounting for all architectures; no extrapolation from partial profiler counts.','scope':'Synthetic random weights; single-context batch-one forward only; valid anchor, fixed token lengths. Cached path excludes encoder computation; all wrappers remain allocated. Encoder-inclusive path excludes extraction, collation, quality-feature computation, calibration, transfer and image decoding. No clinical latency claim. Nine-context parameter slots are arithmetic totals, not measured ensemble latency or storage.','aggregate_only':True,'protected_pins_verified_before_after':True,'no_clinical_payload_checkpoint_loading_training_calibration_or_clinical_inference':True}
    write(out,report);print('P8_SYNTHETIC_COMPLEXITY_COMPLETE')
if __name__=='__main__':
    try:main()
    except GateError as exc:
        print('P8_STOPPED: gate='+str(exc),file=sys.stderr);raise SystemExit(1)
    except Exception as exc:
        print('P8_STOPPED:',type(exc).__name__,file=sys.stderr);raise SystemExit(1)
