"""Portable path adapter for the authenticated Arm B calibration runner.

This adaptation did not produce the historical result.  It changes only path
configuration; all private inputs and execution authorization remain external.
Original SHA-256: d3718967acb4d8c3d395ec8c830ee877be03d1b8e785eabeff979b4b305951cf.
"""

from pathlib import Path
from types import SimpleNamespace
from contextlib import closing
import argparse, sys, json, copy, hashlib, traceback
import importlib.util
import numpy as np
import torch

DL = REPO = RES = None
F="e5b5db9599709a80509009c00e0167eb0babc2ba8e5e959cbee48d1599bb5905"
W="e62e97a0370e29dd86903f8c00e88eeff10d6f56ce316728eac7ebd5f27cb33d"
C="9c34f80020a99363eeab85db0d487ae7a6c1edbacb8f0fc226bcf3d6eb5a38ef"
STAGE="setup"

def main(argv=None):
    global STAGE, DL, REPO, RES
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("mode", choices=("preflight", "run"))
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--downloads", type=Path, required=True)
    parser.add_argument("--results", type=Path)
    args = parser.parse_args(argv)
    mode = args.mode
    REPO = args.repo.resolve(strict=True)
    DL = args.downloads.resolve(strict=True)
    RES = (args.results or DL / "TRCG_Phase3_Results").resolve(strict=True)
    path=DL/"TRCG_P11E_ARM_B_FUSION_V1_SLIM"/"train_arm_b_fusion.py"
    assert hashlib.sha256(path.read_bytes()).hexdigest()==W
    sp=importlib.util.spec_from_file_location("_arm_b_trained",path)
    w=importlib.util.module_from_spec(sp)
    sys.modules[sp.name]=w
    sp.loader.exec_module(w)
    need=w.need; read=w.read; pin=w.pin; sha=w.sha; load=w.load
    code=sha(__file__); dev=torch.device("cuda:0")
    need(torch.cuda.is_available(),"CUDA_REQUIRED")
    STAGE="source_pins"
    bp=DL/"TRCG_P11E_ARM_B_ALIGNMENT_V1"
    b=load("_alignment_b",bp/"train_arm_b.py",w.RUNNER)
    al=load("_alignment_a",DL/"TRCG_P11E_ARM_A_ALIGNMENT_V1.py",w.AL)
    fu=load("_fusion_original",DL/"TRCG_P11E_ARM_A_FUSION_V1"/"TRCG_P4E6_FUSION_RUNNER_V1.py",w.FU)
    cal=load("_calibration_original",DL/"TRCG_P11E_ARM_A_CALIBRATION_V1"/"TRCG_P4E7A_CALIBRATION_RUNNER_V1.py",C)
    pkg=DL/"TRCG_P11E_ARM_A_EHR_TRAINING_V11"
    e=al.load(pkg/"train_arm_a_ehr.py")
    state=e.inputs(SimpleNamespace(repo=REPO,source=pkg/"source",results=RES))
    repo,results,pins,_,s1,core,j,g,api,_,_,orig,_,ref=state
    fp=pin(RES/"p11e_arm_b_fusion_aggregate_v1.json",F)
    ap=pin(RES/"p11e_arm_b_alignment_aggregate_v1.json",w.ALIGNMENT)
    pp=pin(bp/"task1_p4e5d_stage1_pilot_f2_s42_v1.json",w.PILOT)
    rp=pin(bp/"task1_p4e5d_stage1_remaining_v1.json",w.REMAINING)
    fa,aa=read(fp),read(ap)
    prior=w.index(read(pp)["runs"]+read(rp)["runs"])
    ar=w.verify_aggregate(aa,prior); fr=w.index(fa["runs"])
    need(fa["status"]=="COMPLETE" and fa["completed_training_stages"]==36 and fa["runner_sha256"]==W and fa["alignment_aggregate_sha256"]==w.ALIGNMENT and tuple(fa["models"])==w.MODELS,"FUSION_GATE")
    need(w.canon({str(k.relative_to(repo)).replace(chr(92),"/"):v for k,v in pins.items() if k.is_relative_to(repo)})==fa["source_inventory_sha256"],"SOURCE_INVENTORY")
    need(s1.environment(dev)==fa["environment"]==aa["environment"],"ENVIRONMENT")
    pins.update({fp:F,ap:w.ALIGNMENT,pp:w.PILOT,rp:w.REMAINING,path:W,Path(b.__file__):w.RUNNER,Path(al.__file__):w.AL,Path(fu.__file__):w.FU,Path(cal.__file__):C,pkg/"train_arm_a_ehr.py":al.EHR_RUNNER})
    e.seal(pins)
    from p5.calibration import fit_positive_slope_platt as fit
    from p5.hashing import ordered_string_hash,seal_record,verify_record_seal
    from p5.production_context import production_run_root
    from src.models.trcg_encoders import CXRMortality
    cr,rr=[al.proof(n,DL,repo) for n in al.PROOFS]
    need(aa["cxr_proof_sha256"]==al.PROOFS and cr["status"]==rr["status"]=="PASS" and rr["controls_pass"] is True and rr["control_joint_exact_rows"]==81 and rr["outer_joint_exact_rows"]==8832,"CXR_PROOF")
    cm,rm=w.index(cr["runs"]),w.index(rr["runs"])
    fapi=fu.import_fusion_api()
    work=repo/"phase3_p11e_arm_b_v1"
    oldroot=repo/"p4e1/generated/corrected-availability-v1/stage1-training-v1"
    out=s1.ensure_dir(work/"private_calibration_v1")
    pre=RES/"p11e_arm_b_calibration_preflight_v1.json"
    output=RES/"p11e_arm_b_calibration_aggregate_v1.json"
    base=dict(scope="arm_b_development_calibration_only",fusion_aggregate_sha256=F,alignment_aggregate_sha256=w.ALIGNMENT,runner_sha256=code,original_calibration_source_sha256=C,source_inventory_sha256=fa["source_inventory_sha256"],schedule_sha256=fa["schedule_sha256"],environment=fa["environment"],models=list(w.MODELS))
    fbase={k:fa[k] for k in ("runner_sha256","gate_sha256","original_fusion_source_sha256","alignment_aggregate_sha256","original_stage1_aggregate_sha256s","source_inventory_sha256","schedule_sha256","environment","scope","models","unchanged_fusion_models","recipes","same_subject_masking","unit_repairs")}
    rows=[]
    with s1.writer_lock(out):
        STAGE="synthetic_calibration"
        if mode=="preflight":
            threads=torch.get_num_threads()
            try: checks=cal.synthetic(api,core,g,fu,fapi,fit,ordered_string_hash,dev)
            finally: torch.set_num_threads(threads)
            need(checks==dict(calibration_role_guard=True,invalid_anchor_bypass=True,frozen_forward=True,subject_overlap_rejected=True,positive_platt_fits=9,cxr_entropy_control=True),"SYNTHETIC_CHECK")
        else:
            pr=read(pre)
            need(pr["status"]=="PASS" and pr["checked_contexts"]==9 and all(pr.get(k)==v for k,v in base.items()),"PREFLIGHT_GATE")
            pins[pre]=sha(pre)
        for f in (2,3,4):
            STAGE=f"role_f{f}"
            e.seal(pins)
            with closing(g.open_db(ref/f"fold{f}"/"tensors.sqlite3")) as conn:
                raw=conn.execute("SELECT stay_id,subject_id,label,role FROM tensors ORDER BY ordinal").fetchall()
                need(len(raw)==4908 and len({r[0] for r in raw})==4908 and set(r[3] for r in raw)=={"fit","monitor","calibration","outer_evaluation"},"ROLE_GRID")
                rolemap={}
                for _,sub,_,role in raw: rolemap.setdefault(sub,set()).add(role)
                need(all(len(v)==1 for v in rolemap.values()),"SUBJECT_OVERLAP")
                ds=cal.CalibrationDataset(conn,"calibration",[r[:3] for r in raw if r[3]=="calibration"],g.unpack_tensor)
            forbidden={str(r[1]) for r in raw if r[3]!="calibration"}
            cc=dict(stays=len(ds),subjects=len(ds.subjects),deaths=int(ds.labels.sum()),invalid_anchors=sum(r[-1] is None for r in ds.rows))
            expected=ordered_string_hash([r[1] for r in ds.rows])
            for s in (42,43,44):
                STAGE=f"bind_f{f}_s{s}"
                e.seal(pins)
                t,r,q,tr=fr[f,s],ar[f,s],prior[f,s],orig[f,s]
                need(cc==tr["roles"]["calibration"] and cc["stays"]==785,"CALIBRATION_COUNTS")
                old=oldroot/f"fold{f}"/f"seed{s}"
                ardir=work/"private_alignment_v1"/f"fold{f}"/f"seed{s}"/"alignment"
                vocab=read(ref/f"fold{f}"/f"seed{s}"/"ehr_preprocessor.json")["categorical_vocab"]
                api.configure_reproducibility(s,device=dev)
                ehr,ec=b.completed_original(s1,old/"ehr",q["ehr"],api.EHRMortality(vocab).to(dev))
                ra,ac=b.completed_original(s1,old/"alignment",q["alignment"],api.AlignmentProjectors().to(dev))
                need(ec["tensor_database_sha256"]==ac["tensor_database_sha256"]==tr["fold_tensor_database_sha256"] and ac["ehr_best_sha256"]==r["ehr_best_sha256"],"ORIGINAL_LINEAGE")
                rh=ac["representation_hashes"]
                alignment=w.load_completed_alignment(s1,ardir,w.alignment_contract(aa,r,rh),r,api.AlignmentProjectors().to(dev))
                original=production_run_root(outer_fold=f,seed=s)
                need(original.is_relative_to(repo/"p5/generated") and cm[f,s]["cxr_checkpoint_sha256"]==r["cxr_checkpoint_sha256"],"CXR_LINEAGE")
                vis,local=al.cxr_inputs(original,cm[f,s],rm[f,s],ds,"calibration",j)
                local.update({old/"ehr"/"best.pt":r["ehr_best_sha256"],old/"alignment"/"best.pt":r["reference_alignment_best_sha256"],ardir/"best.pt":r["best_sha256"]})
                cp=original/"context/b2/cxr_encoder"/"best.pt"
                pin(cp,r["cxr_checkpoint_sha256"])
                cxr=CXRMortality(None)
                cxr.load_state_dict(torch.load(cp,map_location="cpu",weights_only=True)["model"],strict=True)
                cxr.requires_grad_(False).eval()
                dep=dict(ehr_head_state=s1.state_cpu(ehr.head),cxr_head_state=s1.state_cpu(cxr.head),alignment_state=s1.state_cpu(alignment),ehr_head=copy.deepcopy(ehr.head).cpu(),alignment=copy.deepcopy(alignment).cpu(),clinical_dim=10,quality_dim=10)
                checkpoint={n:t["models"][n]["best_sha256"] for n in w.MODELS}
                bind={**base,"fold":f,"seed":s,"role_counts":cc,"tensor_database_sha256":tr["fold_tensor_database_sha256"],"calibration_cxr_sha256":cm[f,s]["roles"]["calibration"]["cxr_representation_sha256"],"checkpoint_sha256":checkpoint,"alignment_best_sha256":r["best_sha256"]}
                dest=s1.ensure_dir(out/f"fold{f}"/f"seed{s}")/"calibrators.json"
                records={}; arr=None; err=None
                if mode=="run" and dest.exists():
                    bundle=read(dest);verify_record_seal(bundle,label="arm_b_bundle")
                    need(bundle["binding"]==bind,"BUNDLE_BINDING")
                    records=bundle["calibrators"];err=bundle["cxr_entropy_max_abs_error"]
                elif mode=="run":
                    STAGE=f"representations_f{f}_s{s}"
                    arr=al.build_rep(cal,api,ehr,ds,vis,dev,f"arm=B fold={f} seed={s} role=calibration")
                    al.check_rep(arr,ds,vis);fu.verify_arrays(arr)
                    _,err=cal.cxr_logits(cxr.head,arr)
                for n in w.MODELS:
                    STAGE=f"checkpoint_{n}_f{f}_s{s}"
                    model=fu.build_model(fapi,n,s,dep,torch.device("cpu"))
                    req={**fbase,"fold":f,"seed":s,"model":n,"recipe":fa["recipes"][n],"model_environment":fa["environment"],"roles":["fit","monitor"],"role_counts":r["roles"],"ehr_best_sha256":r["ehr_best_sha256"],"alignment_best_sha256":r["best_sha256"],"reference_alignment_best_sha256":r["reference_alignment_best_sha256"],"cxr_checkpoint_sha256":r["cxr_checkpoint_sha256"],"representation_sha256":r["representation_sha256"],"representation_hashes":rh}
                    mpath=work/"private_fusion_v1"/f"fold{f}"/f"seed{s}"/n
                    h=t["models"][n]
                    need(w.canon(req)==h["contract_sha256"],"FUSION_CONTRACT")
                    cal.load_best(s1,mpath,h,model,req,local)
                    need(read(mpath/"complete.json")["history_sha256"]==h["history_sha256"],"HISTORY_BINDING")
                    if arr is not None:
                        logits=cal.fusion_logits(model,fu.features(fapi,n,arr))
                        records[n]=cal.fit_one(fit,arr,logits,expected,forbidden,checkpoint[n],tr["original_role_manifest_sha256"],tr["corrected_split_fingerprint"],F,code)
                    del model
                e.seal(local)
                if mode=="run":
                    need(set(records)==set(w.MODELS),"CALIBRATOR_GRID")
                    for n,v in records.items():
                        verify_record_seal(v,label="arm_b_calibrator");m=v["metadata"]
                        need(m["raw_checkpoint_sha256"]==checkpoint[n] and m["calibration_subject_hash"]==expected and m["record_count"]==785 and m["fit_role"]=="calibration" and m["configuration_sha256"]==F and m["code_sha256"]==code and m["role_manifest_sha256"]==tr["original_role_manifest_sha256"] and m["split_fingerprint"]==tr["corrected_split_fingerprint"] and v["slope"]>0 and np.isfinite([v["slope"],v["intercept"]]).all() and v["optimization"]["converged"],"CALIBRATOR_BINDING")
                    e.write_once(dest,seal_record(dict(binding=bind,calibrators=records,cxr_entropy_max_abs_error=err)))
                    rows.append(dict(fold=f,seed=s,role_counts=cc,bundle_sha256=sha(dest),models={n:dict(slope=v["slope"],intercept=v["intercept"],seal_sha256=v["seal_sha256"],raw_checkpoint_sha256=checkpoint[n]) for n,v in records.items()},cxr_entropy_max_abs_error=err))
                print(f"P11E_ARM_B_CALIBRATION_{mode.upper()}_PASS fold={f} seed={s}",flush=True)
                del ehr,ra,alignment,cxr,dep,vis,arr
                torch.cuda.empty_cache()
        e.seal(pins)
        if mode=="preflight":
            e.write_once(pre,{**base,"status":"PASS","checked_contexts":9,"checks":checks,"calibration_fit":False})
            print("P11E_ARM_B_CALIBRATION_PREFLIGHT_PASS",flush=True)
        else:
            need(len(rows)==9 and sum(len(r["models"]) for r in rows)==36,"FINAL_GRID")
            e.write_once(output,{**base,"status":"COMPLETE","aggregate_only":True,"completed_contexts":9,"completed_calibration_fits":36,"logical_calibration_stays":7065,"runs":rows,"training":False,"raw_scan":False,"outer_evaluation":False,"historical_holdout_access":False})
            print("UPLOAD: "+str(output),flush=True)

if __name__=="__main__":
    try:main()
    except Exception as exc:
        tag=str(exc)
        print(json.dumps(dict(status="STOPPED",stage=STAGE,exception=type(exc).__name__,category=tag if tag.replace("_","").isalnum() and tag.isupper() else "LOCAL_CHECK_FAILED",frames=[dict(file=Path(f.filename).name,function=f.name,line=f.lineno) for f in traceback.extract_tb(exc.__traceback__)[-6:]])),file=sys.stderr,flush=True)
        sys.exit(1)
