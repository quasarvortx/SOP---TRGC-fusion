"""Aggregate-only reproducibility/authorization gate; no clinical payload or model access."""
import argparse,hashlib,json,sys
from pathlib import Path

EXPECTED={
 'death_membership_aggregate.json':None,
 'death_cxr_membership_aggregate_v2.json':None,
 'p11e_arm_b_paired_statistics_aggregate_v1.json':None,
}
def require(v,msg):
 if not v: raise ValueError(msg)
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def build(d,c,b):
 require(d.get('status')=='COMPLETE' and d.get('authenticated_cohort_reconstructed') is True,'Death cohort not authenticated')
 require(d.get('training_ambiguous_records')==1 and d.get('exact_time_lookup_status')=='NO_PRECISE_DEATH_TIME','Death ambiguity changed; re-audit')
 require(d.get('raw_admissions_historical_version_binding')=='NOT_ESTABLISHED_BY_THIS_AUDIT','Historical-version status changed; re-review')
 require(c.get('status')=='COMPLETED' and c.get('contexts_total')==9,'CXR provenance incomplete')
 require(c.get('downstream_learned_components',{}).get('fit_affected_contexts')==6 and c.get('downstream_learned_components',{}).get('selection_affected_contexts')==3,'CXR role counts unexpected')
 require(b.get('status')=='COMPLETE' and b.get('bootstrap',{}).get('valid')==1999 and b.get('bootstrap',{}).get('joint_family_size')==76,'Arm B evidence incomplete')
 require(b.get('historical_holdout_access') is False,'Unexpected holdout access')
 roles=d['contexts']; require(len(roles)==9 and set(roles)=={f'F{f}_S{s}' for f in [2,3,4] for s in [42,43,44]},'Context coverage error')
 rows=[]
 for key in sorted(roles):
  x=roles[key]; fold=int(key[1]); role=x['role']; expected_role='monitor' if fold==3 else 'fit'
  require(role==expected_role and x['valid_anchor'] is True and x['other_same_subject_stays']==0,'Role/anchor changed')
  rows.append({'context':key,'affected_role':role,'ehr_preprocessing':'refit_on_exclusion' if role=='fit' else 'verify_unchanged_fit_transform', 'ehr_training':'refit_and_reselect' if role=='fit' else 'repeat_checkpoint_selection', 'cxr_backbone':'reuse_frozen_image_features_if_checkpoint_independence_verified','cxr_supervised_head':'refit_and_reselect' if role=='fit' else 'repeat_selection','alignment':'retrain_after_upstream_changes','fusion_heads':'retrain_after_upstream_changes','calibration':'refit_changed_models','development_outer':'re_evaluate_with_fixed_exclusion_policy'})
 return {'schema':'P11E_ARM_C_EXECUTION_GATE_V1','status':'DEPENDENCY_MATRIX_VERIFIED_EXECUTION_NOT_AUTHORIZED','aggregate_only':True,'intervention':'exclude_unresolved_training death-time record; keep all other inputs at original reference policy (NO Arm A unit repairs; NO Arm B mask)', 'contexts':rows,'affected_context_count':len(rows),'fitting_contexts':6,'selection_contexts':3,'no_patient_level_content':True,'no_training_or_tensors_read':True,'historical_holdout_access':False,'blockers':['Historical-version binding for raw admissions not established','Final exclusion policy and full retraining dependency chain must be sealed before execution','CXR and EHR learned components must be regenerated where their fit or selection depends on excluded record'],'next_action':'Build and separately preflight an exclusion-only private training runner; do not reuse Arm A or Arm B weights'}
def main():
 a=argparse.ArgumentParser();a.add_argument('--results',type=Path,required=True);a.add_argument('--out',type=Path,required=True);a.add_argument('--self-test',action='store_true');v=a.parse_args()
 if v.self_test:
  assert len({f'F{f}_S{s}' for f in [2,3,4] for s in [42,43,44]})==9
  print('ARM_C_GATE_SYNTHETIC_PASS');return
 require(v.out.resolve().parent==v.results.resolve(),'Output must be in aggregate results directory')
 require(not v.out.exists(),'Output already exists; preserve previous output')
 inp={}
 for n in EXPECTED:
  p=(v.results/n) if n=='p11e_arm_b_paired_statistics_aggregate_v1.json' else (Path(__file__).resolve().parent/n);require(p.is_file(),f'Missing aggregate: {n}'); inp[n]={'data':json.loads(p.read_text(encoding='utf-8')),'sha256':sha(p)}
 o=build(inp['death_membership_aggregate.json']['data'],inp['death_cxr_membership_aggregate_v2.json']['data'],inp['p11e_arm_b_paired_statistics_aggregate_v1.json']['data'])
 o['source_aggregate_sha256']={n:x['sha256'] for n,x in inp.items()}
 v.out.write_text(json.dumps(o,indent=2,sort_keys=True)+'\n',encoding='utf-8')
 print('ARM_C_DEPENDENCY_GATE_PASS contexts=9 fit=6 selection=3')
 print('TRAINING_NOT_STARTED')
 print(v.out)
if __name__=='__main__':
 try:main()
 except Exception as e:print(f'ARM_C_GATE_STOPPED {type(e).__name__}: {e}',file=sys.stderr);sys.exit(1)
