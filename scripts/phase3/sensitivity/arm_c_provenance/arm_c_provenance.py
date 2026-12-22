#!/usr/bin/env python3
"""Read-only aggregate-only provenance survey. Does not open clinical rows/tensors/models."""
import argparse, hashlib, json, os, re, sys
from pathlib import Path

EXPECTED_SOURCE='a9584ed88e9ed664a2f66f86a5cf9fd175c8bb0af50e3b6115598b19e978384e'
DENY={'private_work','private','data','datasets','cache','generated','checkpoints','weights','__pycache__','.git','.venv','venv','node_modules','raw'}
# Inspect only small structured provenance documents, never patient rows, emails, or logs.
ALLOWED_EXT={'.json','.yaml','.yml','.toml'}
MAX_BYTES=2_000_000
MAX_FILES=3000
SHA_RE=re.compile(r'(?<![a-fA-F0-9])[a-fA-F0-9]{64}(?![a-fA-F0-9])')

def sha_file(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
 return h.hexdigest()

def survey(root):
 matches=[]; scanned=0; skipped=0
 for base,dirs,files in os.walk(root,followlinks=False):
  dirs[:]=sorted(d for d in dirs if d.lower() not in DENY and not d.lower().startswith('private_') and not (Path(base)/d).is_symlink())
  for fn in sorted(files):
   p=Path(base)/fn
   if p.suffix.lower() not in ALLOWED_EXT or p.is_symlink(): continue
   if scanned>=MAX_FILES: return matches,scanned,skipped,True
   try:
    if p.stat().st_size>MAX_BYTES: skipped+=1;continue
    s=p.read_text(encoding='utf-8')
   except (OSError,UnicodeError):skipped+=1;continue
   scanned+=1
   lo=s.lower()
   # Return only metadata filenames and evidence types; never content or arbitrary hash excerpts.
   if ('admissions' in lo or 'raw_admissions' in lo) and ('sha256' in lo or 'historical' in lo or 'version' in lo):
    found=[x.lower() for x in SHA_RE.findall(s)]
    matches.append({'relative_metadata_path':str(p.relative_to(root)).replace('\\','/'),
                    'has_current_lookup_sha256':EXPECTED_SOURCE in found,
                    'metadata_contains_version_language':('historical' in lo or 'version' in lo),
                    'sha256_tokens_present':len(found)})
 return matches,scanned,skipped,False

def build(gate,matches,scanned,skipped,truncated,raw_observed):
 assert gate['status']=='DEPENDENCY_MATRIX_VERIFIED_EXECUTION_NOT_AUTHORIZED'
 assert len(gate['contexts'])==9 and gate['fitting_contexts']==6 and gate['selection_contexts']==3
 assert len(gate['blockers'])>=1 and gate['no_patient_level_content'] is True
 # Merely finding a SHA string in a file CANNOT establish a historical version.
 return {'schema':'P11E_ARM_C_PROVENANCE_SURVEY_V1','status':'HISTORICAL_PROVENANCE_UNRESOLVED',
  'aggregate_only':True,'no_training':True,'no_tensors_read':True,'no_clinical_rows_read':True,
  'historical_holdout_access':False,'source_gate_sha256':None,
  'historical_version_authenticated':False,'current_admissions_sha256_expected':EXPECTED_SOURCE,
  'current_admissions_sha256_observed':raw_observed,
  'current_admissions_hash_matches_previous_audit':None if raw_observed is None else raw_observed==EXPECTED_SOURCE,
  'metadata_documents_scanned':scanned,'metadata_documents_skipped':skipped,'metadata_scan_truncated':truncated,
  'candidate_metadata_files':matches,
  'policy':{'exclude_only_the_1_retained_training_record_with_unresolved_death_time':True,
   'exclude_before_preprocessing_fit_and_checkpoint_selection':True,
   'no_imputation_or_invented_death_timestamp':True,'no_arm_a_unit_repairs':True,'no_arm_b_masking':True,
   'regenerate_ehr_and_cxr_learned_dependencies':True,
   'preserve_historical_holdouts':True},
  'affected_contexts':9,'refit_fit_contexts':6,'repeat_selection_contexts':3,
  'next_required_evidence':'Dated original raw admissions manifest, exact SHA or signed artifact/version lineage tied to the original reference experiment; independent record exclusion policy approval. A current-file SHA alone is insufficient.',
  'blockers':['Historical admissions version must be bound to the original experiment via independent provenance before Arm C training'],
  'candidate_matches_are_not_authentication':True}

def main():
 a=argparse.ArgumentParser()
 a.add_argument('--repo',type=Path,required=True)
 a.add_argument('--gate',type=Path,required=True)
 a.add_argument('--output',type=Path,required=True)
 a.add_argument('--raw-admissions',type=Path)
 a.add_argument('--self-test',action='store_true')
 opt=a.parse_args()
 if opt.self_test:
  v=build({'status':'DEPENDENCY_MATRIX_VERIFIED_EXECUTION_NOT_AUTHORIZED','contexts':[{}]*9,'fitting_contexts':6,'selection_contexts':3,'blockers':['a'],'no_patient_level_content':True},[],0,0,False,None)
  assert v['historical_version_authenticated'] is False and v['policy']['no_arm_b_masking']
  print('ARM_C_PROVENANCE_SYNTHETIC_PASS');return
 repo=opt.repo.resolve(strict=True); gate_path=opt.gate.resolve(strict=True)
 output=opt.output.resolve()
 if output.exists() or output.is_relative_to(repo):raise RuntimeError('OUTPUT_EXISTS_OR_INSIDE_REPO')
 gate=json.loads(gate_path.read_text(encoding='utf-8'))
 matches,scanned,skipped,truncated=survey(repo)
 observed=None
 if opt.raw_admissions:
  raw=opt.raw_admissions.resolve(strict=True)
  if not raw.is_file() or raw.suffix.lower() not in ('.csv','.gz'):raise RuntimeError('INVALID_RAW_ADMISSIONS_PATH')
  # Hash bytes only: never parse or emit rows.
  observed=sha_file(raw)
 result=build(gate,matches,scanned,skipped,truncated,observed)
 result['source_gate_sha256']=sha_file(gate_path)
 output.parent.mkdir(parents=True,exist_ok=True)
 with output.open('x',encoding='utf-8') as f:json.dump(result,f,indent=2,sort_keys=True);f.write('\n')
 print('ARM_C_PROVENANCE_SURVEY_COMPLETE historical_version=UNRESOLVED files='+str(scanned))
 print('NO_TRAINING_STARTED')
 print(str(output))

if __name__=='__main__':
 try:main()
 except Exception as e:
  print('ARM_C_PROVENANCE_STOPPED '+type(e).__name__+': '+str(e),file=sys.stderr)
  sys.exit(1)
