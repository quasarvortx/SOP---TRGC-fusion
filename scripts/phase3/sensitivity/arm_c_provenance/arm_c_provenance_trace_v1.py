#!/usr/bin/env python3
"""Read-only, metadata-only historical admissions provenance trace.
Never reads clinical records, tensor DBs, checkpoint bytes or clinical holdouts.
"""
import argparse, hashlib, json, re, subprocess, sys
from pathlib import Path
EXPECTED = 'a9584ed88e9ed664a2f66f86a5cf9fd175c8bb0af50e3b6115598b19e978384e'
SHA = re.compile(r'(?<![0-9a-f])[0-9a-f]{64}(?![0-9a-f])',re.I)
FILES = ('p1/P1_evidence.json','p1/raw_admissions_manifest.json','p1/admissions_manifest.json')

def git(root,*args):
    return subprocess.run(['git','-C',str(root),*args],capture_output=True,timeout=20,check=False)

def text_summary(data):
    if len(data)>2_000_000: return {'skipped':'oversize'}
    s=data.decode('utf8','replace').lower()
    h=SHA.findall(s)
    return {'sha256':hashlib.sha256(data).hexdigest(),'mentions_admissions':('admissions' in s),
        'mentions_version':('version' in s or 'historical' in s or 'date' in s),
        'expected_admissions_hash_present':EXPECTED in h,
        'sha_token_count':len(h)}

def main():
    a=argparse.ArgumentParser()
    a.add_argument('--repo',required=True,type=Path)
    a.add_argument('--survey',required=True,type=Path)
    a.add_argument('--output',required=True,type=Path)
    a.add_argument('--self-test',action='store_true')
    x=a.parse_args()
    assert text_summary(b'{"admissions":"version","sha256":"'+EXPECTED.encode()+b'"}')['expected_admissions_hash_present']
    if x.self_test:
        print('ARM_C_METADATA_TRACE_SELF_TEST_PASS'); return
    root=x.repo.resolve(strict=True)
    survey_path=x.survey.resolve(strict=True)
    out=x.output.resolve()
    if out.exists() or out.is_relative_to(root): raise RuntimeError('OUTPUT_EXISTS_OR_INSIDE_REPO')
    survey=json.loads(survey_path.read_text())
    if survey.get('status')!='HISTORICAL_PROVENANCE_UNRESOLVED': raise RuntimeError('UNEXPECTED_SURVEY_STATUS')
    report={'schema':'P11E_ARM_C_HISTORICAL_PROVENANCE_TRACE_V1','status':'EVIDENCE_REVIEW_REQUIRED',
            'source_survey_sha256':hashlib.sha256(survey_path.read_bytes()).hexdigest(),
            'no_clinical_rows_read':True,'no_tensors_read':True,'no_training':True,
            'historical_holdout_access':False,'metadata_trace':[],
            'historical_version_authenticated':False,'source_version_attestation':'NOT_ESTABLISHED',
            'blocker':'A candidate hash in metadata or git is not independent evidence of the admissions version used by the original experiment.'}
    # Strict whitelist: no recursive scanning and no reading arbitrary repo files.
    for rel in FILES:
        p=root/rel
        ent={'relative_path':rel,'workspace_exists':p.is_file() and not p.is_symlink()}
        if ent['workspace_exists'] and p.stat().st_size<=2_000_000:
            ent['workspace_metadata']=text_summary(p.read_bytes())
        log=git(root,'log','--all','--format=%H','--',rel)
        if log.returncode==0:
            commits=[s for s in log.stdout.decode('ascii','replace').splitlines() if re.fullmatch(r'[0-9a-f]{40}',s)][:30]
            ent['git_revision_count_inspected']=len(commits)
            ent['git_revisions']=[]
            for commit in commits:
                blob=git(root,'show',f'{commit}:{rel}')
                if blob.returncode==0:
                    ent['git_revisions'].append({'commit':commit,**text_summary(blob.stdout)})
        else: ent['git_history_available']=False
        report['metadata_trace'].append(ent)
    report['expected_admissions_sha256_from_survey']=survey.get('current_admissions_sha256_expected')
    report['independently_authenticated']=False
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf8') as f: json.dump(report,f,indent=2,sort_keys=True);f.write('\n')
    print('ARM_C_METADATA_TRACE_COMPLETE status=EVIDENCE_REVIEW_REQUIRED no_training=true')
    print(str(out))
if __name__=='__main__':
    try: main()
    except Exception as exc:
        print(f'ARM_C_METADATA_TRACE_STOPPED {type(exc).__name__}: {exc}',file=sys.stderr)
        sys.exit(1)
