"""Local metadata-only preflight for Phase 3. No clinical rows, tensors, or network.
Reads raw event headers, non-patient item dictionaries and pinned source/episode hashes.
Outputs aggregate readiness evidence only. Large event-table hashes deferred to full audit.
"""
import argparse,csv,gzip,hashlib,json,re,shutil,sys,tempfile
from collections import Counter
from pathlib import Path

PINS={
 'extractor/mimic3benchmark/preprocessing.py':'f38f134ac683a03a19ad2a34821f6e8d16f6a48b88cc6fb30203fb4c6067cca3',
 'extractor/mimic3benchmark/subject.py':'2d69c317d740da4eb7f2eade1e9e52158b760140cc56e73365ff415391091d26',
 'extractor/mimic3benchmark/resources/itemid_to_variable_map.csv':'86ca1228eabd4731449740916bad5f7b03e9b8bc84c0648e49bab9e72ba5397e',
 'repo/p1r/ehr.py':'f2cbfdfdba4874deefee71863db008f55b2f207d6663434de18bdb4886b218af',
 'repo/p1r/artifacts/cache/trcg_manifest.csv':'13c8ea04c32d6c5f585ddc7004a55ead1f654de91d4328877b16b06c377375cd',
 'ehr/all_stays.csv':'7bac3e1e179c9c596610725b92322e4b1eddbf4af60e4ee8c39d49acc4088dab',
 'repo/p4e1/generated/corrected-availability-v1/episodes-v1/episodes.sqlite3':'9fb9ac85b654386fdfab3da2a972eabede139787940918a7cec3ab220231b22a',
 'repo/p4e1/generated/historical-paired-evaluation-v1/episodes-v1/val/episodes.sqlite3':'3adefd42a6341f5b4c755257a4ac0fa4decaa6a34db0469f5b0142debaf8c7a1',
 'repo/p4e1/generated/historical-paired-evaluation-v1/episodes-v1/test/episodes.sqlite3':'4ee69e4d2cc60387009e13804ab81b124f3027bc7eb2ad1c7ae551ece0a45d2e',
 'repo/p4e1/generated/genuine-no-ap-evaluation-v1/episodes-v1/episodes.sqlite3':'9aba83ccde3880944b4cefeecf590e4f4794ca108dfdbd16e1d7c505c56e74d2',
}
TABLES={'OUTPUTEVENTS':'icu/outputevents.csv.gz','CHARTEVENTS':'icu/chartevents.csv.gz','LABEVENTS':'hosp/labevents.csv.gz'}
VARIABLES={'Fraction inspired oxygen':'FIO2','Oxygen saturation':'SPO2','Temperature':'TEMPERATURE'}
UNIT_FIELDS=('unitname','valueuom','unit','units')
STAGE='setup'
def require(v):
    if not v: raise ValueError('CHECK_FAILED')
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(8<<20),b''):h.update(block)
    return h.hexdigest()
def textopen(p):
    return (gzip.open if p.suffix=='.gz' else open)(p,'rt',encoding='utf-8-sig',newline='')
def header(p):
    with textopen(p) as f:return set(next(csv.reader(f)))
def bucket(s):
    s=re.sub(r'\s+',' ',(s or '').strip().casefold()).replace('°','')
    if not s:return 'MISSING'
    if s in ('%','percent','percentage','pct'):return 'PERCENT'
    if s in ('fraction','ratio','unitless','0-1','decimal'):return 'FRACTION'
    if s in ('c','deg c','degc','celsius','degrees c','degree c'):return 'CELSIUS'
    if s in ('f','deg f','degf','fahrenheit','degrees f','degree f'):return 'FAHRENHEIT'
    if s in ('mmhg','mm hg','torr'):return 'PRESSURE'
    return 'OTHER_UNCLASSIFIED'
def dictionary_summary(p,selected):
    counts={v:Counter() for v in VARIABLES.values()};found=set()
    with textopen(p) as f:
        r=csv.DictReader(f); cols=set(r.fieldnames or []); require('itemid' in cols)
        unit_col=next((k for k in UNIT_FIELDS if k in cols),None)
        for row in r:
            k=row['itemid']
            if k not in selected:continue
            require(k not in found);found.add(k)
            counts[selected[k]][bucket(row.get(unit_col)) if unit_col else 'NO_UNIT_COLUMN']+=1
    return {'unit_column_present':unit_col is not None,'mapped_items_found':len(found),'counts_by_variable':{v:dict(c) for v,c in counts.items()}},found

def read_map(p):
    out={}
    with textopen(p) as f:
        r=csv.DictReader(f);require({'LEVEL2','COUNT','STATUS','ITEMID','MIMIC LABEL'}<=set(r.fieldnames or []))
        for row in r:
            if row['LEVEL2'] and int(row['COUNT'] or 0)>0 and row['STATUS']=='ready':
                k=str(int(row['ITEMID']));require(k not in out);out[k]=row['LEVEL2']
    return out

def selftest():
    with tempfile.TemporaryDirectory() as t:
        p=Path(t)/'map.csv';p.write_text('LEVEL2,COUNT,STATUS,ITEMID,MIMIC LABEL\nTemperature,1,ready,1,A\nOxygen saturation,2,ready,2,B\nTemperature,0,ready,3,C\n',encoding='utf-8')
        m=read_map(p);assert m=={'1':'Temperature','2':'Oxygen saturation'}
        d=Path(t)/'d.csv';d.write_text('itemid,unitname\n1,deg F\n2,%\n3,C\n',encoding='utf-8')
        a,found=dictionary_summary(d,{k:VARIABLES[v] for k,v in m.items()});assert found=={'1','2'};assert a['counts_by_variable']['TEMPERATURE']=={'FAHRENHEIT':1};assert a['counts_by_variable']['SPO2']=={'PERCENT':1}
        d.write_text('itemid,label\n1,A\n',encoding='utf-8');a,found=dictionary_summary(d,{'1':'TEMPERATURE'});assert a['counts_by_variable']['TEMPERATURE']=={'NO_UNIT_COLUMN':1}
        assert bucket('0-1')=='FRACTION' and bucket('torr')=='PRESSURE' and bucket('unknown')=='OTHER_UNCLASSIFIED'
        assert header(d)=={'itemid','label'}
    print('SYNTHETIC_PREFLIGHT_CHECKS_PASS')
def main(a):
    global STAGE
    roots={'repo':a.repo,'extractor':a.extractor,'ehr':a.ehr_root}
    out=a.output.resolve();require(not out.exists());require(not any(out.is_relative_to(p.resolve()) for p in [a.repo,a.extractor,a.ehr_root,a.raw_root]))
    STAGE='pinned_inputs';checks={}
    for n,h in PINS.items():
        root,rel=n.split('/',1);p=roots[root]/rel
        checks[n.replace('/','__')]={'exists':p.is_file(),'sha256_matches':p.is_file() and sha(p)==h}
    STAGE='raw_headers';tables={}
    for name,rel in TABLES.items():
        p=a.raw_root/rel
        if not p.is_file():tables[name]={'exists':False};continue
        fields=header(p);required={'subject_id','hadm_id','charttime','storetime','itemid','value'}|({'stay_id'} if name!='LABEVENTS' else set())|({'valueuom'} if name=='OUTPUTEVENTS' else {'valuenum'})
        tables[name]={'exists':True,'required_fields_present':required<=fields,'explicit_unit_field_present':'valueuom' in fields,'bytes':p.stat().st_size,'historical_raw_hash_verified_here':False}
    STAGE='dictionary_metadata';mapkey='extractor__mimic3benchmark__resources__itemid_to_variable_map.csv';require(checks[mapkey]['sha256_matches'])
    mapping=read_map(a.extractor/'mimic3benchmark/resources/itemid_to_variable_map.csv');require(len(mapping)==114 and len(set(mapping.values()))==17)
    selected={k:VARIABLES[v] for k,v in mapping.items() if v in VARIABLES};require(set(selected.values())==set(VARIABLES.values()))
    dictionaries={};found=set()
    for name,rel in [('ICU_ITEMS','icu/d_items.csv.gz'),('LAB_ITEMS','hosp/d_labitems.csv.gz')]:
        p=a.raw_root/rel
        if not p.is_file():dictionaries[name]={'exists':False};continue
        h=sha(p);summary,ids=dictionary_summary(p,selected);require(sha(p)==h);found.update(ids);dictionaries[name]={'exists':True,'current_sha256':h,**summary}
    r={'schema':'P11B_PREPROCESSING_PREFLIGHT_V1','aggregate_only':True,'status':'COMPLETE' if all(v['sha256_matches'] for v in checks.values()) and all(v.get('required_fields_present') for v in tables.values()) and all(v['exists'] for v in dictionaries.values()) else 'INPUT_GAPS','pinned_input_checks':checks,'event_header_checks':tables,'mapping_items':len(mapping),'mapping_variables':len(set(mapping.values())),'target_items_by_variable':dict(Counter(selected.values())),'dictionary_metadata':dictionaries,'target_items_not_found_in_either_dictionary':len(set(selected)-found),'free_scratch_gib':round(shutil.disk_usage(a.repo).free/(1<<30),2),'no_event_rows_read':True,'no_episode_payload_decoded':True,'limitations':['Dictionary item counts are not observation counts. Unit buckets are provisional lexical categories, not clinically validated conversion rules.','Raw event hashes are not verified in this header-only preflight.','Full replay and effective-cell impact remain pending.']}
    STAGE='output';out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf-8') as f:json.dump(r,f,indent=2,sort_keys=True);f.write('\n')
    print('PREFLIGHT_'+r['status']);print('UPLOAD THIS FILE: '+str(out))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--self-test',action='store_true');p.add_argument('--repo',type=Path);p.add_argument('--extractor',type=Path);p.add_argument('--ehr-root',type=Path);p.add_argument('--raw-root',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
    try:
        if a.self_test:selftest()
        else:main(a)
    except Exception as e:
        print('PREFLIGHT_STOPPED:',STAGE,type(e).__name__,file=sys.stderr);sys.exit(1)
