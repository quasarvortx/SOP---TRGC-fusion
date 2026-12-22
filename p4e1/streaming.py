"""Bounded streaming primitives, no clinical runner or access authorization.
Caller supplies already-authenticated source paths and private staging directory.
Do not persist outputs outside approved local staging. Tests use fabricated CSVs.
"""
import csv, io
from collections import Counter
import pandas as pd
from .availability_extraction import TABLES,identifier

FIELDS=('table','subject_id','hadm_id','stay_id','charttime','storetime','itemid','value','valuenum','valueuom')

def stream_table(path,table,subjects,items,spool,chunk_size,limit_bytes):
    if table not in TABLES or chunk_size<1 or limit_bytes<0:raise ValueError('invalid streaming arguments')
    header=set(pd.read_csv(path,nrows=0).columns)
    required={'subject_id','hadm_id','charttime','storetime','itemid','value','valueuom' if table=='OUTPUTEVENTS' else 'valuenum'}
    if table!='LABEVENTS':required.add('stay_id')
    if not required<=header:raise ValueError('raw schema missing required field')
    cols=sorted(required|({'stay_id'}&header));total=kept=size=0
    for chunk in pd.read_csv(path,usecols=cols,dtype=str,keep_default_na=False,na_filter=False,chunksize=chunk_size,encoding='utf-8'):
        total+=len(chunk);f=chunk.loc[chunk.subject_id.isin(subjects)&chunk.itemid.isin(items)].copy();kept+=len(f)
        f['table']=table
        for c in FIELDS:
            if c not in f:f[c]=''
        for sid,part in f.groupby('subject_id',sort=False):
            if not identifier(sid) or sid not in subjects:raise ValueError('unsafe subject identity')
            dest=spool/(sid+'.csv');buf=io.StringIO(newline='')
            part[list(FIELDS)].to_csv(buf,index=False,header=not dest.exists(),quoting=csv.QUOTE_MINIMAL,lineterminator='\r\n')
            payload=buf.getvalue().encode('utf-8');size+=len(payload)
            if size>limit_bytes:raise RuntimeError('staging limit exceeded')
            with dest.open('ab') as fh:fh.write(payload)
    return {'rows_scanned':total,'selected_rows':kept,'bytes_written':size}


def read_subject(path):
    with path.open(newline='',encoding='utf-8') as fh:
        r=csv.DictReader(fh)
        if tuple(r.fieldnames or ())!=FIELDS:raise ValueError('invalid staging schema')
        for row in r:
            table=row.pop('table');yield table,row
