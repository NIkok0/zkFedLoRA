"""Replay all training paths without a prover. Compare to P3.2.22 if provided."""
import csv
import sys
from io import StringIO
import bench

class Dry:
    def get(self,n,i,o):
        def call(**kw):
            if kw['mode']=='register':
                return dict(commit='dry')
            w=kw['witness']
            assert len(w['clients'])==n and all(len(c['a'])==64*i for c in w['clients'])
            assert len(w['candidate']['a'])==64*o
            return dict(ok=True,state=kw['state'],vk='dry',proof='dry',gen=0,verify=0,size=0,public_bytes=0)
        return dict(mode='dry',vk='dry',constraints=0,domain=0),call,None

if __name__=='__main__':
    baseline = {}
    if len(sys.argv)>2:
        with open(sys.argv[2]) as f:
            baseline={(r['seed'],r['mode'],r['round']):r['end'] for r in csv.DictReader(f)}
    stream=StringIO()
    for e in bench.config['entries']:
        for s in e['failed']:
            for policy in bench.POLICIES:
                bench.chain(Dry(),e['slot'],s,policy,csv.writer(stream),stream)
    rows=list(csv.DictReader(StringIO(stream.getvalue()),fieldnames=bench.FIELDS))
    assert len(rows)==72
    for r in rows:
        if r['policy']=='fixed9':
            assert r['ri']==r['ro']=='9'
        elif baseline:
            assert r['end']==baseline[r['seed'],r['policy'],r['round']]
    print('numeric paths passed',len(rows),'baseline states',len(baseline))
