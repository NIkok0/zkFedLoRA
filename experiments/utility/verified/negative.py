"""Require explicit verification rejection, not a malformed-message error."""
import json,os,subprocess,sys
from loop import R,read,SEEDS,COUNTS

def test(exe):
    keys={n:read(R/f'33201-{j}.json')[0]['vk'] for j,n in enumerate(COUNTS[:2],1)}
    def call(q,valid):
        p=subprocess.run([exe,'-test.run=^TestLoop333$'],env=dict(os.environ,LOOP333='0'),
            text=True,input=json.dumps(q)+'\n',capture_output=True,timeout=30)
        if valid:
            assert p.returncode==0 and 'P333 ' in p.stdout
        else:
            assert p.returncode==1 and any(msg in p.stdout for msg in ('proof rejected', "pairing doesn't match")),p.stdout
    count=0
    for seed in SEEDS:
        for j,n in enumerate(COUNTS,1):
            rows=read(R/f'{seed}-{j}.json')
            for i,row in enumerate(rows):
                q=dict(state=row['state'],expected=row['commit'],plan=row['plan'],proof=row['proof'],
                       key=read(R/f"key-{row['vk']}.json")['key'])
                call(q,True)
                call(dict(q,key=read(R/f'key-{keys[15-n]}.json')['key']),False)
                other=rows[1-i]['plan']['candidate_digest']
                assert other!=row['plan']['candidate_digest']
                call(dict(q,plan=dict(row['plan'],candidate_digest=other)),False)
                count+=1
    assert count==96
    print('PASS',count,'positive controls, wrong keys and swapped candidate digests')
if __name__=='__main__':
    if not __debug__:raise RuntimeError('checks required')
    test(sys.argv[1])
