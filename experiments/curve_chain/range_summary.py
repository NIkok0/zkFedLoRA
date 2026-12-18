"""Audit capacity-16 bit decomposition and commitment-backed range checks."""

from open_summary import paired
from profiles import RANGE as CASES
from tree import log, require


def summary(root,mixed=None,spread=None):
    signed=log(root/'signed.log','Signed21013')
    for outcome,values in [('accepted',(-2**31,2**31-1)),('rejected',(-2**31-1,2**31))]:
        require([(int(s[1]),int(s[2])) for s in signed if s[0]==outcome]==
                [(slot,v) for slot in range(4) for v in values],'signed bounds')
    shapes={}
    for row in log(root/'shapes.log','RangeShapes21013'):
        if row[0]!='capacity':
            continue
        _,cap,flag,n,domain=row
        require(int(domain)==1<<(int(n)+5).bit_length(),'inner domain')
        shapes.setdefault(int(cap),{})['batch' if flag=='true' else 'bits']=[int(n),int(domain)]
    require(set(shapes)=={11,16,19,24} and all(len(v)==2 for v in shapes.values()),'sweep')
    result=paired(root,CASES,None,shapes,batched=True,mixed=mixed,spread=spread)
    result.pop('modules')
    result['arms']={'full':'bits','shared':'batch'}
    result['group_drop_pct']=100*(1-result['shared_s']/result['full_s'])
    return result


if __name__ == '__main__':
    from report import print_summary
    print_summary(summary)
