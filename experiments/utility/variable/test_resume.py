"""Synthetic continuity checks only. Does not prove or time anything."""
import unittest
from resume import digest, validate


class Checkpoint(unittest.TestCase):
    def test_continuity(self):
        rows,keys=[],{}
        head='genesis'
        for n,num in enumerate((4,11,4,11),1):
            mode='shared' if num==4 else 'dense'
            vk=str(num)
            keys[vk]=dict(clients=num,rank=9,out=9,mode=mode,vk=vk,domain=1,constraints=1)
            for k in ('out_proj','v_proj'):
                token=digest(['variable-v1',34102,'fixed9',n,k,num,9,9,'inputs',mode,vk,'commit',head])
                proof=digest([token,'dummy'])
                head=digest([token,proof])
                rows.append(dict(seed='34102',policy='fixed9',round=str(n),clients=str(num),
                                 layer=k,ri='9',ro='9',start=str(n-1),end=str(n),binding='inputs',
                                 mode=mode,vk=vk,domain='1',constraints='1',param='0',act='0',
                                 gen='1',verify='1',size='1',public_bytes='1',commit='commit',
                                 state=token,proof=proof))
        def check(data):
            validate(dict(rows=data,keys=keys,signature='test'),34102,'fixed9','test')
        check(rows)
        for broken in (rows[:-1],rows[::-1],rows[:2]+[dict(rows[2],start='bad')]+rows[3:],
                       [dict(rows[0],act='.0021')]+rows[1:],[dict(rows[0],proof='bad')]+rows[1:]):
            with self.assertRaises(AssertionError):
                check(broken)


if __name__=='__main__':
    unittest.main()
