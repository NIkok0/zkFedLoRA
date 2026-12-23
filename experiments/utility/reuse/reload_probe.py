"""Measure missing reload times separately, using a fresh private cache."""
from pathlib import Path
from time import perf_counter
from pool import Pool
from paired import commit_file
import sys


def main(binary,out):
    pool=Pool(binary)
    try:
        shape=(11,9,10)
        info,_,proc=pool.get(*shape)
        assert (info['constraints'],info['domain'])==(962918,1048576)
        samples=[]
        for i in range(3):
            proc.stdin.close()
            if proc.wait()!=0:
                raise RuntimeError('probe worker failure')
            del pool.workers[shape]
            start=perf_counter()
            new,_,proc=pool.get(*shape)
            samples.append(perf_counter()-start)
            assert info['vk']==new['vk']
            commit_file(out,dict(shape=shape,info=info,samples=samples))
    finally:
        pool.close()


if __name__=='__main__':
    main(sys.argv[1],Path(sys.argv[2]))
