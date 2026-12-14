"""Materialize the private equal-size 8 by 8 proof fixtures locally."""
import json
import math
import sys
from pathlib import Path

from numeric import compress, product, squared, require, LAYERS


def make(path):
    tau=(64*65536**2)**2//500**2
    unit=math.isqrt(tau)//64
    for layer in LAYERS:
        xs = json.loads((path/'27500.json').read_bytes())[layer]
        require(len(xs)==64,'client count')
        parts = [sum(map(product,xs[i:i+8])) for i in range(0,64,8)]
        middle = [compress(x,8,4) for x in parts]
        total = sum(map(product,middle))*8
        final = compress(total,64,5 if layer=='v_proj' else 4)
        errors = [squared(x-8*product(y)) for x,y in zip(parts,middle)]
        errors.append(squared(total-64*product(final)))
        radii = [60000000]*9 if layer=='out_proj' else [
            (math.isqrt(e-1)//unit+1)*unit if e else 0 for e in errors]
        require(sum(radii)**2<=tau and all(e<=r*r for e,r in zip(errors,radii)),'budget')
        data=dict(clients=xs,middle=middle,final=final,radii=radii)
        (path/f'{layer}.json').write_text(json.dumps(data))


if __name__=='__main__':
    make(Path(sys.argv[1]))
