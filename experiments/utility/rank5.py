"""Paired CLI benchmarks with matched Q16 inputs and fresh proof outputs."""
import csv
from pathlib import Path
import sys
from joint_proof import bench,command


def measure(data,output,tools):
    if not (data/'matched').is_file():
        raise ValueError('replay first')
    output.mkdir(mode=0o700)
    with (output/'rank5.csv').open('x',newline='') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow('sample input_rank output_rank circuit_rank repeat prove_cli_ms verify_cli_ms proof_bytes vk_sha256 constraints'.split())
        for i,seed in enumerate((32801,32802,32803)):
            for j,layer in enumerate(('out','v')):
                case = sorted(data.glob(f'aware-{seed}-*-{layer}_proj-5-5.json'))[0]
                for rank in ((5,8) if (i+j)%2==0 else (8,5)):
                    tool,keys = tools[rank]
                    work = output/f'{seed}-{layer}-{rank}'
                    work.mkdir(mode=0o700)
                    _,log = command(tool,'profile-aggregation-constraints','low-rank',4)
                    if f'rank={rank} clients=4' not in log:
                        raise ValueError(log)
                    count = int(log.strip().split('count=')[-1])
                    # Exhaust the generator so the modified candidate is checked.
                    row, = bench(data,work,5,5,tool,keys,1,sample=case,capacity=rank)
                    w.writerow([*row,count])
                    f.flush()
                    print(*row[:-1],count,flush=True)


if __name__=='__main__':
    data,output,t5,k5,t8,k8 = map(Path,sys.argv[1:])
    measure(data,output,{5:(t5,k5),8:(t8,k8)})
