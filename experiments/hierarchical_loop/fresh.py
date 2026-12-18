"""Replace the original windows with disjoint stories, retaining the slot schedule."""
import csv
import random
import shutil
import sys
from pathlib import Path
from transformers import AutoTokenizer
from zkfedlora.tinystories_alignment_long_horizon import digest_window
from zkfedlora.tinystories_projection_bench import POSITIONS

HERE=Path(__file__).resolve().parent


def prepare(root,target):
    source=HERE.parent/'results/tinystories_alignment_long_horizon'
    target.mkdir()
    shutil.copyfile(source/'environment.json',target/'environment.json')
    with (source/'data_windows.csv').open() as f:
        rows=list(csv.DictReader(f))
    used={r['window_sha256'] for r in rows}
    folder=root/'tiny-stories-1m'
    stories=(folder/'TinyStoriesV2-GPT4-valid.txt').read_text().split('<|endoftext|>')
    tokenizer=AutoTokenizer.from_pretrained(folder,local_files_only=True)
    candidates=list(range(4000,len(stories)))
    random.Random(276).shuffle(candidates)
    for row in rows:
        while candidates:
            idx=candidates.pop()
            ids=tuple(tokenizer.encode(stories[idx].strip(),add_special_tokens=False)[:POSITIONS+1])
            h=digest_window(ids)
            if len(ids)==POSITIONS+1 and h not in used:
                used.add(h)
                row.update(dataset_row=idx,window_sha256=h)
                break
        else:
            raise ValueError('out of distinct windows')
    with (target/'data_windows.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


if __name__=='__main__':
    prepare(*map(Path,sys.argv[1:]))
