"""Freeze disjoint document and token-window samples before examining outcomes."""
import csv
import hashlib
import json
import re
from pathlib import Path
import numpy as np


def extra(s, path):
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer
    stories = (path/"TinyStoriesV2-GPT4-valid.txt").read_text().split("<|endoftext|>")
    wiki = path.parent/"wiki.parquet"
    assert hashlib.sha256(wiki.read_bytes()).hexdigest() == "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91"
    articles = []
    for line in pq.read_table(wiki, columns=["text"])["text"].to_pylist():
        if re.match(r"^= [^=].*[^=] =$", line.strip()):
            articles.append("")
        elif articles and not line.strip().startswith("="):
            articles[-1] += line
    assert len(articles) == 62
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    used, seen, docs = set(), set(), set()
    for f in [s.SOURCE/"data_windows.csv",s.OUT/"windows.csv"] + [
            s.U/(name+"_windows.csv") for name in "fresh loop horizon joint frontier live cross".split()]:
        with f.open() as handle:
            for row in csv.DictReader(handle):
                used.add(int(row["dataset_row"]))
                seen.add(row["window_sha256"])
    docs.update(stories[i].strip() for i in used)
    # Exclude P3.3.4 documents too.
    import random
    other = list(dict.fromkeys(t.strip() for t in stories if len(t.strip())>=160))
    random.Random(33400).shuffle(other)
    docs.update(other[:2304])
    rng = np.random.default_rng(33500)
    picks = []
    def pool(texts, label):
        for i in rng.permutation(len(texts)).tolist():
            text = texts[i].strip()
            if not text or text in docs:
                continue
            ids = tokenizer.encode(text, add_special_tokens=False, truncation=True, max_length=41)[32:41]
            key = s.digest_window(ids)
            if len(ids)!=9 or key in seen:
                continue
            docs.add(text)
            seen.add(key)
            picks.append([label,i,key])
            yield ids
    same, shift = pool(stories,"stories"), pool(articles,"wiki")
    domains = dict(new=s.torch.tensor([next(same) for _ in range(62)]),
                   wiki=s.torch.tensor([next(shift) for _ in range(62)]))
    calibration = s.torch.tensor([next(same) for _ in range(64)])
    fresh = {seed:{client:[next(same) for _ in range(16)] for client in s.IDS}
             for seed in range(33501,33513)}
    assert len(picks)==62*2+64+12*11*16
    return domains, calibration, fresh, picks
