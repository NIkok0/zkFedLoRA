"""Fit only P2.7.3 data. A positive predicted log time ratio favors Gram."""
import csv
import math
import sys
from pathlib import Path
from statistics import median

import numpy as np

HISTORY = Path(__file__).resolve().parents[1]/'backend_selector'
sys.path.insert(0,str(HISTORY))
from analyze import FIELDS, VERSION, parse, require, validate
from policy import CALIBRATION, HOLDOUT, MODES, RIDGE, MARGIN, difference, shapes

STRESS = {(16,2):(20,), (16,4):(10,11), (16,8):(5,)}
TEST = {(16,8):(2,3,4,6), (16,4):(4,6,9,12), (32,4):(5,8,10,11),
        (32,2):(8,11,12,16), (64,2):(2,3,4,5)}
FEATURES = ('constraints','fft_work','g1_abk','g2_b','offset')


def history():
    data = {}
    for name,grid in [('trials', {**CALIBRATION,**HOLDOUT}), ('stress_trials',STRESS)]:
        with (HISTORY/(name+'.csv')).open() as f:
            batch=validate(csv.DictReader(f),grid)
        require(not set(batch).intersection(data),'duplicate calibration shape')
        data.update(batch)
    require(len(data)==26 and not set(data).intersection(shapes(TEST)), 'train/test overlap')
    return data


def fit(data, fft=True):
    x,y=[],[]
    for pairs in data.values():
        x.append(difference(*pairs[0]))
        y.append(median(math.log(d['prove_us']/g['prove_us']) for d,g in pairs))
    x=np.array(x)
    if not fft:
        x[:,1]=0
    return np.linalg.solve(x.T@x+RIDGE*np.eye(len(FEATURES)),x.T@y).tolist()


def monotone(n, alpha=1, beta=1, gamma=0):
    require(n>0 and alpha>0 and beta>=0, 'monotone cost')
    k=(n-1).bit_length()
    return alpha*n+beta*(1<<k)*k+gamma


def decide(d,g,weights):
    """The only inference inputs are public circuit/PK features."""
    small=int(g['constraints']<d['constraints'])
    step=int(monotone(g['constraints'])<monotone(d['constraints']))
    require(small==step,'monotone ranking')
    x=difference(d,g)
    choices={'always_dense':0,'always_gram':1,'min_constraints':small,'monotone_fft':step}
    ratios={}
    for label,coef in weights.items():
        ratio=math.exp(sum(a*b for a,b in zip(x,coef,strict=True)))
        choices[label]=small if 1/MARGIN<=ratio<=MARGIN else int(ratio>1)
        ratios[label]=ratio
    return choices,ratios
