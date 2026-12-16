"""Capture each group's actual starting factors before calling local training."""
import json
import sys
from pathlib import Path

import train
from chain import digest, require, write
from prepare import prepare


def replay(root, work, last=3, seed=27601):
    starts = {i: [] for i in range(2, last+1)}
    original = train.joint_terminals

    def capture(model, proj, bases, state, draw, number):
        if number in starts:
            starts[number].append({k: train.encoded(v) for k, v in state.items()})
        return original(model, proj, bases, state, draw, number)

    modes = train.MODES
    train.joint_terminals = capture
    train.MODES = ('mid5',)
    try:
        train.train(root, work/'raw', seed-27601)
    finally:
        train.joint_terminals = original
        train.MODES = modes
    prepare(work, last, seed)
    for number, groups in starts.items():
        before, current = [json.loads((work/f'raw/{seed}-mid5-{i}.json').read_text())
                           for i in (number-1, number)]
        require(len(groups)==4, 'group count')
        for i, state in enumerate(groups):
            require(state==before['final'] and digest(state)==current['before']==before['after'],
                    'training input differs from preceding output')
            write(work/f'start-{number}-{i}.private',state['v_proj'])
        write(work/f'start-{number}-4.private',before['final']['v_proj'])
        print('checked start',number,len(groups),'groups')


if __name__=='__main__':
    replay(Path(sys.argv[1]), Path(sys.argv[2]), 8 if sys.argv[3:] == ["--scale"] else 3)
