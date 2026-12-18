"""Ordered public cases and circuit switches for the recursive experiments."""
from dataclasses import dataclass
import sys

HETERO = ('4444', '8888', '4455', '4488', '2458')
BUDGET = ('2458', '4582', '8245', '4555', '5554')
DYNAMIC = ('245824582458', '245845828245', '245845822458', '245845555554', '245824584555')
ADAPTIVE = ('fixed', 'balanced', 'random', 'gradient', 'spectral')
ABLATION = ('spectral', 'shuffle', 'reverse', 'balanced_random', 'fixed')
BUCKET = ('2222', '2444', '4444', '2458', '4488', '8888', '222224588888')
OPEN = ('2222', '2224', '5222', '222224222252')
RANGE = ('2222', '2444', '4444', '222224444444')
SEEDS = range(27602, 27607)
GENERALIZE = tuple(f'{RANGE[-1]}_{seed}' for seed in SEEDS)


@dataclass(frozen=True)
class Profile:
    cases: tuple[str, ...]
    flags: tuple[str, ...] = ()
    group: str = 'history'
    verify_flags: tuple[str, ...] | None = None


dynamic = ('BUDGET2107', 'DYNAMIC2108')
adaptive = dynamic + ('ADAPTIVE2109',)
paired = ('RANGE21013', 'OPEN21012')
# Insertion order also preserves the original P2.10.5–19 list.
PROFILES = {
    'hetero': Profile(HETERO),
    'native': Profile(HETERO),
    'budget': Profile(BUDGET, ('BUDGET2107',)),
    'dynamic': Profile(DYNAMIC, dynamic),
    'adaptive': Profile(ADAPTIVE, adaptive),
    'ablation': Profile(ABLATION, adaptive + ('ABLATION21010',)),
    'bucket': Profile(BUCKET, ('VARIABLE21011',)),
    'open': Profile(OPEN, ('OPEN21012',)),
    'range': Profile(RANGE, paired, 'core'),
    'hybrid': Profile(RANGE, paired, 'core'),
    'interleave': Profile(RANGE, paired, 'core'),
    'recursion': Profile(RANGE, paired, 'diagnostic', ()),
    'msm': Profile(RANGE, paired, 'core'),
    'route': Profile(RANGE, paired, 'core'),
    'generalize': Profile(GENERALIZE, paired, 'core', ('SEEDS21019',)),
}


def configure(action, name):
    p = PROFILES[name]
    flags = p.flags
    if action == 'verify' and p.verify_flags is not None:
        if not p.verify_flags:
            raise SystemExit(2)
        flags = p.verify_flags
    print(*p.cases)
    print(*flags)


if __name__ == '__main__':
    action, *args = sys.argv[1:]
    if action == 'list':
        if len(args) > 1 or args and args[0] not in {p.group for p in PROFILES.values()}:
            raise SystemExit(2)
        for name, p in PROFILES.items():
            if not args or p.group == args[0]:
                print(name)
    elif len(args) == 1 and args[0] in PROFILES:
        configure(action, args[0])
    else:
        raise SystemExit(2)
