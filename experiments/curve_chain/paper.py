"""Rebuild the recursive experiment tables from pinned evidence or fresh runs."""
import argparse
import csv
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from profiles import PROFILES
from report import arms, metrics, read
from tree import require

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
RESULTS = HERE.parent / 'results'
EVIDENCE = RESULTS / 'recursive'
PANELS = ('range', 'hybrid', 'interleave', 'recursion', 'msm', 'route', 'generalize')


def digest(path):
    h = sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def check_model(root):
    ref = json.loads((RESULTS / 'tinystories_alignment_long_horizon/environment.json').read_text())
    folder = root / 'tiny-stories-1m'
    files = {'checkpoint': 'pytorch_model.bin', 'dataset': 'TinyStoriesV2-GPT4-valid.txt',
             'tokenizer': 'tokenizer.json'}
    for key, name in files.items():
        require(digest(folder / name) == ref[key + '_sha256'], f'input mismatch: {name}')
    json.loads((folder / 'config.json').read_text())
    return {k: ref[k + '_sha256'] for k in files}


def restore(path, expected, folder):
    require(digest(path) == expected, f'archive digest mismatch: {path.name}')
    with ZipFile(path) as archive:
        archive.extractall(folder)


def verify(binary, profile, root, data):
    if profile == 'recursion':
        return 0
    config = PROFILES[profile]
    flags = config.verify_flags or config.flags
    env = {**os.environ, **dict.fromkeys(flags, '1'), 'VERIFY2105': '1'}
    count = 0
    for arm, _ in arms(profile, data):
        public = (root / 'seeds' if profile == 'generalize' else root) / arm / 'public'
        log = subprocess.check_output([binary, '-test.run', '^TestHeteroVerify2105$', '-test.v'],
                                      env=env, cwd=public, text=True)
        require('--- PASS: TestHeteroVerify2105 ' in log, 'verifier did not run')
        cases = [line.split()[1] for line in log.splitlines() if line.startswith('verify ')]
        require(sorted(cases) == sorted(config.cases * 30), 'verification coverage')
        count += 3 * len(config.cases)
    return count


def write_tables(output, reports):
    with (output / 'main.csv').open('w', newline='') as stream:
        metrics([(name, data) for name, data in reports.items() if name != 'recursion'], stream)
    msm = reports['msm']
    with (output / 'ablation.csv').open('w', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['slots', 'mode', 'constraints', 'fft'])
        for mode, shape in msm['five_slot_ablation'].items():
            writer.writerow([5, mode, *shape])
    scale = reports['generalize']
    with (output / 'scaling.csv').open('w', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(scale['core_columns'])
        writer.writerows(scale['core'])
    with (output / 'windows.csv').open('w', newline='') as stream:
        fields = list(scale['windows'][0])
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(scale['windows'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--model-root', type=Path, help='parent of tiny-stories-1m')
    parser.add_argument('--fresh', action='store_true', help='regenerate all seven private runs')
    args = parser.parse_args()
    output = args.output.resolve()
    if args.fresh and not args.model_root:
        parser.error('--fresh requires --model-root')
    if output.exists() or output.is_relative_to(REPO):
        parser.error('choose a new output directory outside the repository')
    if sys.version_info < (3, 10):
        parser.error('Python 3.10+ required')
    os.umask(0o077)
    for name in list(os.environ):
        if re.fullmatch(r'[A-Z_]+210[0-9]+', name):
            del os.environ[name]
    info = dict(python=sys.version.split()[0], mode='fresh' if args.fresh else 'archive')
    info['go'] = subprocess.check_output(['go', 'version'], cwd=REPO/'proof', text=True).strip()
    if args.model_root:
        model = args.model_root.resolve()
        info['inputs'] = check_model(model)
        info['packages'] = {k: version(k) for k in ('torch', 'transformers', 'numpy')}
    output.mkdir()
    reports = {}
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        if not args.fresh:
            pins = {n: h for h, n in (line.split() for line in (EVIDENCE/'SHA256SUMS').read_text().splitlines())}
            info['archives'] = pins
            subprocess.run(['bash', HERE/'hetero_build.sh', work/'verify'], check=True)
        proofs = 0
        for index, name in enumerate(PANELS, 13):
            print('Auditing', name, flush=True)
            if args.fresh:
                folder = output / name
                subprocess.run(['bash', HERE.parent/'run.sh', 'run', name, model, folder], check=True)
            else:
                folder = work / name
                archive = EVIDENCE / f'P210{index}-results.zip'
                restore(archive, pins[archive.name], folder)
            data = reports[name] = read(name, folder)
            require(json.loads(json.dumps(data, allow_nan=False)) ==
                    json.loads((folder/'summary.json').read_text()), f'{name} summary drift')
            if not args.fresh:
                proofs += verify(work/'verify', name, folder, data)
            if index == 13:
                reference = (folder/'replay.log').read_bytes()
            require((folder/'replay.log').read_bytes() == reference, f'{name} replay drift')
        if not args.fresh:
            require(proofs == 210, 'incomplete proof set')
            info['verified_outer_proofs'] = proofs
            if args.model_root:
                trial = work/'training'
                trial.mkdir()
                with (trial/'replay.log').open('w') as stream:
                    subprocess.run([sys.executable, HERE/'hetero_replay.py', 'range', model, trial],
                                   stdout=stream, check=True)
                require((trial/'replay.log').read_bytes() == reference, 'TinyStories replay drift')
                info['training_log_matched'] = True
        info['replay_sha256'] = sha256(reference).hexdigest()
        write_tables(output, reports)
        (output/'audit.json').write_text(json.dumps(info, indent=2) + '\n')
    print('Completed', output)


if __name__ == '__main__':
    main()
