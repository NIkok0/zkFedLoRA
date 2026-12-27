import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import report
import run
import server


class BoundaryChecks(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.shape = (128, 8, 8)

    def stage(self, mode):
        source = run.load(self.shape, mode, 'prove')
        for trial in source['trials']:
            trial['verified'] = True
        target = run.path(self.shape, mode, 'prove', self.folder)
        target.write_text(json.dumps(source))
        return target

    def test_partial_arm_and_invalid_verification(self):
        from collections import defaultdict
        data = defaultdict(dict)
        self.stage('dense')
        report.separate(data, self.folder, 'repeat', self.shape)
        self.assertFalse(data)
        file = self.stage('shared')
        record = json.loads(file.read_text())
        record['trials'][2]['verified'] = False
        file.write_text(json.dumps(record))
        with self.assertRaises(ValueError):
            report.separate(data, self.folder, 'repeat', self.shape)

    def test_bad_csv_never_skipped(self):
        original = run.R / 'paired-64-8-10.csv'
        file = self.folder / original.name
        file.write_text('\n'.join(original.read_text().splitlines()[:-1]))
        with self.assertRaises(ValueError):
            run.validate_paired(file)

    def test_no_cross_environment_winner(self):
        rows = report.evidence()
        row = next(x for x in rows if (x['width'], x['rank'], x['clients'], x['source'])
                   == (128, 8, 16, 'separate'))
        self.assertEqual(row['band'], 'cross_host')
        self.assertEqual(row['winner'], '')
        self.assertEqual(row['ratio'], '')

    def test_host_binding_and_lock(self):
        server.bind(self.folder, {'host': 'A'})
        server.bind(self.folder, {'host': 'A'})
        with self.assertRaises(ValueError):
            server.bind(self.folder, {'host': 'B'})
        with patch.object(run, 'R', self.folder), run.exclusive():
            with self.assertRaises(SystemExit), run.exclusive():
                self.fail('A second job acquired the lock')

    def test_respect_server_settings(self):
        with patch.dict(os.environ, {'GOMEMLIMIT': '24GiB', 'GOMAXPROCS': '2'}, clear=True):
            run.configure()
            self.assertEqual(os.environ['GOMEMLIMIT'], '24GiB')
            self.assertEqual(os.environ['GOMAXPROCS'], '2')

    def test_reject_infinite_and_extra_trial(self):
        with self.assertRaises(ValueError):
            run.validate_trial(dict(prove_ms='inf', verify_ms=2, proof_bytes=196))
        file = self.stage('shared')
        record = json.loads(file.read_text())
        record['trials'].append(record['trials'][0])
        file.write_text(json.dumps(record))
        with self.assertRaises(ValueError):
            run.load(self.shape, 'shared', 'prove', self.folder)
