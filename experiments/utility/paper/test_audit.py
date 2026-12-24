import csv,json,tempfile,shutil,unittest
from pathlib import Path
from unittest.mock import patch
import audit

class ReplayChecks(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.u=Path(self.tmp.name)
        for f in ('cross_summary.csv','cross_proofs.csv','cross_rounds.csv','cross_metrics.csv','hybrid/deployments.csv'):
            (self.u/f).parent.mkdir(exist_ok=True)
            shutil.copyfile(audit.U/f,self.u/f)
        for sub in ('hybrid','reuse'):
            (self.u/sub).mkdir(exist_ok=True)
            for f in (audit.U/sub).glob('341*-*.json'):
                shutil.copyfile(f,self.u/sub/f.name)
        cm=patch.multiple(audit,U=self.u,OUT=self.u)
        cm.start()
        self.addCleanup(cm.stop)
    def test_valid(self):
        audit.capacity(audit.crossover())
    def test_mismatched_utility(self):
        rows=audit.read('cross_rounds.csv')
        rows[0]['nll']='0'
        audit.write('cross_rounds.csv',rows)
        with self.assertRaises(AssertionError):audit.crossover()
    def test_corrupt_record(self):
        f=self.u/'reuse/34102-dual-1.json'
        d=json.loads(f.read_text())
        d['data'][0]['gen']=1
        f.write_text(json.dumps(d))
        with self.assertRaises(AssertionError):audit.capacity(audit.crossover())
    def test_duplicate(self):
        rows=audit.read('cross_proofs.csv')
        rows[0]['proof']=rows[1]['proof']
        audit.write('cross_proofs.csv',rows)
        with self.assertRaises(AssertionError):audit.crossover()
if __name__=='__main__':unittest.main()
