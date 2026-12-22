from copy import deepcopy
import unittest
from unittest.mock import Mock

from cost import BASE,records,structure
from live import Gate,LAYERS,SHAPES,select
from live_stats import audit,load,matched
from relative import predict,training


class Live(unittest.TestCase):
    def test_selection_before_timings(self):
        table,labels = training()
        table.update(structure(records(BASE/'live_features.csv'),SHAPES))
        for s,r in zip(SHAPES,records(BASE/'live_plan.csv'),strict=True):
            for a,b in zip(predict(table,labels,s),r.values(),strict=True):
                if isinstance(a,float):
                    self.assertAlmostEqual(a,float(b),places=8)
                else:
                    self.assertEqual(str(a),b)
        with self.assertRaises(ValueError):
            select({},'unregistered',4)

    def test_chain(self):
        data = load(BASE)
        for row,expected in zip(audit(*data),records(BASE/'live_summary.csv'),strict=True):
            for a,b in zip(row,expected.values(),strict=True):
                if isinstance(a,float):
                    self.assertAlmostEqual(a,float(b),places=8)
                else:
                    self.assertEqual(str(a),b)
        for row,old in zip(matched(data[1]),records(BASE/'live_matched.csv'),strict=True):
            self.assertEqual(list(map(str,row)),list(old.values()))
        for group,field in [(0,'inputs'),(0,'end'),(0,'nll'),(1,'proof'),(1,'commit'),
                            (1,'state'),(1,'vk'),(1,'mode'),(2,'head')]:
            edited = deepcopy(data)
            edited[group][0][field] = 'ff'*32
            with self.subTest(field=field),self.assertRaises(ValueError):
                audit(*edited)
        with self.assertRaises(ValueError):
            audit(data[0],data[1][:-1],data[2])

    def test_no_partial_release(self):
        w,log = Mock(),Mock()
        w.info = {'dense':dict(vk='key',domain=1,constraints=1)}
        def reply(mode,**args):
            if mode=='register':
                return dict(commit='commit')
            return dict(ok=w.request.call_count==2,proof='01'*32,state=args['state'],vk='key',
                        size=196,public_bytes=76,gen=2,verify=1)
        w.request.side_effect = reply
        gate = Gate('dense',{4:w},{(1,k):'salt' for k in LAYERS},{},log)
        cases = {k:dict(x=[],tail=0,witness={}) for k in LAYERS}
        with self.assertRaisesRegex(ValueError,'verification gate'):
            gate(1,4,'start','end','binding',cases)
        self.assertEqual(w.request.call_count,4)
        self.assertEqual((gate.done,gate.last,gate.head),(0,None,'genesis'))
        log.writerows.assert_not_called()
