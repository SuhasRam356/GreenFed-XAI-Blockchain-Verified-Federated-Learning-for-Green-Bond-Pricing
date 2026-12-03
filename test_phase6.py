import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import phase6 as p


class ScreeningTests(unittest.TestCase):
    def setUp(self):
        self.source=[p.np.array([1.],dtype="float32")]
        self.update=[p.np.array([1.06],dtype="float32")]
        self.key=p.ECC.generate(curve="P-256")
        self.binding=dict(run="run-A",round=2,source=p.fl.model_hash(self.source),bank="Bank1",count=1)
        self.statement=dict(self.binding,digest=p.fl.model_hash(self.update))
        self.signature=p.DSS.new(self.key,"deterministic-rfc6979").sign(p.SHA256.new(p.canonical(self.statement))).hex()

    def verdict(self,**overrides):
        args=dict(source=self.source,arrays=self.update,statement=self.statement,public_key=self.key.public_key(),
                  signature=self.signature,expected=self.binding,threshold=2.5,seen=set(),arrival_ms=1000)
        args.update(overrides)
        return p.inspect_update(**args)

    def test_bound_and_measured(self):
        reason,n=self.verdict()
        self.assertEqual(reason,"accepted")
        self.assertAlmostEqual(n,1.,places=4)
        self.assertEqual(self.verdict(threshold=.5)[0],"norm")
        self.assertEqual(self.verdict(arrays=[self.update[0]+1])[0],"digest")

    def test_stale_duplicate_signature_cutoff(self):
        for key,value in (("source","older"),("round",1),("bank","Bank2"),("run","other"),("count",3)):
            self.assertEqual(self.verdict(expected=dict(self.binding,**{key:value}))[0],"stale_or_unbound")
        self.assertEqual(self.verdict(seen={"Bank1"})[0],"duplicate")
        self.assertEqual(self.verdict(signature="00"*64)[0],"signature")
        self.assertEqual(self.verdict(arrival_ms=60001)[0],"late")
        self.assertEqual(self.verdict(arrival_ms=60000)[0],"accepted")

    def test_schema_and_quorum(self):
        for bad in ([p.np.array([float("nan")],dtype="float32")],[],[p.np.ones(2,dtype="float32")]):
            with self.assertRaises(ValueError):
                p.norm(self.source,bad)
        self.assertFalse(p.quorum(4,4))
        self.assertFalse(p.quorum(8,4))
        self.assertTrue(p.quorum(5,5))

if __name__=="__main__":
    unittest.main()
