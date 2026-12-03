import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase4 as fl
from phase4 import np, torch


class FederationTests(unittest.TestCase):
    def test_toy_round_matches_hand_average(self):
        updates = [([np.array([2.,4.], dtype="float32")],1),
                   ([np.array([8.,10.], dtype="float32")],3)]
        np.testing.assert_array_equal(fl.average(updates,"equal")[0], [5.,7.])
        np.testing.assert_array_equal(fl.average(updates,"sample")[0], [6.5,8.5])

    def test_partition_isolation_and_restart(self):
        torch.set_num_threads(1)
        source = fl.base.source_table("smoke",42,-0.8)
        original = {(r["bond_id"], r["split"]) for r in fl.read_rows(source)}
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            parts = root/"portfolios"
            fl.prepare(source, parts, "skewed", 42)
            owned, pairs = {}, []
            for path in parts.glob("*/*.csv"):
                for r in fl.read_rows(path):
                    bank = path.parent.name
                    self.assertEqual(owned.setdefault(r["project_id"],bank),bank)
                    self.assertEqual(r["bank_id"],bank)
                    self.assertEqual(path.stem,r["split"])
                    pairs.append((r["bond_id"],r["split"]))
            self.assertEqual(original,set(pairs))
            self.assertEqual(len(pairs),len(original))
            clients = {b:fl.Bank(parts/b,42).to_client() for b in fl.BANKS}
            folder = root/"resumed"
            a, _ = fl.train(clients,folder,42,"sample",1,"test")
            path = folder/"round-0001.npz"
            snapshot = path.read_bytes()
            class NoFit:
                def fit(self, ins):
                    raise AssertionError("Already-committed round trained twice")
            restored, _ = fl.train({"dummy":NoFit()},folder,42,"sample",1,"test")
            self.assertEqual(fl.model_hash(a),fl.model_hash(restored))
            resumed, log = fl.train(clients,folder,42,"sample",3,"test")
            direct, baseline = fl.train(clients,root/"direct",42,"sample",3,"test")
            self.assertEqual(path.read_bytes(),snapshot)
            self.assertEqual(log,baseline)
            self.assertEqual(fl.model_hash(resumed),fl.model_hash(direct))
            self.assertEqual([m["sample_count"] for m in log], [70]*3)
            self.assertTrue(all(len(m["clients"])==8 for m in log))
            with self.assertRaisesRegex(ValueError,"chain"):
                fl.train(clients,folder,42,"sample",3,"different-configuration")

    def test_corrupt_checkpoint_fails_digest_check(self):
        with tempfile.TemporaryDirectory() as t:
            path = Path(t)/"bad.npz"
            fl.checkpoint(path,[np.array([1.],dtype="float32")],{"model_hash":"wrong"})
            with self.assertRaisesRegex(ValueError,"digest"):
                fl.restore(path)


if __name__ == "__main__":
    unittest.main()
