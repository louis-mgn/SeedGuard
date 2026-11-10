import unittest
from src.spec.schema import Spec
from src.adapters.dummy.executor import DummyAdapter


class DummyAdapterTests(unittest.TestCase):
    def test_dummy_adapter_determinism(self):
        def make_spec(**hp):
            return Spec.model_validate(
                {
                    "adapter": "dummy",
                    "backbone": "linear",
                    "dataset": "synthetic",
                    "hyperparameters": {"learning_rate": 0.05, "epochs": 20, **hp},
                    "seeds": {"train": [1], "infer": [1]},
                    "metrics": ["mse", "r2"],
                }
            )

        a, M, spec = DummyAdapter(), ["mse", "r2"], make_spec()

        r1, r2 = a.train(spec, 1, 0), a.train(spec, 1, 0)
        r3, r4 = a.train(spec, 2, 0), a.train(spec, 1, 7)
        print(
            "same seeds       ->",
            r1.checkpoint_hash,
            r2.checkpoint_hash,
            "(must match)",
        )
        print(
            "other train_seed ->",
            r3.checkpoint_hash,
            "| split hash same:",
            r3.split_hash == r1.split_hash,
        )
        print(
            "other split_seed ->",
            r4.checkpoint_hash,
            "| split hash differs:",
            r4.split_hash != r1.split_hash,
        )
        print("\ninfer axis check :", a.check_infer_axis(r1, M))
        print("determinism check:", a.check_determinism(r1, 0, M))
        r0 = a.train(make_spec(infer_noise=0), 1, 0)
        print("noise OFF, infer axis:", a.check_infer_axis(r0, M))
        early = a.train(spec, 1, 0, on_epoch=lambda e, row: row["val_mse"] < 0.5)
        print(
            "early stop after",
            len(early.learning_curve),
            "epochs:",
            early.stopped_early,
        )

    # TODO fix this @Louis
