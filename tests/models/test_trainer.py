import json
import os
import random
import unittest
import uuid

from parameterized import parameterized

import tests.utils as utils
from decon_dtn_toolkit import datasets
from decon_dtn_toolkit.trainer import TrainConfig, Trainer


class TestTrain(unittest.TestCase):
    @parameterized.expand(utils.DEBUG_DATASETS)
    @unittest.skipIf(not os.environ.get("SKIP_TRAIN", False), "Skipping Trainer Test")
    def test_end_to_end(self, dataset_name):
        """Test that trainer successfully completes"""
        output_dir = os.path.join("/tmp", str(uuid.uuid4()))
        os.makedirs(output_dir, exist_ok=True)

        seed = random.randint(0, 1000)

        dataset = vars(datasets)[dataset_name]()

        config = TrainConfig(
            train_size=7000,
            test_size=2000,
            validation_size=1000,
            steps=501,
            output_dir=output_dir,
            seed=seed,
            model_id=utils.DEBUG_MODEL,
            es_patience=10,
        )
        model = Trainer(dataset=dataset, config=config)
        model.train()

        with open(os.path.join(output_dir, "results.jsonl")) as f:
            lines = [line[:-1] for line in f]
            last_epoch = json.loads(lines[-1])
            self.assertEqual(last_epoch["step"], 500)
            # Conservative values; anything lower and something's likely wrong.
            self.assertGreater(last_epoch["train_0_acc"], 0.85)
            self.assertGreater(last_epoch["train_1_acc"], 0.70)

        with open(os.path.join(output_dir, "out.txt")) as f:
            text = f.read()
            self.assertTrue("500" in text)
