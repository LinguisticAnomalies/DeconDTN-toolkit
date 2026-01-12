# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved

# import argparse
# import itertools
import json
import os
from parameterized import parameterized
import tests.utils as utils
import unittest
import uuid
from DeconT.models.trainer import TrainConfig, Trainer
from DeconT.data import datasets
import random


class TestTrain(unittest.TestCase):
    @parameterized.expand(utils.DEBUG_DATASETS)
    def test_end_to_end(self, dataset_name):
        """Test that trainer successfully completes one step"""
        output_dir = os.path.join('/tmp', str(uuid.uuid4()))
        os.makedirs(output_dir, exist_ok=True)

        seed = random.randint(0, 1000)

        dataset = vars(datasets)[dataset_name]()

        config = TrainConfig()
        config.update({'train_size': 7000,
                       'test_size': 2000,
                       'validation_size': 1000,
                       'steps': 501,
                       'output_dir': output_dir,
                       'seed': seed,
                       "model_id": utils.DEBUG_MODEL
                       })
        model = Trainer(config=config)
        model.train_and_debias(dataset)

        with open(os.path.join(output_dir, 'results.jsonl')) as f:
            lines = [l[:-1] for l in f]
            last_epoch = json.loads(lines[-1])
            self.assertEqual(last_epoch['step'], 500)\
            # Conservative values; anything lower and something's likely wrong.
            self.assertGreater(last_epoch['train_0_acc'], 0.85)
            self.assertGreater(last_epoch['train_1_acc'], 0.70)

        with open(os.path.join(output_dir, 'out.txt')) as f:
            text = f.read()
            self.assertTrue('500' in text)
