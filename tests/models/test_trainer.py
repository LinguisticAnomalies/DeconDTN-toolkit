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
        train_df, val_df, test_df = dataset.alpha_split(
            train_size=7000,
            test_size=2000,
            random_state=seed,
            validation_size=1000,
            verbose=True)

        config = TrainConfig()
        config.update({'text_col': dataset.text_col,
                       'label_col': dataset.label_col,
                       'domain_col': dataset.attribute_col,
                       'steps': 501,
                       'output_dir': output_dir,
                       'seed': seed
                       })

        config['hparams']["model_id"] = utils.DEBUG_MODEL
        model = Trainer(config=config)
        model.train_and_debias(train_df, val_df, test_df)

        with open(os.path.join(output_dir, 'results.jsonl')) as f:
            lines = [l[:-1] for l in f]
            last_epoch = json.loads(lines[-1])
            self.assertEqual(last_epoch['step'], 500)\
            # Conservative values; anything lower and something's likely wrong.
            self.assertGreater(last_epoch['env_0_in_acc'], 0.90)
            self.assertGreater(last_epoch['env_1_in_acc'], 0.90)

        with open(os.path.join(output_dir, 'out.txt')) as f:
            text = f.read()
            self.assertTrue('500' in text)
