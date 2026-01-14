from decon_dtn_toolkit.data import datasets
import unittest
from parameterized import parameterized
import tests.utils as utils
import random


class TestDataset(unittest.TestCase):
    @parameterized.expand(utils.DEBUG_DATASETS)
    def test_split_wo_sampling(self, dataset_name):
        seed = random.randint(0, 1000)

        # Test split size
        dataset = vars(datasets)[dataset_name]()
        train_df, val_df, test_df = dataset.alpha_split(
            train_size=500,
            test_size=300,
            random_state=seed,
            validation_size=120,
            verbose=True)
        self.assertEqual(len(train_df), 500)
        self.assertEqual(len(test_df), 300)
        self.assertEqual(len(val_df), 120)

        # Test random-deterministic
        dataset_identical = vars(datasets)[dataset_name]()
        train_df_identical, val_df_identical, test_df_identical = dataset_identical.alpha_split(
            train_size=500,
            test_size=300,
            random_state=seed,
            validation_size=120,
            verbose=True)
        
        self.assertTrue(train_df_identical.equals(train_df))
        self.assertTrue(val_df_identical.equals(val_df))
        self.assertTrue(test_df_identical.equals(test_df))

        # Test distinct
        dataset_distinct = vars(datasets)[dataset_name]()
        train_df_distinct, val_df_distinct, test_df_distinct = dataset_distinct.alpha_split(
            train_size=500,
            test_size=300,
            random_state=seed+1,
            validation_size=120,
            verbose=True)
        self.assertFalse(train_df_distinct.equals(train_df))
        self.assertFalse(val_df_distinct.equals(val_df))
        self.assertFalse(test_df_distinct.equals(test_df))

        # Try ratio split
        dataset = vars(datasets)[dataset_name]()
        train_df, val_df, test_df = dataset.alpha_split(
            train_size=0.7,
            test_size=0.2,
            random_state=seed,
            validation_size=0.1,
            verbose=True)

    @parameterized.expand(utils.DEBUG_DATASETS)
    def test_split_w_sampling(self, dataset_name):

        seed = random.randint(0, 1000)
        alpha_train = 0.25

        # Test split size
        dataset = vars(datasets)[dataset_name]()
        train_df, val_df, test_df, test_ids = dataset.alpha_split(
            alpha_train=alpha_train,
            pz=0.5,
            py=0.5,
            train_size=500,
            test_size=300,
            random_state=seed,
            validation_size=120,
            verbose=True)
        self.assertEqual(len(train_df), 500)
        self.assertEqual(len(val_df), 120)
        for test_id in test_ids:
            self.assertEqual(len(test_df.loc[test_id]), 300)

        # Test random-deterministic
        dataset_identical = vars(datasets)[dataset_name]()
        train_df_identical, val_df_identical, test_df_identical, test_ids_identical = dataset_identical.alpha_split(
            alpha_train=alpha_train,
            pz=0.5,
            py=0.5,
            train_size=500,
            test_size=300,
            random_state=seed,
            validation_size=120,
            verbose=True)
        
        self.assertTrue(train_df_identical.equals(train_df))
        self.assertTrue(val_df_identical.equals(val_df))
        self.assertTrue(test_df_identical.equals(test_df))

        for test_id, test_id_identical in zip(test_ids, test_ids_identical):
            self.assertTrue(test_df_identical.loc[test_id_identical].equals(test_df.loc[test_id]))

        # Test distinct
        dataset_distinct = vars(datasets)[dataset_name]()
        train_df_distinct, val_df_distinct, test_df_distinct, test_ids_distinct = dataset_distinct.alpha_split(
            alpha_train=alpha_train,
            pz=0.5,
            py=0.5,
            train_size=500,
            test_size=300,
            random_state=seed+1,
            validation_size=120,
            verbose=True)
        self.assertFalse(train_df_distinct.equals(train_df))
        self.assertFalse(val_df_distinct.equals(val_df))
        self.assertFalse(test_df_distinct.equals(test_df))
        
        for test_id, test_id_distinct in zip(test_ids, test_ids_distinct):
            self.assertFalse(test_df_distinct.loc[test_id_distinct].equals(test_df.loc[test_id]))

        # Try ratio split
        dataset = vars(datasets)[dataset_name]()
        train_df, val_df, test_df, test_ids = dataset.alpha_split(
            alpha_train=alpha_train,
            pz=0.5,
            py=0.5,
            train_size=0.7,
            test_size=0.2,
            random_state=seed,
            validation_size=0.1,
            verbose=True)
    