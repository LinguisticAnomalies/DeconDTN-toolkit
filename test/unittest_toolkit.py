import os
import unittest
import pandas as pd
import numpy as np
import glob
from DeconT.preprocessing import load_HateSpeech_dynGen, load_HateSpeech_wsf
from DeconT.confounding_shift.utils import create_mix


class TestDeconToolkit(unittest.TestCase):
    def __init__(self, methodName="runTest"):
        super().__init__(methodName)
        # Dataset params
        self.dyngen_path = "./test/data/HateSpeech/Dynamically Generated Hate Dataset v0.2.3.csv"
        df_dynGen = pd.read_csv(self.dyngen_path)
        self.n_sample_dyngen = len(df_dynGen)

        self.wsf_path = "./test/data/HateSpeech/hate-speech-dataset/all_files/"
        self.wsf_path_anno = "./test/data/HateSpeech/hate-speech-dataset/annotations_metadata.csv"
        txt_files = glob.glob(os.path.join(
            "./test/data/HateSpeech/hate-speech-dataset/all_files/", "*.txt"))
        self.n_sample_wsf = len(txt_files)

        # Split params
        self.c = {
            "n_train": 800,
            "n_test": 200,
            "n_z0_pos_train": 40,
            "n_z0_neg_train": 360,
            "n_z0_pos_test": 30,
            "n_z0_neg_test": 70,
            "n_z1_pos_train": 200,
            "n_z1_neg_train": 200,
            "n_z1_pos_test": 30,
            "n_z1_neg_test": 70,
            "mix_param_dict": {
                "p_pos_train_z0": 0.1,
                "p_pos_train_z1": 0.5,
                "p_pos_train": 0.3,
                "p_pos_test": 0.3,
                "p_mix_z0": 0.5,
                "p_mix_z1": 0.5,
                "alpha_train": 5.0,
                "alpha_test": 1.0,
                "p_pos_test_z0": 0.3,
                "p_pos_test_z1": 0.3,
                "C_y": 0.3,
                "C_z": 0.5,
                "C_y_test": 0.3,
            },
        }

    def test_load_HateSpeech_dynGen(self):
        df = load_HateSpeech_dynGen(self.dyngen_path)

        # Check if DataFrame is loaded properly
        self.assertEqual(len(df), self.n_sample_dyngen)  # Expecting 41144 rows

        # Check if label mapping is correct
        self.assertListEqual(df['label'].unique().tolist(), [
                             'hate', 'nothate'])
        self.assertListEqual(df['label_binary'].unique().tolist(), [1, 0])

        # Check if dfSource column is added correctly
        self.assertTrue(all(df['dfSource'] == 'dynGen'))

        # Check if ssid column is correctly generated
        expected_ssids = ["dynGen_" + str(x)
                          for x in np.arange(self.n_sample_dyngen)]
        self.assertListEqual(df['ssid'].tolist(), expected_ssids)

    def test_load_HateSpeech_wsf(self):
        df = load_HateSpeech_wsf(self.wsf_path, self.wsf_path_anno)

        # Check if DataFrame is loaded properly
        # Expecting 10944 rows
        self.assertEqual(len(df), self.n_sample_wsf,
                         "Warning: a presence of data without label")

        # Check if label mapping is correct
        self.assertListEqual(df['label'].unique().tolist(), [
                             'hate', 'nothate'])
        self.assertListEqual(df['label_binary'].unique().tolist(), [1, 0])

        # Check if dfSource column is added correctly
        self.assertTrue(all(df['dfSource'] == 'wsf'))

        # Check if ssid column is correctly generated
        expected_ssids = ["wsf_" + str(x)
                          for x in np.arange(self.n_sample_dyngen)]
        self.assertListEqual(df['ssid'].tolist(), expected_ssids)

    def test_create_mix(self):
        label_main_binary = "label_binary"

        df0 = load_HateSpeech_dynGen(self.dyngen_path)
        df1 = load_HateSpeech_wsf(self.wsf_path, self.wsf_path_anno)
        dfs = create_mix(
            df0=df0,
            df1=df1,
            target=label_main_binary,
            setting=self.c,
            sample=False,
            # seed=random.randint(0,1000),
            seed=222,
        )

        df_train, df_test = dfs["train"], dfs["test"]

        # Check if DataFrame is create properly according to c
        self.assertEqual(len(df_train), self.c["n_train"])
        self.assertEqual(len(df_test), self.c["n_test"])
        # z0
        self.assertEqual(len(df_train.loc[(df_train["label_binary"] == 1) & (
            df_train["dfSource"] == 'dynGen')]), self.c["n_z0_pos_train"])
        self.assertEqual(len(df_train.loc[(df_train["label_binary"] == 0) & (
            df_train["dfSource"] == 'dynGen')]), self.c["n_z0_neg_train"])
        self.assertEqual(len(df_test.loc[(df_test["label_binary"] == 1) & (
            df_test["dfSource"] == 'dynGen')]), self.c["n_z0_pos_test"])
        self.assertEqual(len(df_test.loc[(df_test["label_binary"] == 0) & (
            df_test["dfSource"] == 'dynGen')]), self.c["n_z0_neg_test"])
        # z1
        self.assertEqual(len(df_train.loc[(df_train["label_binary"] == 1) & (
            df_train["dfSource"] == 'wsf')]), self.c["n_z1_pos_train"])
        self.assertEqual(len(df_train.loc[(df_train["label_binary"] == 0) & (
            df_train["dfSource"] == 'wsf')]), self.c["n_z1_neg_train"])
        self.assertEqual(len(df_test.loc[(df_test["label_binary"] == 1) & (
            df_test["dfSource"] == 'wsf')]), self.c["n_z1_pos_test"])
        self.assertEqual(len(df_test.loc[(df_test["label_binary"] == 0) & (
            df_test["dfSource"] == 'wsf')]), self.c["n_z1_neg_test"])

        # Check if label mapping is correct
        self.assertListEqual(dfs["train"]['label'].unique().tolist(), [
                             'hate', 'nothate'])
        self.assertListEqual(
            dfs["test"]['label_binary'].unique().tolist(), [1, 0])

        self.assertListEqual(dfs["train"]['label'].unique().tolist(), [
                             'hate', 'nothate'])
        self.assertListEqual(
            dfs["test"]['label_binary'].unique().tolist(), [1, 0])

        # Check data leakage
        df_train_inner = df_train[~df_train.isin(df_test).all(axis=1)]
        df_test_inner = df_test[~df_test.isin(df_train).all(axis=1)]
        self.assertEqual(True, df_train_inner.equals(df_train))
        self.assertEqual(True, df_test_inner.equals(df_test))

        # Check random seed
        dfs_221 = create_mix(
            df0=df0,
            df1=df1,
            target=label_main_binary,
            setting=self.c,
            sample=False,
            # seed=random.randint(0,1000),
            seed=221,
        )
        self.assertEqual(False, dfs_221["train"].equals(df_train))
        self.assertEqual(False, dfs_221["test"].equals(df_test))


if __name__ == '__main__':
    unittest.main()
