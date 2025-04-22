import random
import pandas as pd
import numpy as np
from tqdm import tqdm
import itertools
from ..utils.create_splits import number_split, create_mix, appendMetrics

# FullEavluate(x, y, confounder, UID)


class FullEval:

    def __init__(
        self,
        df0,
        df1,
        domain_col: str,
        z_Categories,
        p_pos_train_z0_ls,
        p_pos_train_z1_ls,
        p_mix_z1_ls,
        n_test,
        label: str = "label_binary",
        train_test_ratio: int = 4,
    ):
        """
        Full Evaluation over all alpha_test list
        """
        self.p_pos_train_z0_ls = p_pos_train_z0_ls
        self.p_pos_train_z1_ls = p_pos_train_z1_ls
        self.p_mix_z1_ls = p_mix_z1_ls
        self.df0 = df0
        self.df1 = df1
        self.label = label
        self.domain_col = domain_col
        self.z_Categories = z_Categories

        alpha_test_ls = np.concatenate(
            [np.float_power(10, np.linspace(
                start=-2, stop=2, num=40)), [0.2, 1, 5]]
        )

        valid_full_settings = []
        for combination in itertools.product(
            self.p_pos_train_z0_ls,
            self.p_pos_train_z1_ls,
            self.p_mix_z1_ls,
            alpha_test_ls,
        ):

            number_setting = number_split(
                p_pos_train_z0=combination[0],
                p_pos_train_z1=combination[1],
                p_mix_z1=combination[2],
                alpha_test=combination[3],
                train_test_ratio=train_test_ratio,
                n_test=n_test,
                verbose=False,
            )

            if number_setting is not None:
                if np.all(
                    [number_setting[k] >= 10 for k in list(
                        number_setting.keys())[:-1]]
                ):
                    valid_full_settings.append(number_setting)

        valid_n_full_settings = []

        for c in tqdm(valid_full_settings):
            c = c.copy()
            c["n_train"] = 0
            c["n_z0_pos_train"] = 1
            c["n_z0_neg_train"] = 1
            c["n_z1_pos_train"] = 1
            c["n_z1_neg_train"] = 1
            c["mix_param_dict"]["p_pos_train_z0"] = 0
            c["mix_param_dict"]["p_pos_train_z1"] = 0
            c["mix_param_dict"]["p_pos_train"] = 0
            c["mix_param_dict"]["alpha_train"] = 0

            # create train/test split according to stats
            dfs = create_mix(
                df0=self.df0,
                df1=self.df1,
                target=self.label,
                setting=c,
                sample=False,
                seed=222,
            )

            if dfs is None:
                continue

            valid_n_full_settings.append(c)

            tmp_df = [x["mix_param_dict"] for x in valid_n_full_settings]

            tmp_df = pd.DataFrame(tmp_df)

            tmp_df["alpha_train"] = tmp_df["alpha_train"].round(4)
            tmp_df["C_y1"] = np.floor(tmp_df["C_y"] * 10) / 10
            tmp_df["combination"] = valid_n_full_settings

        self.valid_full_settings = tmp_df["combination"]

    def doEval(self, logfile: str, seed: int = 123):

        random.seed(seed)
        _rand = random.randint(0, 2**32 - 1)

        record_valid_settings_n = []
        retMetrics = {}

        for c in tqdm(self.valid_full_settings, file=open(logfile, "w")):

            c = c.copy()

            dfs = create_mix(
                df0=self.df0,
                df1=self.df1,
                target=self.label,
                setting=c,
                sample=False,
                seed=_rand,
            )

            if dfs is None:
                continue

            record_valid_settings_n.append(c)

            y_train = dfs["train"][self.label]
            y_test = dfs["test"][self.label]

            n_test = len(y_test)

            y_probs_auprc_weightsEdited = dfs["test"][[
                "ycat_0", "ycat_1"]].values

            ret = c

            ret_code = 1

            idx_df0 = dfs["test"][self.domain_col] == self.z_Categories[0]
            idx_df1 = dfs["test"][self.domain_col] == self.z_Categories[1]

            _ = appendMetrics(
                ret=retMetrics,
                sufix="weightsEdited",
                y_true=y_test,
                y_prob=y_probs_auprc_weightsEdited[:, 1],
                f1_cutoff=0.5,
            )
            _ = appendMetrics(
                ret=retMetrics,
                sufix="weightsEdited_df0",
                y_true=y_test[idx_df0],
                y_prob=y_probs_auprc_weightsEdited[idx_df0, 1],
                f1_cutoff=0.5,
            )
            _ = appendMetrics(
                ret=retMetrics,
                sufix="weightsEdited_df1",
                y_true=y_test[idx_df1],
                y_prob=y_probs_auprc_weightsEdited[idx_df1, 1],
                f1_cutoff=0.5,
            )

        df_eval = pd.DataFrame(retMetrics)

        for k in record_valid_settings_n[0]["mix_param_dict"].keys():
            df_eval[k] = [
                _dict["mix_param_dict"][k] for _dict in record_valid_settings_n
            ]

        for k in record_valid_settings_n[0].keys():
            if k != "mix_param_dict":
                df_eval[k] = [_dict[k] for _dict in record_valid_settings_n]

        return df_eval
