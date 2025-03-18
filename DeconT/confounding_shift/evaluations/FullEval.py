import pandas as pd
import numpy as np
from tqdm import tqdm
import itertools

# FullEavluate(x, y, confounder, UID)


class FullEval:

    def __init__(
        self,
        p_pos_train_z0_ls,
        p_pos_train_z1_ls,
        p_mix_z1_ls,
        n_test,
    ):
        self.p_pos_train_z0_ls = p_pos_train_z0_ls
        self.p_pos_train_z1_ls = p_pos_train_z1_ls
        self.p_mix_z1_ls = p_mix_z1_ls


        alpha_test_ls = np.concatenate(
            [np.float_power(10, np.linspace(start=-2, stop=2, num=40)), [0.2, 1, 5]]
        )

        valid_full_settings = []
        for combination in itertools.product(
            p_pos_train_z0_ls, p_pos_train_z1_ls, p_mix_z1_ls, alpha_test_ls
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
                    [number_setting[k] >= 10 for k in list(number_setting.keys())[:-1]]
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
            dfs = create_mix(df0=df0, df1=df1, target=label, setting=c, sample=False, seed=222)

            if dfs is None:
                continue

            valid_n_full_settings.append(c)

            tmp_df = [x["mix_param_dict"] for x in valid_n_full_settings]

            tmp_df = pd.DataFrame(tmp_df)

            tmp_df["alpha_train"] = tmp_df["alpha_train"].round(4)
            tmp_df["C_y1"] = np.floor(tmp_df["C_y"] * 10) / 10
            tmp_df["combination"] = valid_n_full_settings

        valid_full_settings = tmp_df["combination"]



        return 1


    def doEval():

        for c in tqdm(valid_full_settings, file=open(log_f, "w")):

            c = c.copy()

            dfs = create_mix(
                df0=df0,
                df1=df1,
                target=label,
                setting=c,
                sample=False,
                seed=_rand,
            )

            if dfs is None:
                continue

         

            c["run"] = iRun
            record_valid_settings_n.append(c)

            y_train = dfs["train"][label]
            y_test = dfs["test"][label]

            n_test = len(y_test)

            y_probs_auprc_weightsEdited = dfs["test"][["ycat_0", "ycat_1"]].values

            ret = c

            ret_code = 1

            idx_df0 = dfs["test"][domain_col] == z_Categories[0]
            idx_df1 = dfs["test"][domain_col] == z_Categories[1]

