import pandas as pd
import numpy as np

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

        return 1

    def doEval():
        return 1
