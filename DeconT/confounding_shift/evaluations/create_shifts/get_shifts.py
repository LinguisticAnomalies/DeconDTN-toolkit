from sklearn.model_selection import train_test_split
import pandas as pd
import warnings
import numpy as np
import itertools


# create desired distribution shift
# 1. Given the hyperparameters, create a hypothetical mixture dataset setting
# 2. Pass the dataset to the setting
# 3. Make sure train and test set are separated by id and the proportion is kept

def _confoundSplit(p_pos_train_z1, p_pos_train_z0, p_mix_z1, alpha_test):
    """Calculate probability constraint given some priors"""

    assert 0 <= p_pos_train_z1 <= 1
    assert 0 <= p_pos_train_z0 <= 1
    assert 0 <= p_mix_z1 <= 1
    assert alpha_test >= 0

    C_z = p_mix_z1

    p_mix_z0 = 1 - p_mix_z1

    # C_y = P(y=1) = P(z=0) * P(y=1|z=0) + P(z=1) * P(y=1|z=1)
    C_y = p_mix_z0 * p_pos_train_z0 + p_mix_z1 * p_pos_train_z1

    p_pos_test_z0 = C_y / (1 - (1 - alpha_test) * C_z)
    p_pos_test_z1 = alpha_test * p_pos_test_z0

    alpha_train = p_pos_train_z1 / p_pos_train_z0

    return {
        "p_pos_train_z0": p_pos_train_z0,
        "p_pos_train_z1": p_pos_train_z1,
        "p_pos_train": C_y,
        "p_pos_test": C_y,
        "p_mix_z0": p_mix_z0,
        "p_mix_z1": p_mix_z1,
        "alpha_train": alpha_train,
        "alpha_test": alpha_test,
        "p_pos_test_z0": p_pos_test_z0,
        "p_pos_test_z1": p_pos_test_z1,
        "C_y": C_y,
        "C_z": C_z,
    }


def _number_split(p_pos_train_z1,
                  p_pos_train_z0,
                  p_mix_z1,
                  alpha_test,
                  train_test_ratio=5,
                  n_test=100,  # set the number for tests
                  verbose=True
                  ):
    """Get required number of samples for each category"""
    assert isinstance(train_test_ratio, int)
    assert isinstance(n_test, int)

    mix_param_dict = _confoundSplit(
        p_pos_train_z0=p_pos_train_z0,
        p_pos_train_z1=p_pos_train_z1,
        p_mix_z1=p_mix_z1,
        alpha_test=alpha_test,
    )

    # assert all probability between 0 and 1
    if all(0 < mix_param_dict[key] < 1 for key in mix_param_dict.keys() if key not in ['alpha_test', 'alpha_train']):

        n_train = n_test * train_test_ratio

        n_z1_train = round(n_train * mix_param_dict["C_z"])
        n_z1_test = round(n_test * mix_param_dict["C_z"])

        n_z0_train = n_train - n_z1_train
        n_z0_test = n_test - n_z1_test

        n_z1_p_train = round(n_z1_train * mix_param_dict["p_pos_train_z1"])
        n_z0_p_train = round(n_z0_train * mix_param_dict["p_pos_train_z0"])

        n_z1_p_test = round(n_z1_test * mix_param_dict['p_pos_test_z1'])
        n_z0_p_test = round(n_z0_test * mix_param_dict['p_pos_test_z0'])

        n_z1_n_train = n_z1_train - n_z1_p_train
        n_z0_n_train = n_z0_train - n_z0_p_train

        n_z1_n_test = n_z1_test - n_z1_p_test
        n_z0_n_test = n_z0_test - n_z0_p_test

        ans = {
            "n_train": n_train,
            "n_test": n_test,
            "n_z0_pos_train": n_z0_p_train,
            "n_z0_neg_train": n_z0_n_train,
            "n_z0_pos_test": n_z0_p_test,
            "n_z0_neg_test": n_z0_n_test,
            "n_z1_pos_train": n_z1_p_train,
            "n_z1_neg_train": n_z1_n_train,
            "n_z1_pos_test": n_z1_p_test,
            "n_z1_neg_test": n_z1_n_test,
            "mix_param_dict": mix_param_dict
        }

        if all(ans[key] > 0 for key in ans.keys() if key != 'mix_param_dict'):

            return ans

        elif verbose:
            print("Invalid sample numbers ", [
                  (key, val) for key, val in ans.items() if key != 'mix_param_dict'])
            return None

    elif verbose:
        print(
            f"Invalid test set probability P(Y=1|Z=0):{mix_param_dict['p_pos_test_z0']}, P(Y=1|Z=1):{mix_param_dict['p_pos_test_z1']}")

    return None


def _adjust_sample(data, target_size, seed):
    if len(data) < target_size:
        return pd.concat([data, data.sample(n=target_size - len(data), replace=True)], ignore_index=True)
    return data.sample(n=target_size, random_state=seed)


def _tune_proportion(df, dfkey, setting, sample, seed):
    uniq_id = df['id'].unique()
    n_target = setting[f'{dfkey}_train'] + setting[f'{dfkey}_test']
    test_ratio = setting[f'{dfkey}_test'] / n_target

    # Sufficient unique IDs for splitting, make sure to keep the train test setting
    if len(uniq_id) >= n_target:
        left_id = df['id'].drop_duplicates(keep='last')
        train_id, test_id = train_test_split(left_id,
                                             train_size=setting[f'{dfkey}_train'],
                                             test_size=setting[f'{dfkey}_test'],
                                             shuffle=True, random_state=seed)
        df_train, df_test = df.loc[train_id.index], df.loc[test_id.index]

    else:
        if len(uniq_id) == 1:  # EDGE CASE: Single unique ID
            df_train, df_test = train_test_split(
                df, test_size=test_ratio, shuffle=True, random_state=seed)
        else:
            train_id, test_id = train_test_split(
                uniq_id, test_size=test_ratio, shuffle=True, random_state=seed)
            df_train = df[df['id'].isin(train_id)]
            df_test = df[df['id'].isin(test_id)]

    if len(df_train) < setting[f'{dfkey}_train'] or len(df_test) < setting[f'{dfkey}_test']:
        if sample:
            df_train = _adjust_sample(
                df_train, setting[f'{dfkey}_train'], seed)
            df_test = _adjust_sample(df_test, setting[f'{dfkey}_test'], seed)
        else:
            warnings.warn("Set sample=True or augment the dataset.")
            return None, None

    return df_train, df_test


def generate_theoretical_settings(p_pos_train_z0, p_pos_train_z1, alpha_test, pz1_mix=0.5, n_test=150):

    # THEORETICAL SETTING
    # configure the provenance-specific parameters for train/test splits
    # use n = 600 for pitts corpus
    train_test_ratio = 4
    # n_test = 150 #test set size
    # fraction of both train/test data drawn from domain z1 irrespective of class label
    # fraction drawn from z0 would be 1-p_mix_z1_l[s
    # this is a list of distributions, experiments will be conducted at each of these settings
    p_mix_z1 = [pz1_mix]

    # alpha_test is p(y=1|z=1) / p(y=1|z=0): the ratio between test set probabilities of the positive class by site/domain

    # make sure the input are lists
    if not isinstance(p_pos_train_z0, list):
        p_pos_train_z0 = [p_pos_train_z0]
    if not isinstance(p_pos_train_z1, list):
        p_pos_train_z1 = [p_pos_train_z1]
    if not isinstance(alpha_test, list):
        alpha_test = [alpha_test]

    theoretical_full_settings = []
    for combination in itertools.product(p_pos_train_z0,
                                         p_pos_train_z1,
                                         p_mix_z1,
                                         alpha_test
                                         ):

        number_setting = _number_split(p_pos_train_z0=combination[0],
                                       p_pos_train_z1=combination[1],
                                       p_mix_z1=combination[2], alpha_test=combination[3],
                                       train_test_ratio=train_test_ratio,
                                       n_test=n_test,
                                       verbose=True  # set verbose to True to see which invalid combinations are ignored and why
                                       )

        # # enforce each group*label has at least 10 samples
        if (number_setting is not None):
            if np.all([number_setting[k] >= 10 for k in list(number_setting.keys())[:-1]]):
                theoretical_full_settings.append(number_setting)
        # theoretical_full_settings.append(number_setting)

    return theoretical_full_settings


def iid_split(df, pz0, pz1, target, data_seed, n_valid):
    # get a evaluation dataset identical to training set
    # df = df.drop_duplicates(subset='id')
    setts = generate_theoretical_settings(p_pos_train_z0=[pz0], p_pos_train_z1=[pz1],
                                          alpha_test=[pz1/pz0], n_test=n_valid)
    # choose 1 setting
    sett = np.random.choice(setts)
    df1 = df[df['gender'] == 1]
    df0 = df[df['gender'] == 0]
    dfs = create_mix(df0=df0, df1=df1, target=target, setting=sett, sample=True,
                     seed=data_seed)
    train_df = dfs['train']
    eval_df = dfs['test']
    return train_df, eval_df


def create_mix(df1, df0, target, pz0, pz1, alpha_test, pz1_mix=0.5, n_test=150, sample=False, seed=2023):
    """ Create a mixture dataset from two source based on pre-set constraints"""
    # 03/26/2024 change log: if sample, make sure it is sampled after split so one record won't occur in both train and test
    # check if there is enough positive samples in each dataset
    # 10/06/2024 change log: in case one id has multiple records, make sure to separate them in train and test
    df0_pos = df0[df0[target] == 1]
    df0_neg = df0[df0[target] == 0]

    df1_pos = df1[df1[target] == 1]
    df1_neg = df1[df1[target] == 0]

    settings = _number_split(p_pos_train_z0=pz0, p_pos_train_z1=pz1,
                             p_mix_z1=pz1_mix, alpha_test=alpha_test, n_test=n_test)

    # choose 1 setting
    setting = np.random.choice(settings, random_state=seed)
    # for z0 positive
    df0_train_pos, df0_test_pos = _tune_proportion(
        df0_pos, 'n_z0_pos', setting, sample, seed)
    # for z0 negative
    df0_train_neg, df0_test_neg = _tune_proportion(
        df0_neg, 'n_z0_neg', setting, sample, seed)
    # for z1 positive
    df1_train_pos, df1_test_pos = _tune_proportion(
        df1_pos, 'n_z1_pos', setting, sample, seed)
    # for z1 negative
    df1_train_neg, df1_test_neg = _tune_proportion(
        df1_neg, 'n_z1_neg', setting, sample, seed)

    # assemble mixed train and test
    df_train = pd.concat([df0_train_pos, df0_train_neg,
                         df1_train_pos, df1_train_neg], axis=0, ignore_index=True)
    df_test = pd.concat([df0_test_pos, df0_test_neg,
                        df1_test_pos, df1_test_neg], axis=0, ignore_index=True)

    # in case there is only one id in the subset, data leakage will guarantee to occur
    if any(n != 1 for n in [df0_pos.id.nunique(), df0_neg.id.nunique(), df1_pos.id.nunique(), df1_neg.id.nunique()]):
        assert ~df_train['id'].isin(df_test['id']).any(), 'Data Leakage!'
    return {'train': df_train, 'test': df_test, 'setting': setting}
