import pandas as pd
import numpy as np
import itertools
from math import ceil
from sklearn.model_selection import train_test_split
from warnings import warn


def prob_split(p_pos_train_z1, p_pos_train_z0, p_mix_z1, alpha_test):
    """Calculate probability constraint given some priors"""

    assert 0 <= p_pos_train_z1 <= 1
    assert 0 <= p_pos_train_z0 <= 1
    assert 0 <= p_mix_z1 <= 1
    assert alpha_test >= 0

    C_z = p_mix_z1

    p_mix_z0 = 1 - p_mix_z1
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


def number_split(p_pos_train_z1, 
                 p_pos_train_z0, 
                 p_mix_z1, 
                 alpha_test, 
                 train_test_ratio=5, 
                 n_test=100, 
                 verbose=True):
    """
    Calculates the required number of samples for each category in a confounded dataset.

    Args:
        p_pos_train_z1: Probability of positive class in training set for Z=1.
        p_pos_train_z0: Probability of positive class in training set for Z=0.
        p_mix_z1: Probability of Z=1 in the source domain.
        alpha_test: Confounding strength in the test set.
        train_test_ratio: Ratio of training samples to test samples.
        n_test: Number of test samples.
        verbose: Whether to print warnings.

    Returns:
        A dictionary containing the calculated sample numbers for each category, 
        or None if the calculation results in invalid values.
    """

    assert isinstance(train_test_ratio, int)
    assert isinstance(n_test, int)
    
    mix_param_dict = prob_split(
        p_pos_train_z0=p_pos_train_z0,
        p_pos_train_z1=p_pos_train_z1,
        p_mix_z1=p_mix_z1,
        alpha_test=alpha_test,
    )

    if not all(0 < mix_param_dict[key] < 1 for key in mix_param_dict.keys() if key not in ['alpha_test', 'alpha_train']):
        if verbose:
            print(f"Invalid test set probabilities: P(Y=1|Z=0):{mix_param_dict['p_pos_test_z0']}, P(Y=1|Z=1):{mix_param_dict['p_pos_test_z1']}")
        return None

    n_train = n_test * train_test_ratio

    # Calculate sample sizes for each group
    n_z1_train = ceil(n_train * mix_param_dict["C_z"])
    n_z1_test = ceil(n_test * mix_param_dict["C_z"])

    n_z0_train = n_train - n_z1_train
    n_z0_test = n_test - n_z1_test

    n_z1_p_train = ceil(n_z1_train * mix_param_dict["p_pos_train_z1"])
    n_z0_p_train = ceil(n_z0_train * mix_param_dict["p_pos_train_z0"])

    n_z1_p_test = ceil(n_z1_test * mix_param_dict['p_pos_test_z1'])
    n_z0_p_test = ceil(n_z0_test * mix_param_dict['p_pos_test_z0'])

    n_z1_n_train = n_z1_train - n_z1_p_train
    n_z0_n_train = n_z0_train - n_z0_p_train

    n_z1_n_test = n_z1_test - n_z1_p_test
    n_z0_n_test = n_z0_test - n_z0_p_test

    # Check for invalid sample numbers (negative or zero)
    if any(val <= 0 for val in [n_z0_p_train, n_z0_n_train, n_z1_p_train, n_z1_n_train, 
                               n_z0_p_test, n_z0_n_test, n_z1_p_test, n_z1_n_test]):
        if verbose:
            print("Invalid sample numbers encountered.")
        return None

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

    return ans


def theo_config(p_pos_train_z0, p_pos_train_z1, alpha_test, n_test, train_test_ratio):

    # THEORETICAL SETTING
    #configure the provenance-specific parameters for train/test splits
    # use n = 600 for pitts corpus
    # n_test = 150 #test set size
    # fraction of both train/test data drawn from domain z1 irrespective of class label
    # fraction drawn from z0 would be 1-p_mix_z1_l[s
    # this is a list of distributions, experiments will be conducted at each of these settings 
    p_mix_z1 = [0.5]

    # alpha_test is p(y=1|z=1) / p(y=1|z=0): the ratio between test set probabilities of the positive class by site/domain
    
    # make sure the input are lists
    if not isinstance(p_pos_train_z0, list):
        p_pos_train_z0 = [p_pos_train_z0]
    if not isinstance(p_pos_train_z1, list):
        p_pos_train_z1 = [p_pos_train_z1]
    if not isinstance(alpha_test, list):
        alpha_test = [alpha_test]


    theo_config = []
    for combination in itertools.product(p_pos_train_z0, 
                                        p_pos_train_z1, 
                                        p_mix_z1,
                                        alpha_test
                                        ):


        number_config = number_split(p_pos_train_z0=combination[0], 
                            p_pos_train_z1 = combination[1], 
                            p_mix_z1 = combination[2], alpha_test = combination[3],
                            train_test_ratio = train_test_ratio, 
                            n_test=n_test,
                            verbose=True #set verbose to True to see which invalid combinations are ignored and why
                                    )

        # # enforce each group*label has at least 10 samples
        if (number_config is not None):
            if np.all([number_config[k] >= 10 for k in list(number_config.keys())[:-1]]):
                theo_config.append(number_config)
        # theoretical_full_settings.append(number_setting)

    return theo_config



def tune_proportion(df, dfkey, setting, sample=False, seed=None):
    """
    Splits a DataFrame into training and testing sets based on specified proportions

    Args:
        df (pandas.DataFrame): The input DataFrame.
        dfkey (str): The key in 'setting' that specifies the data split key (e.g., 'data').
        setting (dict): A dictionary containing configuration settings.
            - f'{dfkey}_train' (int): Number of samples for the training set.
            - f'{dfkey}_test' (int): Number of samples for the testing set.
        sample (bool, optional): Whether to sample data if there are insufficient samples. Defaults to False.
        seed (int, optional): Random seed for splitting. Defaults to None.

    Returns:
        tuple: A tuple containing the training and testing DataFrames.

    Raises:
        ValueError: If the sum of training and testing set sizes exceeds the total number of unique IDs.
    """

    uniq_id = df['id'].unique()
    n_target = setting[f'{dfkey}_train'] + setting[f'{dfkey}_test']


    # Handle case with one unique ID (reuse training for validation)
    if len(uniq_id) == 1:
        df_train, df_test = train_test_split(df, test_size=setting[f'{dfkey}_test'] / n_target, shuffle=True, random_state=seed)

    # Handle case with sufficient unique IDs
    elif len(uniq_id) >= n_target:
        train_id, test_id = train_test_split(uniq_id, train_size=setting[f'{dfkey}_train'], test_size=setting[f'{dfkey}_test'], shuffle=True, random_state=seed)
        df_train, df_test = df.loc[train_id.index], df.loc[test_id.index]

    # Handle insufficient unique IDs with sampling (if enabled)
    elif sample:
        train_id, test_id = train_test_split(uniq_id, test_size=setting[f'{dfkey}_test'] / n_target, shuffle=True, random_state=seed)
        df_train = df[df.id.isin(train_id)]
        df_test = df[df.id.isin(test_id)]

        # Oversample training set if necessary
        if len(df_train) < setting[f'{dfkey}_train']:
            train_extra = df_train.sample(n=setting[f'{dfkey}_train'] - len(df_train), replace=True)
            df_train = pd.concat([df_train, train_extra], axis=0, ignore_index=True)

        # Undersample testing set if necessary
        if len(df_test) > setting[f'{dfkey}_test']:
            df_test = df_test.sample(n=setting[f'{dfkey}_test'], replace=False)

    # Handle insufficient unique IDs without sampling (warn and return None)
    else:
        warn("Insufficient unique IDs for splitting. Set 'sample' to True or augment the dataset.")
        return None, None

    return df_train, df_test

def read_data(data_name):
    df = pd.read_csv(f"/data/{data_name}.csv", index_col = 0)
    if data_name == 'pitts':
        gender_map = {'female': 1, 'male': 0} # code female as 1
        df['gender'] = df['gender'].replace(gender_map)
        # split original dataset into two
        df_0 = df.query("gender==0").reset_index(drop=True)
        df_1 = df.query("gender==1").reset_index(drop=True)

    elif data_name == 'wls':
        # split original dataset into two
        df_0 = df[df['gender']==0]
        df_1 = df[df['gender']==1]
    
        return df_male, df_female
    
    elif data_name == 'ccc':

        # split original dataset into two
        df_0 = df[df['gender']==0]
        df_1 = df[df['gender']==1]

    return df_0, df_1


def load_data(self, data_name, sample = True, n_test = 150, data_seed = 123):
        df0, df1 = read_data(data_name)
        setts = generate_theoretical_settings(p_pos_train_z0 = [self.pz0], p_pos_train_z1 = [self.pz1], 
                                              alpha_test=[self.alpha], n_test = n_test)
        # get one setting
        assert setts, 'no available settings'
        sett = np.random.choice(setts)
        
        # create random data split
        logging.debug(f'random seed for data split is {data_seed}')
        dfs = create_mix(df0=df0, df1=df1, target=self.label, setting=sett, sample=sample, 
                         seed=data_seed)
        # check if the data meets the intended distribution
        train_df = dfs['train']
        test_df = dfs['test']
        
        self.check_dist(train_df, test_df)
        logging.info('data distribution is consistent with configuration...')
        # check duplicate rates in train and test
        dp_train = get_duplicates(train_df)
        dp_test = get_duplicates(test_df)
        
        self.duplicates = {'train': dp_train, 'test': dp_test}
        self.data = dfs

        # get data for confounder model training
        # train gender model using only healthy patients
        healthy_dfs = self.data.copy()
        healthy_dfs['train'] = healthy_dfs['train'][healthy_dfs['train'][self.label]==0].reset_index()
        healthy_dfs['test'] = healthy_dfs['test'][healthy_dfs['test'][self.label]==0].reset_index()

        self.confounder_data = healthy_dfs