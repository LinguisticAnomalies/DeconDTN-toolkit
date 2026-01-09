from typing import Dict, List, Optional, Tuple, Union
import logging
import pandas as pd
import numpy as np
from pathlib import Path
from prettytable import PrettyTable
import itertools
import os
import glob


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-5s %(message)s",
    datefmt="%Y/%m/%d %H:%M:%S"
)
logger = logging.getLogger(__name__)


def load_data(data_name:str) -> Tuple[pd.DataFrame, pd.DataFrame, str, str]:
    """
    Load the data from the data_name.
    """
    
    if data_name == 'pitts':
        pitts_path = Path(__file__).parent.parent / "example_data" / "processed_pitts_last.csv"
        df_pitts = pd.read_csv(pitts_path)
        gender_map = {'female': 1, 'male': 0} # code female as 1
        df_pitts['gender'] = df_pitts['gender'].replace(gender_map)
        # split original dataset into two
        df_pitts_male = df_pitts.query("gender==0").reset_index(drop=True)
        df_pitts_female = df_pitts.query("gender==1").reset_index(drop=True)
        
        return (df_pitts_male, df_pitts_female), 'label', 'gender'

    elif data_name == 'shac':
        shac_path = Path(__file__).parent.parent / "example_data" / "processed_SHAC.csv" 
        df_shac = pd.read_csv(shac_path)
        location_map = {'uw': 0, 'mimic': 1}
        df_shac['location'] = df_shac["location"].apply(lambda x: location_map[x])
        df_shac['label'] = df_shac['Drug'].astype(int)
        df_shac = df_shac[['text', 'label', 'location', 'id']]
        df_uw = df_shac.query("location==0").reset_index(drop=True)
        df_mimic = df_shac.query("location==1").reset_index(drop=True)
        
        return (df_uw, df_mimic), 'label', 'location'
    
    elif data_name == 'hate_speech':
        hate_speech_dir= Path(__file__).parent.parent / "example_data" / "hate_speech"
        df_dynGen = load_HateSpeech_dynGen(
            file=hate_speech_dir / "hate_speech_dynGen.csv",
        )
        df_wsf = load_HateSpeech_wsf(
            file=hate_speech_dir /  "hate_speech_wsf.csv",
            annotation_file=hate_speech_dir / "hate_speech_wsf_annotations.csv",
        )
        return (df_dynGen, df_wsf), 'label', 'source'
    

def calc_conditional_prob(df: pd.DataFrame, z_value: int, label_col='target', domain_col='confounder') -> float:
        """Calculate P(Y=1|Z=z)"""
        subset = df[df[domain_col] == z_value]
        return len(subset[subset[label_col] == 1]) / (len(subset) + 1e-9)


def print_pretty_table(train_df: pd.DataFrame, test_dfs: Union[pd.DataFrame, List[pd.DataFrame]], test_ids: Optional[List[np.array]] = None,
                        val_df: Optional[pd.DataFrame] = None, label_col='target', domain_col='confounder') -> None:
    
    # Train df
    p_z1_train = calc_conditional_prob(train_df, 1, label_col, domain_col)
    p_z0_train = calc_conditional_prob(train_df, 0, label_col, domain_col)
    n_z1_train_pos = len(train_df[(train_df[domain_col] == 1) & (train_df[label_col] == 1)])
    n_z0_train_pos = len(train_df[(train_df[domain_col] == 0) & (train_df[label_col] == 1)])
    # total train and test samples
    n_train = len(train_df)
    
    table = PrettyTable()
    table.field_names = ["P(Y=1|Z)", "Z=0 (# samples)", "Z=1 (# samples)", " # total samples"]
    table.add_row(["Train", f"{p_z0_train:.2f} ({n_z0_train_pos})", f"{p_z1_train:.2f} ({n_z1_train_pos})", n_train ])
    
    # Val df
    if val_df is not None:
        p_z1_val = calc_conditional_prob(val_df, 1, label_col, domain_col)
        p_z0_val = calc_conditional_prob(val_df, 0, label_col, domain_col)
        n_z1_val_pos = len(val_df[(val_df[domain_col] == 1) & (val_df[label_col] == 1)])
        n_z0_val_pos = len(val_df[(val_df[domain_col] == 0) & (val_df[label_col] == 1)])
        n_val = len(val_df)
        table.add_row(["Validation", f"{p_z0_val:.2f} ({n_z0_val_pos})", f"{p_z1_val:.2f} ({n_z1_val_pos})", n_val])
    
    # Test df
    if isinstance(test_dfs, pd.DataFrame):
        # Input a single test df w/o test_ids
        if not test_ids:
            test_dfs = [test_dfs]
        # Input a single test df w/ test_ids
        else:
            test_dfs = [test_dfs.loc[ids] for ids in test_ids]
    for test_df in test_dfs:
        n_z1_test_pos = len(test_df[(test_df[domain_col] == 1) & (test_df[label_col] == 1)])
        n_z0_test_pos = len(test_df[(test_df[domain_col] == 0) & (test_df[label_col] == 1)])
        n_test = len(test_df)
        p_z1_test = calc_conditional_prob(test_df, 1, label_col, domain_col)
        p_z0_test = calc_conditional_prob(test_df, 0, label_col, domain_col)
        alpha_test = p_z1_test / p_z0_test if p_z0_test > 0 else float('inf')
        table.add_row([f"Test (alpha test={alpha_test:.2f})", f"{p_z0_test:.2f} ({n_z0_test_pos})", f"{p_z1_test:.2f} ({n_z1_test_pos})", n_test])
    
    print(rf"Distribution of Generated Datasets:")
    print(table)


def scale_matrix_to_n(joint_distribution: Union[List[float], np.array], n: int) -> np.array:
    """
    Convert the joint distribution to a sample size matrix that sums up to n

    Args:
        joint_distribution (Union[List[float], np.array]): Joint distribution of
            attributes and labels, where each element represents the proportion
            for a specific (attribute, label) combination
        n (int): The sum of the sample size matrix

    Returns:
        np.array: A sample size matrix that follows the joint distribution and sums up to n 
    """
    # Scale the matrix
    scaled_matrix = joint_distribution * n

    # Get the integer part and the decimal remainders
    sample_matrix = np.floor(scaled_matrix).astype(int)
    remainders = scaled_matrix - sample_matrix

    # Distribute the 'diff' to the elements with the largest remainders
    diff = int(n - np.sum(sample_matrix))
    if diff > 0:
        # Get indices of the largest remainders, flattened
        inds = np.argpartition(remainders.flatten(), -diff)[-diff:]
        # Add 1 to those specific indices
        sample_matrix.flat[inds] += 1

    return sample_matrix


def get_attribute_label_cnt(data: pd.DataFrame,
                            attribute_col: str,
                            label_col: str,
                            n_attribute: int,
                            n_label: int
                            ) -> np.array:
    """
    Calculate the count of each attribute-label combination in the dataset.

    Return a 2D array where each cell [i, j] represents the count of 
    samples where the attribute value equals i and the label value equals j.

    Args:
        data (pd.DataFrame): The input DataFrame to split
        attribute_col (str): The name of the column containing attribute values
        label_col (str): The name of the column containing label values
        n_attribute (int): The number of expected attributes in the Dataframe
        n_label (int): The number of expected labels in the Dataframe

    Returns:
        np.array: A 2D array of shape (n_attribute, n_label) where each element 
            represents the count of samples for a specific attribute-label combination

    Note:
        n_attribute and n_label are passing to avoid omission (e.g. some labels don't present in the Dataframe).
    """
    attribute_label_cnt = np.zeros((n_attribute, n_label))
    for attribute in sorted(data[attribute_col].unique()):
        for label in sorted(data[label_col].unique()):
            attribute_label_cnt[attribute][label] = len(
                data[(data[attribute_col] == attribute) & (data[label_col] == label)])
    return attribute_label_cnt


def get_alpha_boundary(prior_y: float,
                       prior_z: float,
                       alpha_empirical_min: float = 0.1,
                       alpha_empirical_max: float = 10) -> Tuple[float, float]:
    """
    Caculate the alpha boundary given the marginal distribution P(Y) and P(Z)

    Args:
        prior_y (float): Marginal distribution P(Y)
        prior_z (float): Marginal distribution P(Z)
        alpha_empirical_min (float, optional): The minimal hard bound. Defaults to 0.1.
        alpha_empirical_max (float, optional): The maximal hard bound. Defaults to 10.0.

    Returns:
        Tuple (float, float):
            - alpha_min (float): the lower bound of the alpha value.
            - alpha_max (float): the upper bound of the alpha value.
    """
    alpha_min = max(alpha_empirical_min,
                    (prior_y + prior_z - 1) / (prior_z + 1e-8))
    if prior_z >= prior_y:
        alpha_max = alpha_empirical_max  # Boundless
    else:
        alpha_max = min(alpha_empirical_max,
                        (1 - prior_z) / (prior_y - prior_z))

    return alpha_min, alpha_max


def get_alpha(data: pd.DataFrame, attribute_col: str, label_col: str) -> List:
    """
    Calculate the alpha matrix for a given dataset based on attribute and label columns.

    Args:
        data (pd.DataFrame): Input dataframe
        attribute_col (str): The name of the column containing attribute values
        label_col (str): The name of the column containing label values

    Returns:
        list: A matrix (list of lists) where each element [i][j] represents the ratio
                of probability of label j given attribute i versus probability of label j
                given all other attributes
    """
    n_attribute = len(data[attribute_col].unique())
    n_label = len(data[label_col].unique())
    alpha_matrix = []
    for i in range(n_attribute):
        term = []
        for j in range(n_label):
            numerator = data[data[attribute_col] == i][label_col].apply(
                lambda x: 1 if x == j else 0).mean()
            denominator = data[data[attribute_col] != i][label_col].apply(
                lambda x: 1 if x == j else 0).mean()
            term.append(numerator/(denominator + 1e-8))
        alpha_matrix.append(term)
    return alpha_matrix


def get_alpha_binary(data: pd.DataFrame, attribute_col: str, label_col: str) -> float:
    """
    Calculate the alpha = P(Y=1|Z=1)/P(Y=1|Z=0) in the binary case.

    Args:
        data (pd.DataFrame): The input dataset containing the attribute and label columns
        attribute_col (str): The name of the column containing the binary attribute values
        label_col (str): The name of the column containing the binary label values

    Returns:
        float: P(Y=1|Z=1)/P(Y=1|Z=0) where Y is the label and Z is the attribute
    """
    return get_alpha(data, attribute_col, label_col)[1][1]


def alpha_to_joint_distribution(alpha: float,
                                prior_y: float,
                                prior_z: float) -> np.array:
    """
    Convert alpha value to joint distribution matrix.

    The alpha parameter is defined as alpha = P(Y=1|Z=0) / p(Y=1|Z=1).
    Given the marginal distributions prior_y = P(Y) and prior_z = P(z),
    compute the 2x2 joint distribution matrix P(Y,Z).

    Args:
        alpha (float): The ratio of conditional probabilities P(Y=1|Z=0) / P(Y=1|Z=1)
        prior_y (float): Marginal distribution P(Y)
        prior_z (float): Marginal probability P(Z)

    Returns:
        numpy.ndarray: 2x2 joint distribution matrix where rows represent Z values (0,1)
            and columns represent Y values (0,1)
    """
    if isinstance(alpha, float):
        p_z0_y1 = prior_y * (1-prior_z) / (1 - (1-alpha)*prior_z)
        p_z1_y1 = prior_y * prior_z * alpha / (1 - (1-alpha)*prior_z)
        p_z1_y0 = prior_z - p_z1_y1
        p_z0_y0 = 1 - p_z0_y1 - p_z1_y1 - p_z1_y0
        joint_distribution_matrix = np.array(
            [[p_z0_y0, p_z0_y1], [p_z1_y0, p_z1_y1]])
        return joint_distribution_matrix
    else:
        return NotImplementedError


def split(df: pd.DataFrame, p: Union[int, float] = 0.8, id_col: str = None, prioritize_id: List[int] = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split a DataFrame into training and testing sets.

    If id_col is None, splits the DataFrame randomly. If id_col is provided,
    ensures that all rows with the same ID are in the same set (either all in train
    or all in test) to avoid data leakage.

    Args:
        df (pd.DataFrame): The input DataFrame to split
        p (float or int): Proportion of samples to include in training set.
                            If p <= 1, it's treated as a proportion. If p > 1, 
                            it's treated as an absolute number of samples.
        id_col (str, optional): Column name to use for grouping samples.
                                    If provided, all rows with the same ID will
                                    be assigned to the same set.
        prioritize_id (List[int], optional): The list of the prioritized IDs. Samples with IDs in the list are priorized to be returned in train_df.

    Returns:
        tuple:(train_df, test_df) where: 
            - train_df (pd.Dataframe): Training dataframe
            - test_df (pd.Dataframe): Test dataframe

    Example:
        >>> train_df, test_df = self._train_test_split(df, p=0.8)
        >>> train_df, test_df = self._train_test_split(df, p=0.8, id_col='patient_id')

    Note:
        If id_col is provided, ID-awared sampling is conducted. Try max_trials times to get a subset with an exact length equals to the sample_size 
    """
    assert p >= 0
    sample_size = int(p * len(df)) if float(p) <= 1 else int(p)
    if id_col is None:
        df = df.sample(frac=1).reset_index(drop=True)
        train_df = df.iloc[:sample_size, :]
        test_df = df.iloc[sample_size:, :]
    else:
        # Group by ID and get sample size per ID
        id_counts = df[id_col].value_counts().reset_index()
        id_counts.columns = [id_col, 'count']

        max_trials = 10
        trials = 0
        # Try max_trials times to get a subset with an exact len = sample_size
        while trials < max_trials:
            # Shuffle the IDs
            shuffled_ids = id_counts.sample(frac=1).copy()

            if prioritize_id:
                shuffled_ids = shuffled_ids.sort_values(by=id_col, 
                        key=lambda x: x.isin(prioritize_id), 
                        ascending=False)
            
            # Compute cumulative sums
            shuffled_ids['cum_sum'] = shuffled_ids['count'].cumsum()
            train_count = shuffled_ids[shuffled_ids['cum_sum'] < sample_size]

            cumulative = train_count['cum_sum'].max()
            train_ids = train_count[id_col].to_list()

            # Try discarding the least samples
            remain_ids = shuffled_ids[~shuffled_ids[id_col].isin(
                train_ids)].copy()
            # Get the difference between id count and sample_size - cumulative
            remain_ids.loc[:, 'diff_to_the_last'] = remain_ids['count'] - \
                (sample_size - cumulative)
            # Get the one closest to 0
            remain_ids = remain_ids[remain_ids['diff_to_the_last'] >= 0].sort_values(
                by='diff_to_the_last', ascending=True)
            
            if remain_ids.empty:
                # This means all IDs are already in train_ids
                # or no ID satisfies the count >= gap condition.
                trials += 1
                continue

            last_id = remain_ids.iloc[0,
                                        remain_ids.columns.get_loc(id_col)]
            diff_to_the_last = remain_ids.iloc[0, remain_ids.columns.get_loc(
                "diff_to_the_last")]
            train_ids.append(last_id)

            if diff_to_the_last != 0:
                trials += 1
            else:
                break

        # Split and prune the DataFrame
        train_df = df[df[id_col].isin(train_ids)].copy()
        if diff_to_the_last > 0:
            last_id_indices = train_df[train_df[id_col] == last_id].index
            drop_indices = last_id_indices[:int(diff_to_the_last)]
            train_df = train_df.drop(drop_indices)
            logger.info(f"Discarding {len(drop_indices)} samples from ID {last_id}")
        test_df = df[~df[id_col].isin(train_df[id_col])].copy()
        # Sanity Check
        assert not train_df[id_col].isin(test_df[id_col]).any()
        assert len(train_df) == sample_size

    return train_df, test_df


def sampling(data: pd.DataFrame,
             n: int,
             joint_distribution: Union[List[float], np.array],
             attribute_col: str,
             label_col: str,
             id_col: str = None,
             enable_prioritize_id: bool = False,
             shuffle: bool = True) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Sample data according to the joint distribution of attributes and labels.

    Args:
        data (pd.DataFrame): The input DataFrame to split
        n (int): Total number of samples to return
        joint_distribution (Union[List[float], np.array]): Joint distribution of
            attributes and labels, where each element represents the proportion
            for a specific (attribute, label) combination
        attribute_col (str): The name of the column containing attribute values
        label_col (str): The name of the column containing label values
        id_col (str, optional): The name of the column containing id values
        enable_prioritize_id (bool): Whether limit the union size of ID
        shuffle (bool, optional): Whether to shuffle the resulting subset. Defaults to True

    Returns:
        Tuple(pd.DataFrame, pd.DataFrame): Subset of the input data following the specified joint distribution and the remain_df containing the disjoint set of the subset

    Note:
        If id_col is provided, ID-awared sampling is conducted and IDs in subset and remain_df are disjoint. Use a priortize_id list to maximize the ID overlap across subsets.
    """
    sample_matrix = scale_matrix_to_n(joint_distribution, n)
    prioritize_id = []
    subset = []
    for index, sample_size in np.ndenumerate(sample_matrix):
        attri, label = index
        sample_size = int(sample_size)
        d = data[(data[attribute_col] == attri)
                 & (data[label_col] == label)]
        # Not enough sample, return all
        if len(d) < sample_size:
            d_x_y = d
            logger.info(f"Warning: Not enough sanples based on the config. Expected %d but provided with %d" % (
                sample_size, len(d)))
        else:
            if enable_prioritize_id:
                d_x_y, remain_d_x_y = split(d, sample_size, id_col, prioritize_id)
                prioritize_id.extend(d_x_y[id_col].to_list())
                prioritize_id = list(set(prioritize_id))
            else:
                d_x_y, remain_d_x_y = split(d, sample_size, id_col)
        subset.append(d_x_y)
    subset = pd.concat(subset)
    # Shuffle
    if shuffle:
        subset = subset.sample(frac=1).reset_index(drop=True)

    remain_df = pd.concat([data, subset]).drop_duplicates(keep=False)
    if id_col:
        remain_df = remain_df[~remain_df[id_col].isin(subset[id_col])]
    return subset, remain_df


def create_id_grouped_count_matrix(df: pd.DataFrame, id_col: str, attr_col: str, label_col: str) -> Tuple[pd.DataFrame, List]:
    """
    Creates a count of (attribute, label) pairs per ID and pivots them 
    into columns based on their permutations.

    Args:
        df (pd.DataFrame): The input DataFrame to split
        n (int): Total number of samples to return
        id_col (str): The name of the column containing id values
        attribute_col (str): The name of the column containing attribute values
        label_col (str): The name of the column containing label values

    Returns:
        Tuple(pd.Dataframe, List[str]): A pivot dataframe with count of (attribute, label) pairs per ID and the count column names (attribute_label)
    """

    attr_list = df[attr_col].unique()
    label_list = df[label_col].unique()

    # Create a grouped count
    # This gives: ID | Attr | Label | Count
    counts = df.groupby([id_col, attr_col, label_col]
                        ).size().reset_index(name='count')

    # Pivot the data
    pivot_df = counts.pivot(index=id_col, columns=[
                            attr_col, label_col], values='count')

    # Flatten the MultiIndex columns (e.g., ('a', 'b') -> 'a_b')
    pivot_df.columns = [f"{attr}_{label}" for attr, label in pivot_df.columns]

    # Fill NaNs with 0 (a missing pair means a count of 0)
    pivot_df = pivot_df.fillna(0).reset_index()

    # Reindex to ensure ALL permutations exist, even if count is 0
    all_perms = [f"{a}_{l}" for a in attr_list for l in label_list]
    for col in all_perms:
        if col not in pivot_df.columns:
            pivot_df[col] = 0

    return pivot_df[[id_col] + all_perms], all_perms


def is_id_split_feasible(ratio: float, df: pd.DataFrame, id_col: str, count_cols: List[str], targets: List[List[int]]) -> bool:
    '''
    Check whether a pd.Dataframe can be split into two ID-independent subsets with a scaled target sample size

    Args:
        ratio (float): the scale ratio of the sample size
        df (pd.DataFrame): The input DataFrame to split
        id_col (str): The name of the column containing id values
        count_cols (str): The name of the column containing count values
        targets (List[List[int]]): Target sizes for subsets (n_subsets, n_attribute * n_labels)
    Returns
        bool: Whether a pd.Dataframe can be split into two ID-independent subsets with a scaled target sample size
    '''

    assert len(df[id_col].unique()) == len(df)

    targets = ratio * targets

    # Compute cumulative sums for all value columns
    cum_sums = df[count_cols].cumsum()

    if len(targets) > 1:
        for target in targets[:-1]:
            # Find the transition point for target i
            # Check where ALL columns in a row have reached or exceeded their target1 values
            target_reached_mask = (cum_sums >= target).all(axis=1)

            if not target_reached_mask.any():
                return False  # Target i was never fully met

            # Get the index of the first row that satisfies Target i
            idx_target_end = target_reached_mask.idxmax()

            # Get the cumulative totals at the exact moment Target i was completed
            totals = cum_sums.loc[idx_target_end]

            # Calculate Target i+1 values by subtracting Target i's closing totals
            # from the remaining rows in the cumulative sum
            cum_sums = cum_sums.loc[idx_target_end:] - totals

    target_reached_mask = (cum_sums >= targets[-1]).all(axis=1)
    return target_reached_mask.any()


def find_maximum_shrinkage_ratio(df: pd.DataFrame,
                                 id_col: str,
                                 value_cols: List[str],
                                 targets: List[List[int]],
                                 precision=0.01,
                                 upBound=1
                                 ) -> float:
    '''
    Binary search for the maximum ratio at which a dataframe can be split into two subsets that are independent on the ID column, 
    where each subset meets the specified target sizes. 
    Args:
        ratio (float): the scale ratio of the sample size
        df (pd.DataFrame): A pivot DataFrame with counts
        id_col (str): The name of the column containing id values
        count_cols (str): The name of the column containing count values
        targets (List[List[int]]): Target sizes for subsets (n_subsets, n_attribute * n_labels)                    
        precision (float, optional): The precision threshold for the binary search (default: 0.01)
        upBound (float, optional): The upper bound for the binary search (default: 1)
    Returns:
        float: The maximum feasible shrinkage ratio that allows for a valid ID-independent split
    '''

    low = 0
    high = upBound
    best_ratio = upBound

    # Binary search for the maximum ratio
    while (high - low) > precision:
        mid = (low + high) / 2
        if is_id_split_feasible(mid, df, id_col, value_cols, targets):
            best_ratio = mid
            low = mid
        else:
            high = mid

    # Safe deduction
    return best_ratio * 0.99


def load_HateSpeech_dynGen(
    file: str,
):
    """
    "Dynamically-Generated-Hate-Speech-Dataset/Dynamically Generated Hate Dataset v0.2.3.csv"

    Paper: Vidgen B, Thrush T, Waseem Z, Kiela D. ***Learning from the worst: Dynamically generated datasets to improve online hate detection.*** arXiv preprint arXiv:2012.15761. 2020 Dec 31.

    Source: https://github.com/bvidgen/Dynamically-Generated-Hate-Speech-Dataset
    """

    df_dynGen = pd.read_csv(
        file,
    )

    df_dynGen["annot_label"] = df_dynGen["label"].map({"hate": "hate", "nothate": "nothate"})
    df_dynGen["source"] = "dynGen"
    df_dynGen["label"] = df_dynGen["label"].map({"hate": 1, "nothate": 0})

    df_dynGen["ssid"] = ["dynGen_" + str(x) for x in np.arange(len(df_dynGen))]

    return df_dynGen


def load_HateSpeech_wsf(
    file: str,
    annotation_file: str,
):
    """
    file: "hateSpeech_Bulla2023/hate-speech-dataset/all_files/"
    annotation_file: "hateSpeech_Bulla2023/hate-speech-dataset/annotations_metadata.csv"

    Paper: De Gibert O, Perez N, García-Pablos A, Cuadros M. ***Hate speech dataset from a white supremacy forum.*** arXiv preprint arXiv:1809.04444. 2018 Sep 12.

    Source: https://github.com/Vicomtech/hate-speech-dataset
    """
    # (2)  wsf
    ls_allFiles = Path(file).glob("*.txt")

    ls_id = []
    ls_text = []

    for ifile in ls_allFiles:
        ls_id.append(ifile.name.split(".txt")[0])
        with open(ifile, "r") as f:
            ls_text.append(f.read())

    df_wsf_raw = pd.DataFrame({"file_id": ls_id, "text": ls_text})

    df_wsf_annotation = pd.read_csv(annotation_file)

    df_wsf = df_wsf_raw.merge(df_wsf_annotation, on="file_id", how="inner")

    df_wsf = df_wsf[df_wsf["label"].isin(["hate", "noHate"])].reset_index(drop=True)

    df_wsf["annot_label"] = df_wsf["label"]
    df_wsf["source"] = "wsf"
    df_wsf["label"] = df_wsf["label"].map({"hate": 1, "nothate": 0})

    df_wsf["ssid"] = ["wsf_" + str(x) for x in np.arange(len(df_wsf))]

    return df_wsf

def getEventTriggerStatusCode(event_line):
    _ = event_line.split("\t")[1].split(" ")

    ret = {}
    ret["Event"] = _[0].split(":")[0]

    for s in _:
        if s.startswith("Status"):
            ret["StatusCode"] = s.split(":")[1]
            break
        else:
            ret["StatusCode"] = ""

    return ret


def translateStatusCode(attribute, statusCode):

    for a in attribute:
        if a.split(" ")[1] == statusCode:
            codeName = a.split(" ")[-1]
            break
        else:
            codeName = ""

    return codeName


def findEventAttribute(annotation_text):
    _T = []
    _E = []
    _A = []

    events = ["Drug", "Alcohol", "Tobacco"]

    ret = {}

    for _ in annotation_text:
        if _.startswith("T"):
            _T.append(_.split("\t")[0])
        elif _.startswith("E"):
            _E.append(_)
        elif _.startswith("A"):
            _A.append(_)

    for e in events:
        ret[e] = []

        for _event_line in _E:
            etsc = getEventTriggerStatusCode(event_line=_event_line)
            if etsc["Event"] == e:
                status = translateStatusCode(
                    attribute=_A, statusCode=etsc["StatusCode"]
                )
                if status != "":
                    ret[e].append(status)

    return ret


def runEventRetriever(base_dir, file_group):
    ret = {}

    annotation_files = glob.glob(os.path.join(base_dir, file_group, "*.ann"))

    for _file in annotation_files:
        file_id = os.path.basename(_file.split(".")[0])

        with open(_file) as f:
            tmp = f.read().splitlines()

        ret[file_id] = findEventAttribute(annotation_text=tmp)

    return ret


def getBinaryLabel(pt_event_attribute):
    ret = {}
    for k, v in pt_event_attribute.items():
        _ret_event = {}
        for ek, ev in v.items():
            attributes = set(ev)
            if len(attributes) == 0:
                binarylabel = np.nan
            elif ("current" in attributes) or ("past" in attributes):
                binarylabel = True
            else:
                binarylabel = False

            _ret_event[ek] = binarylabel

        ret[k] = _ret_event

    return ret


def getPatientLabel(base_dir, file_group):
    events = ["Drug", "Alcohol", "Tobacco"]
    pt_event_attribute = runEventRetriever(base_dir=base_dir, file_group=file_group)
    pt_event_BLabel = getBinaryLabel(pt_event_attribute=pt_event_attribute)

    df = pd.DataFrame(pt_event_BLabel).T.reset_index().rename(columns={"index": "id"})

    df["SubstanceAgg"] = df[events].sum(axis=1).astype(bool)

    return df

def merge_text(texts, n_previous_context=3):
    ret = []

    for idx, text in enumerate(texts):
        _texts = texts[: (idx + 1)][(-1 * n_previous_context) :].tolist()
        _text = " ".join(_texts[:-1]) + "<SEP>" + _texts[-1]

        ret.append(_text)
    return ret

def load_SHAC(
    base_dir: str,
):
    '''
    base_dir: "SocialDeterminants_SHAC_n2c2_2022/n2c2_sdoh_challenge"
    '''
    # label reader
    ls_labels = []

    tmp = {}
    for c in itertools.product(["train", "dev", "test"], ["uw", "mimic"]):
        file_group = c[0] + "/" + c[1]

        _ = getPatientLabel(base_dir=base_dir, file_group=file_group)
        _["set"] = c[0]
        _["location"] = c[1]
        ls_labels.append(_)

    df_labels = pd.concat(ls_labels).reset_index(drop=True)

    # txt reader
    txt_files = []
    for _ in glob.glob(os.path.join(base_dir, "*/*/*.txt")):
        txt_files.append(_)

    list_txt = []
    for _file in txt_files:
        with open(_file) as f:
            list_txt.append(f.read().replace("\n", " "))

    df_txt = pd.DataFrame(
        {"id": [os.path.basename(i).split(".")[0] for i in txt_files], "text": list_txt}
    )

    # merge annotation and text
    df_all = df_labels.merge(df_txt, on="id", how="inner")

    return df_all

def preprocess_subpopbench_mimic_note(root):
    def bin_age(age):
        bins = [
            (18, 30),
            (30, 45),
            (45, 55),
            (55, 65),
            (65, 75),
            (75, 90),
        ]

        for c, i in enumerate(bins):
            if (i[0] <= age < i[1]) or (c == len(bins) - 1 and age == i[1]):
                return f'{i[0]}-{i[1]}'
    
    adm = pd.read_csv(root + 'ADMISSIONS.csv')
    pat = pd.read_csv(root + 'PATIENTS.csv')
    ie = pd.read_csv(root + 'ICUSTAYS.csv')
    ne = pd.read_csv(root + 'NOTEEVENTS.csv')

    adm.columns = [c.lower() for c in adm.columns]
    pat.columns = [c.lower() for c in pat.columns]
    ne.columns = [c.lower() for c in ne.columns]
    ie.columns = [c.lower() for c in ie.columns]

    # Demographics
    # 1. Joins (Inner Joins)
    # Joining icustays (ie), admissions (adm), and patients (pat)
    df = ie.merge(adm, on='hadm_id', suffixes=('', '_adm')) \
        .merge(pat, on='subject_id', suffixes=('', '_pat'))
    df.columns = [c.lower() for c in df.columns]
    # 2. Filtering
    # WHERE adm.has_chartevents_data = 1
    df = df[df['has_chartevents_data'] == 1].copy()
    # 3. Ensure datetime types for calculations
    date_cols = ['admittime', 'dischtime', 'dob', 'intime', 'outtime', 'deathtime']
    for col in date_cols:
        df[col] = pd.to_datetime(df[col])
    # 4. Length of Stay and Age Calculations
    # (Rounding to 4 decimal places as per SQL)
    df['los_hospital'] = (df['dischtime'].dt.date - df['admittime'].dt.date).apply(lambda x: x.days).astype(float)
    df['age'] = ((df['admittime'].dt.date - df['dob'].dt.date).apply(lambda x: x.days) / 365.0).round(4)
    df['los_icu'] = (df['outtime'] - df['intime']).dt.total_seconds() / 86400
    # 5. Mortality Flags (CASE WHEN statements)
    df['mort_hosp'] = ((df['deathtime'] >= df['admittime']) & (df['deathtime'] <= df['dischtime'])).astype(int)
    df['mort_icu'] = ((df['deathtime'] >= df['intime']) & (df['deathtime'] <= df['outtime'])).astype(int)
    df['mort_oneyr'] = ((df['deathtime'] >= df['admittime']) & 
                        (df['deathtime'] <= df['admittime'] + pd.Timedelta(days=365))).astype(int)
    # 6. Window Functions (DENSE_RANK)
    # hospstay_seq: Rank admissions per subject by admittime
    df['hospstay_seq'] = df.groupby('subject_id')['admittime'].rank(method='dense').astype(int)
    df['first_hosp_stay'] = (df['hospstay_seq'] == 1).astype(int)

    # icustay_seq: Rank ICU stays per admission by intime
    df['icustay_seq'] = df.groupby('hadm_id')['intime'].rank(method='dense').astype(int)
    df['first_icu_stay'] = (df['icustay_seq'] == 1).astype(int)
    # 7. Final Selection and Ordering
    cols_to_keep = [
        'subject_id', 'hadm_id', 'icustay_id', 'gender', 'admittime', 'dischtime', 
        'diagnosis', 'los_hospital', 'age', 'ethnicity', 'admission_type', 
        'insurance', 'mort_hosp', 'mort_icu', 'mort_oneyr', 'hospstay_seq', 
        'first_hosp_stay', 'intime', 'outtime', 'first_careunit', 'los_icu', 
        'icustay_seq', 'first_icu_stay'
    ]

    den = df[cols_to_keep].sort_values(['subject_id', 'admittime', 'intime'])
    # ---- drop patients with less than 48 hour
    den['los_icu_hr'] = (den.outtime - den.intime).dt.total_seconds() / 3600.0
    den = den[(den.los_icu_hr >= 48)]
    den = den[(den.age < 300)]
    den.drop('los_icu_hr', axis=1, inplace=True)

    # ---- clean up

    # micu --> medical 
    # csru --> cardiac surgery recovery unit 
    # sicu --> surgical icu 
    # tsicu --> Trauma Surgical Intensive Care Unit
    # NICU --> Neonatal 

    den['adult_icu'] = np.where(den['first_careunit'].isin(['PICU', 'NICU']), 0, 1)

    # no need to yell 
    den.ethnicity = den.ethnicity.str.lower()
    den.ethnicity.loc[(den.ethnicity.str.contains('^white'))] = 'white'
    den.ethnicity.loc[(den.ethnicity.str.contains('^black'))] = 'black'
    den.ethnicity.loc[~(den.ethnicity.str.contains('|'.join(['white', 'black'])))] = 'other'

    den.drop(['diagnosis', 'hospstay_seq', 'los_icu', 'icustay_seq', 'admittime', 'dischtime', 'los_hospital', 'intime',
            'outtime', 'first_careunit'], axis=1, inplace=True)

    den = den[(den['adult_icu'] == 1)].dropna()

    # Note
    # 1. Merge the two DataFrames (Left Join)
    df = pd.merge(ie, ne, on=['subject_id', 'hadm_id'], how='left')

    # 2. Apply the filtering conditions
    # Filter 1: Category is not 'Discharge summary'
    df = df[df['category'] != 'Discharge summary']

    # Filter 2: charttime is between intime and (intime + 48 hours)
    # Ensure columns are in datetime format first
    df['intime'] = pd.to_datetime(df['intime'])
    df['charttime'] = pd.to_datetime(df['charttime'])

    mask = (df['charttime'] >= df['intime']) & \
        (df['charttime'] <= df['intime'] + pd.Timedelta(hours=48))
    df = df[mask]

    # 3. Group by IDs and aggregate the text (string_agg)
    # We join the text snippets with a space
    df = df.groupby(['subject_id', 'hadm_id', 'icustay_id'])['text'] \
            .apply(lambda x: ' '.join(x.astype(str))) \
            .reset_index(name='chartext')

    # 4. Sort the final results
    notes48 = df.sort_values(['subject_id', 'hadm_id', 'icustay_id'])
    output_df = notes48.merge(den, on=['subject_id', 'hadm_id', 'icustay_id'], how='inner')
    output_df['age_group'] = output_df.age.apply(bin_age)
    output_df.to_csv(root + 'subpopbench_mimicnote.csv')
    return output_df

def load_civilcomments(root):
    """
    Loads the data and removes all examples where we don't have identity annotations.
    """
    df = pd.read_csv(os.path.join(root, 'all_data.csv'))
    df = df.loc[(df['identity_annotator_count'] > 0), :]
    df = df.reset_index(drop=True)
    return df

def augment_civilcomments(df):
    """
    Augment the dataframe with auxiliary attributes.
    First, we create aggregate attributes, like `LGBTQ` or `other_religions`.
    These are aggregated because there would otherwise not be enough examples to accurately
    estimate their accuracy.

    Next, for each category of demographics (e.g., race, gender), we construct an auxiliary
    attribute (e.g., `na_race`, `na_gender`) that is 1 if the comment has no identities related to
    that demographic, and is 0 otherwise.
    Note that we can't just create a single multi-valued attribute like `gender` because there's
    substantial overlap: for example, 4.6% of comments mention both male and female identities.
    """
    ORIG_ATTRS = [
        'male',
        'female',
        'transgender',
        'other_gender',
        'heterosexual',
        'homosexual_gay_or_lesbian',
        'bisexual',
        'other_sexual_orientation',
        'christian',
        'jewish',
        'muslim',
        'hindu',
        'buddhist',
        'atheist',
        'other_religion',
        'black',
        'white',
        'asian',
        'latino',
        'other_race_or_ethnicity',
        'physical_disability',
        'intellectual_or_learning_disability',
        'psychiatric_or_mental_illness',
        'other_disability',
    ]

    AGGREGATE_ATTRS = {
        'LGBTQ': [
            'homosexual_gay_or_lesbian',
            'bisexual',
            'other_sexual_orientation',
            'transgender',
            'other_gender'],
        'other_religions': [
            'jewish',
            'hindu',
            'buddhist',
            'atheist',
            'other_religion'
        ],
        'asian_latino_etc': [
            'asian',
            'latino',
            'other_race_or_ethnicity'
        ],
        'disability_any': [
            'physical_disability',
            'intellectual_or_learning_disability',
            'psychiatric_or_mental_illness',
            'other_disability',
        ],
        'identity_any': ORIG_ATTRS,
    }

    GROUP_ATTRS = {
        'gender': [
            'male',
            'female',
            'transgender',
            'other_gender',
        ],
        'orientation': [
            'heterosexual',
            'homosexual_gay_or_lesbian',
            'bisexual',
            'other_sexual_orientation',
        ],
        'religion': [
            'christian',
            'jewish',
            'muslim',
            'hindu',
            'buddhist',
            'atheist',
            'other_religion'
        ],
        'race': [
            'black',
            'white',
            'asian',
            'latino',
            'other_race_or_ethnicity'
        ],
        'disability': [
            'physical_disability',
            'intellectual_or_learning_disability',
            'psychiatric_or_mental_illness',
            'other_disability',
        ]
    }
    df = df.copy()
    for aggregate_attr in AGGREGATE_ATTRS:
        aggregate_mask = pd.Series([False] * len(df))
        for attr in AGGREGATE_ATTRS[aggregate_attr]:
            attr_mask = (df[attr] >= 0.5)
            aggregate_mask = aggregate_mask | attr_mask
        df[aggregate_attr] = 0
        df.loc[aggregate_mask, aggregate_attr] = 1

    attr_count = np.zeros(len(df))
    for attr in ORIG_ATTRS:
        attr_mask = (df[attr] >= 0.5)
        attr_count += attr_mask
    df['num_identities'] = attr_count
    df['more_than_one_identity'] = (attr_count > 1)

    for group in GROUP_ATTRS:
        print(f'## {group}')
        counts = {}
        na_mask = np.ones(len(df))
        for attr in GROUP_ATTRS[group]:
            attr_mask = (df[attr] >= 0.5)
            na_mask = na_mask & ~attr_mask
            counts[attr] = np.mean(attr_mask)
        counts['n/a'] = np.mean(na_mask)

        col_name = f'na_{group}'
        df[col_name] = 0
        df.loc[na_mask, col_name] = 1

        for k, v in counts.items():
            print(f'{k:40s}: {v:.4f}')
        print()
    return df


def load_augment_civilcomments(root):
    df = load_civilcomments(root)
    df = augment_civilcomments(df)
    df.to_csv(os.path.join(root, f'all_data_with_identities_wilds.csv'))
    return df