from typing import Dict, List, Optional, Tuple, Union
import logging
import pandas as pd
from sklearn.model_selection import train_test_split
import numpy as np
from pathlib import Path
from prettytable import PrettyTable
from dataclasses import dataclass

current_file = Path(__file__).resolve()
project_root = current_file.parent.parent.parent
data_dir = project_root / "data"


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-5s %(message)s",
    datefmt="%Y/%m/%d %H:%M:%S"
)
logger = logging.getLogger(__name__)

@dataclass
class SplitParameters:
    """Container for split configuration parameters"""
    train_pos_prob_z0: float
    train_pos_prob_z1: float
    test_pos_prob_z0: float
    test_pos_prob_z1: float
    mix_prob_z0: float
    mix_prob_z1: float
    alpha_train: float
    alpha_test: float
    marginal_y_prob: float
    marginal_z_prob: float


@dataclass
class SampleRequirements:
    """Container for sample size requirements"""
    train_total: int
    test_total: int
    z0_pos_train: int
    z0_neg_train: int
    z1_pos_train: int
    z1_neg_train: int
    z0_pos_test: int
    z0_neg_test: int
    z1_pos_test: int
    z1_neg_test: int
    parameters: SplitParameters



def calculate_split_parameters(
    train_pos_prob_z0: float,
    train_pos_prob_z1: float,
    mix_prob_z1: float,
    alpha_test: float
) -> SplitParameters:
    """Calculate dataset split parameters with probability constraints.
    
    Args:
        train_pos_prob_z0: P(Y=1|Z=0) in training set
        train_pos_prob_z1: P(Y=1|Z=1) in training set
        mix_prob_z1: P(Z=1) in both train/test sets
        alpha_test: Ratio P(Y=1|Z=1)/P(Y=1|Z=0) in test set
        
    Returns:
        SplitParameters: Structured split configuration
    """
    # check if probabilities are in [0,1] range
    for prob in [train_pos_prob_z0, train_pos_prob_z1, mix_prob_z1]:
        if not 0 <= prob <= 1:
            raise ValueError(f"Probability {prob} out of [0,1] range")
    # check if alpha_test is non-negative
    if alpha_test < 0:
        raise ValueError("alpha_test must be non-negative")

    mix_prob_z0 = 1 - mix_prob_z1
    marginal_y_prob = mix_prob_z0 * train_pos_prob_z0 + mix_prob_z1 * train_pos_prob_z1

    try:
        test_pos_prob_z0 = marginal_y_prob / (1 - (1 - alpha_test) * mix_prob_z1)
        test_pos_prob_z1 = alpha_test * test_pos_prob_z0
    except ZeroDivisionError as e:
        raise ValueError("Invalid parameter combination causing division by zero") from e

    return SplitParameters(
        train_pos_prob_z0=train_pos_prob_z0,
        train_pos_prob_z1=train_pos_prob_z1,
        test_pos_prob_z0=test_pos_prob_z0,
        test_pos_prob_z1=test_pos_prob_z1,
        mix_prob_z0=mix_prob_z0,
        mix_prob_z1=mix_prob_z1,
        alpha_train=train_pos_prob_z1 / train_pos_prob_z0,
        alpha_test=alpha_test,
        marginal_y_prob=marginal_y_prob,
        marginal_z_prob=mix_prob_z1,
    )



def calculate_sample_requirements(
    train_pos_prob_z0: float,
    train_pos_prob_z1: float,
    mix_prob_z1: float,
    alpha_test: float,
    train_test_ratio: int = 4,
    test_size: int = 100,
    min_samples: int = 10,
    verbose: bool = True
) -> Optional[SampleRequirements]:
    """Calculate required sample sizes for valid experimental setup."""
    params = calculate_split_parameters(
        train_pos_prob_z0,
        train_pos_prob_z1,
        mix_prob_z1,
        alpha_test
    )
    train_size = test_size * train_test_ratio
    z1_train = round(train_size * params.marginal_z_prob)
    z0_train = train_size - z1_train

    z1_test = round(test_size * params.marginal_z_prob)
    z0_test = test_size - z1_test

    z0_pos_train = round(z0_train * params.train_pos_prob_z0)
    z1_pos_train = round(z1_train * params.train_pos_prob_z1)
    z0_pos_test = round(z0_test * params.test_pos_prob_z0)
    z1_pos_test = round(z1_test * params.test_pos_prob_z1)
    # Calculate positive/negative counts for each group
    counts = {
        'z0_pos_train': z0_pos_train,
        'z0_neg_train': z0_train - z0_pos_train,
        'z1_pos_train': z1_pos_train,
        'z1_neg_train': z1_train - z1_pos_train,
        'z0_pos_test': z0_pos_test,
        'z0_neg_test': z0_test - z0_pos_test,
        'z1_pos_test': z1_pos_test,
        'z1_neg_test': z1_test - z1_pos_test,
    }

    if any(v < min_samples for v in counts.values()):
        if verbose:
            logger.warning(f"Insufficient samples: {', '.join(f'{k}={v}' for k,v in counts.items() if v < min_samples)}")
        return None

    return SampleRequirements(
        train_total=train_size,
        test_total=test_size,
        parameters=params,
        **counts
    )

def generate_experiment_configurations(
    train_pos_probs_z0: float,
    train_pos_probs_z1: float,
    alpha_tests: float,
    mix_probs_z1: float = 0.5,
    train_test_ratio: int = 4,
    test_size: int = 150,
    min_samples: int = 10
) -> List[SampleRequirements]:
    """Generate valid experimental configurations.
    
    Args:
        train_pos_probs_z0: P(Y=1|Z=0) in train (single or list)
        train_pos_probs_z1: P(Y=1|Z=1) in train (single or list)
        alpha_tests: Test set alpha ratios (single or list)
        mix_probs_z1: Mixing probabilities for Z=1 (default: 0.5)
        test_size: Base test set size
        min_samples: Minimum samples per group
        
    Returns:
        List of valid SampleRequirements configurations
    """
    
    config = calculate_sample_requirements(
        train_pos_prob_z0=train_pos_probs_z0,
        train_pos_prob_z1=train_pos_probs_z1,
        mix_prob_z1=mix_probs_z1,
        alpha_test=alpha_tests,
        train_test_ratio=train_test_ratio,  # Default ratio of train to test size
        test_size=test_size,
        min_samples=min_samples,
        verbose=True
    )
    if config:
        logger.info(f"Generated valid configuration: {config}")
    else:
        raise ValueError("No valid configurations found")
    return config


def id_aware_split(
        df: pd.DataFrame,
        n_train: int,
        n_test: int,
        sample: bool = True,
        seed: int = 2023,
        id_col: str = "id",
) -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame]]:
    """  
    Split DataFrame into train/test sets while maintaining ID integrity
    
    Args:
        df: Input DataFrame containing multiple instances per ID
        n_train: Target number of training instances
        n_test: Target number of test instances
        sample: Allow sampling with replacement if needed
        seed: Random seed for reproducibility
        id_col: Name of the ID column
        
    Returns:
        Tuple of (train_df, test_df) or (None, None) if invalid
    """
    if n_train + n_test == 0:
        return pd.DataFrame(), pd.DataFrame()

    if id_col not in df.columns:
        raise ValueError(f"ID column '{id_col}' not found in DataFrame")
    
    unique_ids = df[id_col].drop_duplicates().values
    n_target = n_train + n_test

    # edge case: single id
    if len(unique_ids) == 1:
        if sample:
            df_train, df_test = train_test_split(
                df, 
                train_size=n_train, 
                test_size=n_test, 
                random_state=seed,
                shuffle=True,
            )
        return df_train, df_test

    # case: number of ids > number of target samples
    # here we 
    # 1. split number of ids that are equal to the target number of samples (isolate train and test ids)
    # 2. include all the instances for each id
    # 3. we again sample from all the instances to get the ideal number
    if len(unique_ids) >= n_target:
        train_ids, test_ids = train_test_split(unique_ids,
                    train_size=n_train,
                    test_size=n_test,
                    shuffle = True, 
                    random_state=seed)

                # Get all instances for selected IDs
        df_train = df[df[id_col].isin(train_ids)]
        df_test = df[df[id_col].isin(test_ids)]

    # case number of ids < number of target samples
    # here we 
    # 1. split the ids proportionally to the target number of samples
    # 2. if the target number of samples is not reached, we sample with replacement
    else:
        # Split IDs proportionally
        train_ids, test_ids = train_test_split(
            unique_ids,
            test_size=n_test/(n_train + n_test),
            random_state=seed,
            shuffle=True
        )
        
        # Get base instances
        df_train = df[df[id_col].isin(train_ids)]
        df_test = df[df[id_col].isin(test_ids)]

    # resize to target sizes
    if sample and (len(df_train) != n_train or len(df_test) != n_test):
        # Sample to reach target sizes
        df_train = _sample_to_size(df_train, n_train, random_state=seed)
        df_test = _sample_to_size(df_test, n_test, random_state=seed)

    assert len(df_train) == n_train, f"Train size mismatch: {len(df_train)} != {n_train}"
    assert len(df_test) == n_test, f"Test size mismatch: {len(df_test)} != {n_test}"    
    
    return df_train, df_test
    
def calc_conditional_prob(df: pd.DataFrame, z_value: int, label_col='target', domain_col='confounder') -> float:
        """Calculate P(Y=1|Z=z)"""
        subset = df[df[domain_col] == z_value]
        return len(subset[subset[label_col] == 1]) / (len(subset) + 1e-9)

def _sample_to_size(
    df: pd.DataFrame,
    target_size: int,
    random_state: int
    ) -> pd.DataFrame:
    """Helper to sample DataFrame to exact size"""
    if len(df) == 0:
        return pd.DataFrame()
    
    if len(df) >= target_size:
        return df.sample(n=target_size, random_state=random_state, replace=False)
    
    # Sample with replacement if needed
    n_samples = target_size - len(df)
    extra = df.sample(n=n_samples, replace=True, random_state=random_state)
    return pd.concat([df, extra], ignore_index=False) 

def check_mutual_exclusive(train_df: pd.DataFrame, test_df: pd.DataFrame, id_col: str = "id") -> None:
    """Check if IDs are mutually exclusive in train and test sets"""
    if not set(train_df[id_col]).isdisjoint(test_df[id_col]) and (len(set(train_df[id_col]))!=1 or len(set(test_df[id_col]))!=1):
        raise ValueError("Train and test sets are not mutually exclusive")






def create_joint_split(
    z0_df: pd.DataFrame,
    z1_df: pd.DataFrame,
    target_col: str,
    setting: Dict[str, int],
    sample: bool = True,
    seed: int = 2023
) -> Dict[str, pd.DataFrame]:
    """Create stratified mixture dataset from two sources with ID-aware splitting.
    
    Args:
        z0_df: Data from source Z=0
        z1_df: Data from source Z=1
        target_col: Name of target column
        settings: Dictionary containing split sizes
        sample: Allow sampling with replacement
        seed: Random seed
        
    Returns:
        Dictionary with 'train' and 'test' DataFrames
    """
    np.random.seed(seed)

    # pd.util.hash_pandas_object = pd.util.hash_pandas_object  # Fix for pandas 2.0+
    def process_group(df_group: pd.DataFrame, prefix: str, id_col: str='id') -> Tuple[pd.DataFrame, pd.DataFrame]:
        pos_df = df_group[df_group[target_col] == 1]
        neg_df = df_group[df_group[target_col] == 0]
        pos_train, pos_test = id_aware_split(
            pos_df, 
            n_train = getattr(setting, f'{prefix}_pos_train'),
            n_test  = getattr(setting, f'{prefix}_pos_test'),
            sample=sample,
            seed=seed,
            id_col=id_col
        )
        
        neg_train, neg_test = id_aware_split(
            neg_df,
            n_train = getattr(setting, f'{prefix}_neg_train'),
            n_test  = getattr(setting, f'{prefix}_neg_test'),
            sample=sample,
            seed=seed
        )
             # check if id are mutually exclusive in train and test
        check_mutual_exclusive(pos_train, pos_test)
        check_mutual_exclusive(neg_train, neg_test)
        
        return (
            pd.concat([pos_train, neg_train]),
            pd.concat([pos_test, neg_test])
        )

    z0_train, z0_test = process_group(z0_df, 'z0')
    z1_train, z1_test = process_group(z1_df, 'z1')
 
    return {
        'train': pd.concat([z0_train, z1_train]).sample(frac=1, random_state=seed),
        'test': pd.concat([z0_test, z1_test]).sample(frac=1, random_state=seed),
        'settings': setting
    }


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
