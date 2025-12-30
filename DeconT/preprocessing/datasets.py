import numpy as np
import pandas as pd
from typing import Union, List, Tuple
from DeconT.preprocessing.process_data import load_SHAC, load_HateSpeech_dynGen, load_HateSpeech_wsf, load_cd, load_data
from DeconT.preprocessing.utils import print_pretty_table
import random
import json
import logging
import os

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-5s %(message)s",
    datefmt="%Y/%m/%d %H:%M:%S"
)
logger = logging.getLogger(__name__)

DATASETS = [
    "SHAC"
    "HateSpeech"
    "Amazon_Reviews_2018"
    "CivilComments"
]


class ProvenanceShiftDataset:
    def __init__(self,
                 root):
        super().__init__()
        self.alpha_empirical_max = 10
        self.alpha_empirical_min = 0.1
        self.data = self._process(root)

    def _get_attribute_label_cnt(self, 
                                 data: pd.DataFrame, 
                                 attribute_col: str, 
                                 label_col: str) -> np.array:
        """
        Calculate the count of each attribute-label combination in the dataset.

        Return a 2D array where each cell [i, j] represents the count of 
        samples where the attribute value equals i and the label value equals j.

        Args:
            data (pd.DataFrame): The input DataFrame to split
            attribute_col (str): The name of the column containing attribute values
            label_col (str): The name of the column containing label values

        Returns:
            np.array: A 2D array of shape (n_attribute, n_label) where each element 
                represents the count of samples for a specific attribute-label combination
        """
        attribute_label_cnt = np.zeros((self.n_attribute, self.n_label))
        for attribute in sorted(data[attribute_col].unique()):
            for label in sorted(data[label_col].unique()):
                attribute_label_cnt[attribute][label] = len(
                    data[(data[attribute_col] == attribute) & (data[label_col] == label)])
        return attribute_label_cnt

    def _alpha_to_joint_distribution(self, 
                                     alpha: Union[float, List[float]], 
                                     prior_y: float, 
                                     prior_z: float) -> np.array:
        """
        Convert alpha value to joint distribution matrix.

        The alpha parameter is defined as alpha = P(Y=1|Z=0) / p(Y=1|Z=1).
        Given the marginal distributions prior_y = P(Y) and prior_z = P(z),
        Compute the 2x2 joint distribution matrix P(Y,Z).

        Args:
            alpha (float or List[float]) The ratio of conditional probabilities P(Y=1|Z=0) / P(Y=1|Z=1)
            prior_y (float): Marginal distribution P(Y)
            prior_z (float): Marginal probability P(Z)

        Returns: joint_distribution_matrix (numpy.ndarray):
            2x2 joint distribution matrix where rows represent Z values (0,1)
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

    def _train_test_split(self, df, p=0.8, id_column=None) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Split a DataFrame into training and testing sets.

        If id_column is None, splits the DataFrame randomly. If id_column is provided,
        ensures that all rows with the same ID are in the same set (either all in train
        or all in test) to avoid data leakage.

        Args:
            df (pandas.DataFrame): The input DataFrame to split
            p (float or int): Proportion of samples to include in training set.
                             If p <= 1, it's treated as a proportion. If p > 1, 
                             it's treated as an absolute number of samples.
            id_column (str, optional): Column name to use for grouping samples.
                                      If provided, all rows with the same ID will
                                      be assigned to the same set.

        Returns:
            tuple: A tuple containing (train_df, test_df) - the training and testing DataFrames

        Example:
            >>> train_df, test_df = self._train_test_split(df, p=0.8)
            >>> train_df, test_df = self._train_test_split(df, p=0.8, id_column='patient_id')
        """
        assert p >= 0
        sample_size = int(p * len(df)) if float(p) <= 1 else int(p)
        if id_column is None:
            df = df.sample(frac=1).reset_index(drop=True)
            df["set"] = "test"
            df.iloc[:sample_size, df.columns.get_loc("set")] = "train"
            train_df = df[df["set"] == "train"]
            test_df = df[df["set"] == "test"]
        else:
            # Group by ID and get sample size per ID
            id_counts = df[id_column].value_counts().reset_index()
            id_counts.columns = [id_column, 'count']

            # Shuffle the IDs
            shuffled_ids = id_counts.sample(frac=1)

            # Assign IDs to train until p proportion of total samples is reached
            train_ids = []
            cumulative = 0

            for _, row in shuffled_ids.iterrows():
                if cumulative + row['count'] <= sample_size:
                    train_ids.append(row[id_column])
                    cumulative += row['count']
                else:
                    train_ids.append(row[id_column]) # edge case
                    break

            # Split and prune the DataFrame
            train_df = df[df[id_column].isin(train_ids)].iloc[:sample_size, :].copy()
            test_df = df[~df[id_column].isin(train_ids)].copy()

        return train_df, test_df

    def _split(self,
               data: pd.DataFrame,
               n: int, 
               joint_distribution: Union[List[float], np.array],
               attribute_col: str,
               label_col: str,
               replace: bool = False,
               shuffle: bool = True) -> pd.DataFrame:
        """
        Split data according to joint distribution of attributes and labels.

        Sample the input DataFrame based on a specified joint distribution of attributes and labels. 
        It ensures that the total number of samples matches the requested count 'n' while respecting the proportions
        defined in the joint distribution.

        Args:
            data (pd.DataFrame): The input DataFrame to split
            n (int): Total number of samples to return
            joint_distribution (Union[List[float], np.array]): Joint distribution of
                attributes and labels, where each element represents the proportion
                for a specific (attribute, label) combination
            attribute_col (str): The name of the column containing attribute values
            label_col (str): The name of the column containing label values
            replace (bool, optional): Whether to sample with replacement. Defaults to False
            shuffle (bool, optional): Whether to shuffle the resulting subset. Defaults to True

        Returns:
            pd.DataFrame: Subset of the input data following the specified joint distribution
        """
        sample_matrix = n * joint_distribution
        subset = []
        cnt = 0
        last_subset = False
        for index, sample_size in np.ndenumerate(sample_matrix):
            attri, label = index
            sample_size = int(sample_size)
            if sample_size + cnt >= n:
                sample_size = n - cnt
                last_subset = True
            if sample_size <= 0:
                continue
            d = data[(data[attribute_col] == attri)
                     & (data[label_col] == label)]
            # Not enough sample, return all
            if len(d) < sample_size:
                d_x_y = d
                logger.info(f"Warning: Not enough sanples based on the config. Expected %d but provided with %d" % (sample_size, len(d)))
            else:
                if not last_subset and len(d) > sample_size:
                    sample_size += 1
                d_x_y = data[(data[attribute_col] == attri) & (
                    data[label_col] == label)].sample(sample_size, replace=replace)
            subset.append(d_x_y)
            cnt += sample_size
        subset = pd.concat(subset)
        # Shuffle
        if shuffle:
            subset = subset.sample(frac=1).reset_index(drop=True)
        return subset

    def _get_maximum_sample_size(self, 
                                 distribution_matrixes: List, 
                                 data: pd.DataFrame, 
                                 attribute_col: str, 
                                 label_col: str) -> int:
        """
        Calculate the maximum sample size based on joint distributions of attribute-label.

        Args:
            distribution_matrixes (List): A list of joint distribution matrices that define
                the expected proportions for each attribute-label combination.
            data (pd.DataFrame): The input dataset containing the samples.
            attribute_col (str): The name of the column containing attribute values
            label_col (str): The name of the column containing label values

        Returns:
            int: The maximum sample size that satisfies all distribution constraints.
                This represents the minimum number of samples possible across all
                distribution matrix constraints.
        """
        maximum_sample_size = len(data)
        attribute_label_cnt = self._get_attribute_label_cnt(
            data, attribute_col, label_col)
        attribute_label_cnt = attribute_label_cnt.ravel()
        for distribution_matrix in distribution_matrixes:
            distribution_matrix = distribution_matrix.ravel()
            sample_size_alpha = np.min([int(attribute_label_cnt[i] / max(
                distribution_matrix[i], 1e-5)) for i in range(len(distribution_matrix))])
            if sample_size_alpha < maximum_sample_size:
                maximum_sample_size = sample_size_alpha
        return maximum_sample_size

    def _split_alpha_binary(self, 
                            data: pd.DataFrame, 
                            n: int, 
                            alphas: Union[List[float], int, float], 
                            prior_y: float, 
                            prior_z: float, 
                            attribute_col: str, 
                            label_col: str, 
                            inplace=True, 
                            replace=False) -> List:
        """
        Split data into subsets based on alpha values in binary cases.

        Args:
            data (pd.DataFrame): Input dataframe to be split
            n (int): Number of samples to include in each subset
            alphas (Union[List[float], int, float]): Alpha value(s) representing the ratio 
                P(Y=1|Z=1)/P(Y=1|Z=0). Can be a single value or list of values.
            prior_y (float): Marginal distribution P(Y)
            prior_z (float): Marginal distribution P(Z)
            attribute_col (str): The name of the column containing attribute values
            label_col (str): The name of the column containing label values
            inplace (bool, optional): If True, removes selected samples from original data. 
                Defaults to True.
            replace (bool, optional): If True, allows sampling with replacement. 
                Defaults to False.

        Returns:
            List: List of data subsets. Returns single subset if only one alpha value provided,
                  otherwise returns list of subsets corresponding to each alpha value.
        """
        subsets = []
        if isinstance(alphas, float) or isinstance(alphas, int):
            alphas = [alphas]
        for alpha in alphas:
            joint_distribution = self._alpha_to_joint_distribution(
                alpha, prior_y, prior_z)
            subset = self._split(data, n, joint_distribution,
                                 attribute_col, label_col, replace=replace)
            # Replace
            if inplace:
                data = pd.concat([data, subset]).drop_duplicates(keep=False)
            subsets.append(subset)
        return subsets[0] if len(subsets) == 1 else subsets

    def _get_alpha_binary(self, data: pd.DataFrame, attribute_col: str, label_col: str) -> List:
        """
        Calculate the alpha = P(Y=1|Z=1)/P(Y=1|Z=0) in the binary case.

        Args:
            data (pd.DataFrame): The input dataset containing the attribute and label columns
            attribute_col (str): The name of the column containing the binary attribute values
            label_col (str): The name of the column containing the binary label values

        Returns:
            float: A single float value representing the ratio 
                  P(Y=1|Z=1)/P(Y=1|Z=0) where Y is the label and Z is the attribute
        """
        return [self._get_alpha(data, attribute_col, label_col)[1][1]]

    def _get_alpha(self, data: pd.DataFrame, attribute_col: str, label_col: str) -> List:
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

    def _get_alpha_boundary(self, prior_y: float, prior_z: float) -> Tuple[float, float]:
        """
        Caculate the alpha boundary given the marginal distribution P(Y) and P(Z)

        Args:
            prior_y (float): Marginal distribution P(Y)
            prior_z (float): Marginal distribution P(Z)

        Returns:
            alpha_min (float): The minimum allowable alpha value, constrained by
                  empirical minimum and a calculated lower bound
            alpha_max (float): The maximum allowable alpha value, determined by
                  empirical maximum when prior_z >= prior_y, otherwise calculated
                  from the relationship between prior_y and prior_z
        """
        alpha_min = max(self.alpha_empirical_min,
                        (prior_y + prior_z - 1) / (prior_z + 1e-8))
        if prior_z >= prior_y:
            alpha_max = self.alpha_empirical_max
        else:
            alpha_max = (1 - prior_z) / (prior_y - prior_z)
        return alpha_min, alpha_max

    def _get_maximum_sample_size_alpha(self, 
                                       alphas: Union[List, int, float], 
                                       data: pd.DataFrame, 
                                       attribute_col: str, 
                                       label_col: str, 
                                       prior_y: float, 
                                       prior_z: float) -> int:
        """
        Calculate the maximum sample size for given alpha values using joint distribution.

        First compute the maximum sample size required for the given alpha values
        by converting each alpha to a joint distribution and then determining the
        maximum sample size needed based on the provided data and columns.

        Args:
            alphas: A single alpha value or list of alpha values to process
            data (pd.DataFrame): Input dataframe
            attribute_col (str): The name of the column containing attribute values
            label_col (str): The name of the column containing label values
            prior_y (float): Marginal distribution P(Y)
            prior_z (float): Marginal distribution P(Z)

        Returns:
            The maximum sample size calculated for the given alpha values

        Note:
            If a single alpha value is provided, it will be converted to a list
            before processing. Each alpha value is converted to a joint distribution
            using the _alpha_to_joint_distribution method.
        """
        distribution_matrixes = []
        if isinstance(alphas, int) or isinstance(alphas, float):
            alphas = [alphas]
        for alpha in alphas:
            distribution_matrix = self._alpha_to_joint_distribution(
                alpha, prior_y, prior_z)
            distribution_matrix = distribution_matrix.ravel()
            distribution_matrixes.append(distribution_matrix)
        return self._get_maximum_sample_size(distribution_matrixes, data, attribute_col, label_col)

    def alpha_split(self,
                    train_size: Union[int, float] = 0.7,
                    validation_size: Union[int, float] = 0.1,
                    test_size: Union[int, float] = 0.2,
                    n_test_env: int = None,
                    alpha_train: float = None,
                    alpha_test: List = None,
                    py: float = None,
                    pz: float = None,
                    random_state: int = 42,
                    verbose: bool = True
                    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Split the dataset into training, validation, and test sets.
        If sampling parameters given, perform alpha-split for training and 
        testing data with specified alpha values.

        Args:
            train_size (Union[int, float], optional): Size of training set. If None,
                uses maximum possible sample size
            validation_size (Union[int, float]): Size of validation set (default: 0.1)
            test_size (Union[int, float]): Size of test set (default: 0.2)
            random_state (int): Random seed for reproducibility (default: 42)
            verbose (bool): If True, prints dataset characteristics and tables

            n_test_env (int): Number of test environments (alpha values) to generate
            alpha_train (float, optional): A sampling parameter to determine the
                alpha value for training set. If None, uses the native training distribution
            alpha_test (List, optional): List of alpha values for test sets. If None,
                generates alpha values logarithmically spaced between boundary values
            py (float): A sampling parameter to determine the marginal distribution P(Y).
            pz (float): A sampling parameter to determine the marginal distribution P(Z)

        Returns:
            tuple: (train_df, val_df, test_dict) where:
                - train_df: Training dataframe
                - val_df: Validation dataframe
                - test_dict: Dictionary mapping alpha values to test dataframes
        
        Note:
            If none of the sampling args (n_test_env, alpha_train, alpha_test, prior_y, 
            prior_z) provided, return without sampling the dataframe. 
        """
        random.seed(random_state)
        np.random.seed(random_state)
        id_column = getattr(self, "id_column", None)
        attribute_col = self.attribute_col
        label_col = self.label_col
        train_size = int(
                len(self.data) * train_size) if float(train_size) < 1 else train_size
        validation_size = int(
            len(self.data) * validation_size) if float(validation_size) < 1 else validation_size
        test_size = int(
                len(self.data) * test_size) if float(test_size) < 1 else test_size
        self.n_attribute = len(self.data[attribute_col].unique())
        self.n_label = len(self.data[label_col].unique())


        # w/o Sampling
        if not n_test_env and not alpha_train and not alpha_test and not py and not pz:
            shrink_ratio = len(self.data) / (train_size + validation_size + test_size)
            if shrink_ratio < 1:
                logger.info(f"Shinkage Ratio to the Original Dataset %.2f" % shrink_ratio)
                train_size = int(train_size * shrink_ratio)
                validation_size = int(validation_size * shrink_ratio)
                test_size = int(test_size * shrink_ratio)
            logger.info(f"Train: %d | Validation: %d | Test | %d" % (train_size, validation_size, test_size))
            # Train-test split
            train_df, remain_df = self._train_test_split(
                self.data, train_size, id_column)
            val_df, remain_df = self._train_test_split(
                remain_df, validation_size, id_column)
            test_df, _ = self._train_test_split(
                remain_df, test_size, id_column)
            if verbose:
                print_pretty_table(train_df, test_df, val_df,
                                self.label_col, self.attribute_col)
            return train_df, val_df, test_df
        # w/ Sampling
        # Default sampling value initialization
        if n_test_env is None:
            n_test_env = 10
            logger.info(f"Default number of test distributions: %d" % n_test_env)
        if py is None:
            py = self.data[label_col].mean()
            logger.info(f"Using the Native P(Y) %.2f" % py)
        if pz is None:
            pz = self.data[attribute_col].mean()
            logger.info(f"Using the Native P(Y) %.2f" % pz)
        if alpha_train is None:
            # Use the alpha in the dataset
            alpha_train = self._get_alpha_binary(
                self.data, attribute_col, label_col)[0]
            logger.info("Using the Native Alpha Value %.2f" % alpha_train)
        if alpha_test is None:
            alpha_min, alpha_max = self._get_alpha_boundary(py, pz)
            alpha_test_log = np.linspace(np.log10(alpha_min), np.log10(
                alpha_max), num=n_test_env, endpoint=True)
            alpha_test = np.array([10**x for x in alpha_test_log])
        
        self.py = py
        self.pz = pz
        self.alpha_train = alpha_train
        self.alpha_test = alpha_test
        
        # Get the joint distributions of 
        train_joint_distributions = self._alpha_to_joint_distribution(alpha_train, py, pz)
        test_joint_distributions =  np.array([self._alpha_to_joint_distribution(alpha, py, pz) for alpha in alpha_test])
        # Flat the 2D joint distributions
        test_joint_distributions = test_joint_distributions.reshape(len(test_joint_distributions), -1)
        # Use a shared subset to create the test subsets
        # The minimun size of the suset = n_ij / max([p_ij for p_ij in p for p in joint_distribution ])
        # Get the nomalized maximum of P(Y, Z)
        test_joint_distributions = test_joint_distributions.max(axis=0)
        test_joint_distributions = test_joint_distributions / test_joint_distributions.sum()
        test_joint_distributions = test_joint_distributions.reshape(train_joint_distributions.shape)

        # Get the weighted joint distribution with the train split
        weighted_joint_distribution = train_joint_distributions * (train_size + validation_size) + test_joint_distributions * test_size
        weighted_joint_distribution = weighted_joint_distribution / weighted_joint_distribution.sum()
        
        # Get the maximun sample size based on the weighted joint distribution
        max_sample_size = self._get_maximum_sample_size(weighted_joint_distribution, self.data, self.attribute_col, self.label_col)
        logger.info(f"Maximun Dataset Size = %d after Sampling Based on the Sampling Configuation" % max_sample_size)
        
        # Get the train-val-test sample size
        shrink_ratio = max_sample_size / (train_size + validation_size + test_size)
        if shrink_ratio < 1:
            logger.info(f"Shinkage Ratio to the Original Dataset %.2f" % shrink_ratio)
            train_size = int(train_size * shrink_ratio)
            validation_size = int(validation_size * shrink_ratio)
            test_size = int(test_size * shrink_ratio)
        logger.info(f"Train: %d | Validation: %d | Test | %d" % (train_size, validation_size, test_size))

        # Split
        df = self.data.copy()
        train_df = self._split_alpha_binary(
                df, train_size, alpha_train, py, pz, attribute_col, label_col, inplace=False)
        df = pd.concat([df, train_df]).drop_duplicates(keep=False)
        val_df = self._split_alpha_binary(
            df, validation_size, alpha_train, py, pz, attribute_col, label_col, inplace=False)
        df = pd.concat([df, train_df]).drop_duplicates(keep=False)
        test_split = self._split_alpha_binary(
            df, test_size, alpha_test, py, pz, attribute_col, label_col, inplace=False)
        test_dict = {f"alpha=%.2f" % round(
            alpha, 2): df for alpha, df in zip(self.alpha_test, test_split)}

        # V2: Conduct a priority-based sampling
        # df = self.data.copy()
        # print(len(df))
        # # Meet the need of the test set
        # if prioritize_test:
        #     max_test_sample = self._get_maximum_sample_size_alpha(
        #         alpha_test, df, attribute_col, label_col, py, pz)
        #     self.n_test_sample = max_test_sample if test_size > max_test_sample else test_size
        #     test_split = self._split_alpha_binary(
        #         df, self.n_test_sample, alpha_test, py, pz, attribute_col, label_col, inplace=False)
        #     test_split_concat = pd.concat([subset for subset in test_split])
        #     df = pd.concat([df, test_split_concat]).drop_duplicates(keep=False)
        #     print(len(df))
            
        #     max_train_sample = self._get_maximum_sample_size_alpha(
        #         alpha_train, df, attribute_col, label_col, py, pz)  
        #     self.n_train_sample = max_train_sample if train_size + validation_size > max_train_sample else train_size + validation_size
        #     train_split = self._split_alpha_binary(
        #         df, self.n_train_sample, alpha_train, py, pz, attribute_col, label_col, inplace=False)
        #     train_df, val_df = self._train_test_split(
        #         train_split, validation_size, id_column)
        # else:
        #     max_train_sample = self._get_maximum_sample_size_alpha(
        #         alpha_train, df, attribute_col, label_col, py, pz)  
        #     self.n_train_sample = max_train_sample if train_size + validation_size > max_train_sample else train_size + validation_size
        #     train_split = self._split_alpha_binary(
        #         df, self.n_train_sample, alpha_train, py, pz, attribute_col, label_col, inplace=False)
        #     train_df, val_df = self._train_test_split(
        #         train_split, validation_size, id_column)
        #     df = pd.concat([df, train_split]).drop_duplicates(keep=False)
        #     print(len(df))
        #     max_test_sample = self._get_maximum_sample_size_alpha(
        #         alpha_test, df, attribute_col, label_col, py, pz)
        #     print(max_test_sample)
        #     self.n_test_sample = max_test_sample if test_size > max_test_sample else test_size
        #     test_split = self._split_alpha_binary(
        #         df, self.n_test_sample, alpha_test, py, pz, attribute_col, label_col, inplace=False)
        # test_dict = {f"alpha=%.2f" % round(
        #     alpha, 2): df for alpha, df in zip(self.alpha_test, test_split)}
        
        # max_train_sample = self._get_maximum_sample_size_alpha(
        #     alpha_train, train_df, attribute_col, label_col, py, pz)  
        # self.n_train_sample = max_train_sample if train_size > max_train_sample else train_size
        # max_test_sample = self._get_maximum_sample_size_alpha(
        #     alpha_test, test_df, attribute_col, label_col, py, pz)
        # self.n_test_sample = max_test_sample if test_size > max_test_sample else test_size


        # V3: Train-test native Sampling
        # logger.info(f"Subsampling the TrainingSet {len(train_df)} Training Samples")
        # logger.info(f"Train Alpha: {alpha_train}")
        # logger.info(
        #     f"Maximun Train Subsampling Size={max_train_sample} from {len(train_df)} Training Samples")
        # train_split = self._split_alpha_binary(
        #     train_df, self.n_train_sample, alpha_train, py, pz, attribute_col, label_col, inplace=False)

        # # validation_size based on the full set
        # train_df, val_df = self._train_test_split(
        #     train_split, validation_size, id_column)

        # logger.info(f"Subsampling TestSets from {len(test_df)} Samples")
        # logger.info(f"Test Alphas: {[round(alpha, 2) for alpha in alpha_test]}")
        # logger.info(
        #     f"Maximun Test Subsampling Size={max_test_sample} from {len(test_df)} Testing Samples")
        # test_split = self._split_alpha_binary(
        #     test_df, self.n_test_sample, alpha_test, py, pz, attribute_col, label_col, inplace=False)

        # train_df.reset_index(inplace=True)
        # val_df.reset_index(inplace=True)
        # test_dict = {f"alpha=%.2f" % round(
        #     alpha, 2): df for alpha, df in zip(self.alpha_test, test_split)}
        # logger.info("Dataset Characteristics: ")
        # logger.info(f"# Train: {len(train_df)}")
        # logger.info(f"# Val: {len(val_df)}")
        # logger.info(f"# Test: {self.n_test_sample}")

        if verbose:
            print_pretty_table(train_df, test_split, val_df,
                               self.label_col, self.attribute_col)
        return train_df, val_df, test_dict

    def _process(self):
        '''Define train_df, test_df, text_col, attribute_col, label_col, and id_col'''
        return NotImplementedError


class SHAC(ProvenanceShiftDataset):
    def __init__(self, root):
        self.root = root
        self.num_classes = 2
        super().__init__(root)
        if root is None:
            raise ValueError('Data directory not specified!')

    def _process(self, root):
        # Define train_df, test_df, text_col, attribute_col, and label_col
        self.text_col = 'text'
        self.attribute_col = 'location'
        self.label_col = 'Drug'
        shac = load_SHAC(base_dir=root)
        shac = shac[['text', 'location', 'Drug']].fillna(False)
        shac.location = shac.location.apply(lambda x: 0 if x == 'uw' else 1)
        shac.Drug = shac.Drug.astype(int)
        return shac


class SHAC_test(ProvenanceShiftDataset):
    def __init__(self, root):
        self.root = root
        self.num_classes = 2
        super().__init__(root)

    def _process(self, root):
        # Define train_df, test_df, text_col, attribute_col, and label_col
        self.text_col = 'text'
        self.attribute_col = 'location'
        self.label_col = 'label'
        (df_1, df_2), _, _ = load_data("shac")
        return pd.concat([df_1, df_2])


class HateSpeech(ProvenanceShiftDataset):
    def __init__(self, root):
        self.num_classes = 2
        super().__init__(root)

    def _load_process_hatespeech(self, root):
        # root = "/edata/tanys/hatespeech_decon"
        df_dynGen = load_HateSpeech_dynGen(
            file=os.path.join(root, "Dynamically Generated Hate Dataset v0.2.3.csv"),
        )

        df_wsf = load_HateSpeech_wsf(
            file=os.path.join(root, "hate-speech-dataset", "all_files"),
            annotation_file=os.path.join(root, "hate-speech-dataset", "annotations_metadata.csv"),
        )
        df_dynGen['domain'] = 0
        df_wsf['domain'] = 1
        df = pd.concat([df_dynGen[['text', 'label', 'domain']],
                       df_wsf[['text', 'label', 'domain']]])
        df['label'] = df['label'].apply(lambda x: 1 if x == 'hate' else 0)
        df = df.dropna()
        return df

    def _process(self, root):
        self.text_col = 'text'
        self.attribute_col = 'domain'
        self.label_col = 'label'
        df = self._load_process_hatespeech(root)
        return df


class Amazon_Reviews_2018(ProvenanceShiftDataset):
    '''
    Amazon Reviews Data(2018, https://nijianmo.github.io/amazon/index.html)
    Following Veitch et al. https://arxiv.org/abs/2106.00545 to Introduce Spurious Corelations
    A 30M Dataset after Processing
    '''

    def __init__(self, root):
        self.num_classes = 2
        super().__init__(root)

    def _load_process(self, root):
        # review df
        cols = {'asin', 'reviewText', 'overall'}

        rows = []
        with open(os.path.join(root, "Clothing_Shoes_and_Jewelry.json")) as f:
            for line in f:
                obj = json.loads(line)
                rows.append({k: obj.get(k) for k in cols})

        df = pd.DataFrame(rows)
        df['asin'] = df['asin'].astype('string')

        # meta data
        cols = {'asin', 'category'}

        rows = []
        with open(os.path.join(root, "meta_Clothing_Shoes_and_Jewelry.json")) as f:
            for line in f:
                obj = json.loads(line)
                rows.append({k: obj.get(k) for k in cols})

        meta = pd.DataFrame(rows)
        meta.loc[:, 'asin'] = meta['asin'].astype('string')
        df_merged = pd.merge(df, meta, on='asin', how='left')
        df_merged = df_merged.dropna().copy()
        df_merged['cloth'] = df_merged['category'].apply(
            lambda x: 1 if 'Clothing' in x else 0)
        df_merged['overall'] = df_merged['overall'].astype(int)
        df_merged = df_merged[df_merged['overall'] != 3].copy()
        df_merged['label'] = df_merged['overall'].apply(
            lambda x: 1 if x > 3 else 0)
        df_merged.reset_index(inplace=True)
        df_merged = df_merged[['reviewText', 'cloth', 'label']].copy()
        return df_merged

    def _process(self, root):
        self.text_col = 'reviewText'
        self.attribute_col = 'cloth'
        self.label_col = 'label'
        df = self._load_process(root)
        return df

class CivilComments(ProvenanceShiftDataset):
    def __init__(self, root):
        self.input_shape = 1
        self.num_classes = 2
        super().__init__(root)

    def _load_process(self, root):
        civil = pd.read_csv(os.path.join(root, 'all_data_with_identities.csv'))
        civil['article_id'] = (civil['article_id']).astype(int)
       
        one_hot_cols = [
            'male', 'female', 'LGBTQ', 'christian',
            'muslim', 'other_religion', 'black', 'white'
        ]

        # binarize toxicity and groups
        for col in one_hot_cols + ['toxicity']:
            civil[col] = (civil[col] > 0.5).astype(int)

        # identity name (assumes exactly one identity = 1 per row)
        civil['identity'] = civil[one_hot_cols].idxmax(axis=1)

        # map identity to base id
        identity_map = {k: i for i, k in enumerate(one_hot_cols)}

        # combined group id: identity * 2 + toxicity
        civil['group'] = (
            civil['identity'].map(identity_map) * 2
            + civil['toxicity']
        ).astype(int)

        civil = civil[['article_id', 'group', 'comment_text', 'toxicity'] + one_hot_cols]
        civil = civil.dropna()
        return civil
    
    def _process(self, root):
        self.text_col = 'comment_text'
        self.attribute_col = 'black'
        self.label_col = 'toxicity'
        self.id_column = 'article_id'
        df = self._load_process(root)
        return df