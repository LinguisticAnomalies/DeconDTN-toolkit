import numpy as np
import pandas as pd
from typing import Union, List, Tuple, Optional
from decon_dtn_toolkit.utils import data_utils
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
    "SHAC",
    "HateSpeech",
    "Amazon_Reviews_2018",
    "CivilComments",
    "MultiNLI",
    "MIMIC_III_SubpopBench",
]


def get_dataset_class(dataset_name):
    """Return the dataset class with the given name."""
    if dataset_name not in globals():
        raise NotImplementedError("Dataset not found: {}".format(dataset_name))
    return globals()[dataset_name]


class ProvenanceShiftDataset:
    def __init__(self,
                 text_col: Union[str, List[str]],
                 attribute_col: str,
                 label_col: str,
                 id_col: str = None,
                 data: pd.DataFrame = None,
                 **kwargs):
        super().__init__()
        self.text_col = text_col
        self.attribute_col = attribute_col
        self.label_col = label_col
        self.id_col = id_col
        self.alpha_empirical_max = kwargs.get("alpha_empirical_max", 10)
        self.alpha_empirical_min = kwargs.get("alpha_empirical_min", 0.1)
        self.kwargs = kwargs
        if data:
            self.data = data
        else:
            self.data = self._process(**kwargs)

        assert isinstance(self.data, pd.DataFrame)
        assert self.text_col
        assert self.label_col
        assert self.attribute_col

    @property
    def py(self) -> float:
        return self.data[self.label_col].mean()

    @property
    def pz(self) -> float:
        return self.data[self.attribute_col].mean()

    @property
    def n_attribute(self) -> int:
        return len(self.data[self.attribute_col].unique())

    @property
    def n_label(self) -> int:
        return len(self.data[self.label_col].unique())

    @property
    def attribute_label_cnt(self) -> np.array:
        return data_utils.get_attribute_label_cnt(self.data, self.attribute_col, self.label_col, self.n_attribute, self.n_label)

    @property
    def alpha(self):
        # alpha[i][j]=P(Y=i|Z=j)/P(Y=i|Z!=j)
        return data_utils.get_alpha(self.data, self.attribute_col, self.label_col)

    @property
    def alpha_binary(self) -> List:
        # P(Y=1|Z=1)/P(Y=1|Z!=1) -> P(Y=1|Z=1)/P(Y=1|Z=0) in binary cases
        return self.alpha[1][1]

    @property
    def alpha_lower_bound(self):
        return data_utils.get_alpha_boundary(self.py, self.pz, self.alpha_empirical_min, self.alpha_empirical_max)[0]

    @property
    def alpha_upper_bound(self):
        return data_utils.get_alpha_boundary(self.py, self.pz, self.alpha_empirical_min, self.alpha_empirical_max)[1]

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
                    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Optional[List[np.array]]]:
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
            tuple: (train_df, val_df, test_df, test_ids) where:
                - train_df (pd.Dataframe): Training dataframe
                - val_df (pd.Dataframe): Validation dataframe
                - test_df (pd.Dataframe): Test dataframe (the union of test subsets)
                - test_ids (Optional[List[np.array]]): the index of the test envs

        Note:
            If none of the sampling args (n_test_env, alpha_train, alpha_test, prior_y, 
            prior_z) provided, return without sampling the dataframe. if sampling args
            are provided, return test_ids additionally, where len(test_ids) == n_test_env.
        """
        # set random seeds
        random.seed(random_state)
        np.random.seed(random_state)
        id_col = getattr(self, "id_col", None)
        attribute_col = self.attribute_col
        label_col = self.label_col

        # convert proportion to int values
        train_size = int(
            len(self.data) * train_size) if float(train_size) < 1 else train_size
        validation_size = int(
            len(self.data) * validation_size) if float(validation_size) < 1 else validation_size
        test_size = int(
            len(self.data) * test_size) if float(test_size) < 1 else test_size

        # w/o Sampling Params (n_test_env, alpha_train, alpha_test, prior_y, prior_z)
        if not n_test_env and not alpha_train and not alpha_test and not py and not pz:
            shrink_ratio = len(self.data) / (train_size +
                                             validation_size + test_size)
            if shrink_ratio < 1:
                # proportionally shrink the sample size
                logger.info(
                    f"Shinkage Ratio to the Original Dataset %.2f" % shrink_ratio)
                train_size = int(train_size * shrink_ratio)
                validation_size = int(validation_size * shrink_ratio)
                test_size = int(test_size * shrink_ratio)
            logger.info(f"Train: %d | Validation: %d | Test | %d" %
                        (train_size, validation_size, test_size))
            # Train-test split
            train_df, remain_df = data_utils.split(
                self.data, train_size, id_col)
            val_df, remain_df = data_utils.split(
                remain_df, validation_size, id_col)
            test_df, _ = data_utils.split(
                remain_df, test_size, id_col)
            # ID Sanity check
            if id_col is not None:
                assert not train_df[id_col].isin(val_df[id_col]).any()
                assert not train_df[id_col].isin(test_df[id_col]).any()
                assert not val_df[id_col].isin(test_df[id_col]).any()
                logger.info(f"Pass ID Sanity Check")
            if verbose:
                data_utils.print_pretty_table(train_df=train_df, test_dfs=test_df, val_df=val_df,
                                         label_col=self.label_col, domain_col=self.attribute_col)
            return train_df, val_df, test_df

        # w/ Sampling Params (n_test_env, alpha_train, alpha_test, prior_y, prior_z)
        # Default sampling value initialization
        if n_test_env is None:
            n_test_env = 10
            logger.info(f"Default number of test distributions: %d" %
                        n_test_env)
        if py is None:
            py = self.py
            logger.info(f"Sampling with the Native P(Y) %.2f" % py)

        if pz is None:
            pz = self.pz
            logger.info(f"Sampling with the Native P(Z) %.2f" % pz)

        if alpha_train is None:
            # Use the alpha in the dataset
            alpha_train = self.alpha_binary
            logger.info("Sampling the Train and Validation Data with the Native Alpha Value %.2f" %
                        alpha_train)

        if alpha_test is None:
            alpha_lower_bound = data_utils.get_alpha_boundary(
                py, pz, self.alpha_empirical_min, self.alpha_empirical_max)[0]
            alpha_upper_bound = data_utils.get_alpha_boundary(
                py, pz, self.alpha_empirical_min, self.alpha_empirical_max)[1]
            alpha_test_log = np.linspace(np.log10(alpha_lower_bound), np.log10(
                alpha_upper_bound), num=n_test_env, endpoint=True)
            alpha_test = np.array([10**x for x in alpha_test_log])
            alpha_test_str = ", ".join(f"{a:.2f}" for a in alpha_test)
            logger.info(
                "Sampling the Test Data with Alpha Values [" + alpha_test_str + "]")

        # Get the joint distributions of alpha values
        train_joint_distributions = data_utils.alpha_to_joint_distribution(
            alpha_train, py, pz)
        test_joint_distributions = np.array(
            [data_utils.alpha_to_joint_distribution(alpha, py, pz) for alpha in alpha_test])

        # calculate the mimimal sample size for each P[i][j]
        # [n_test_env, n_attribute, n_label]
        minimal_required_samples_test = np.ceil(
            test_size * test_joint_distributions)
        # [n_attribute, n_label]
        minimal_required_samples_test = np.max(
            minimal_required_samples_test, axis=0)
        # [n_attribute, n_label]
        minimal_required_samples_train = np.ceil(
            train_size * train_joint_distributions)
        minimal_required_samples_val = np.ceil(
            validation_size * train_joint_distributions)
        minimal_required_samples = minimal_required_samples_train + \
            + minimal_required_samples_val + minimal_required_samples_test

        # bound at the minimal shrink ratio
        shrink_ratio = np.min(self.attribute_label_cnt /
                              minimal_required_samples)

        # Consider IDs in sample size calculation
        # A NP-hard problem
        if id_col:
            pivot_df, count_cols = data_utils.create_id_grouped_count_matrix(
                df=self.data, id_col=id_col, attr_col=attribute_col, label_col=label_col)
            targets = np.array([minimal_required_samples_train, minimal_required_samples_val,
                               minimal_required_samples_test], dtype=int).reshape(3, -1)
            shrink_ratio = data_utils.find_maximum_shrinkage_ratio(
                pivot_df, id_col, count_cols, targets, upBound=shrink_ratio, precision=0.1/len(self.data))

        if shrink_ratio < 1:
            # proportionally shrink the sample size
            logger.info(
                f"Shinkage Ratio to the Original Dataset %.2f" % shrink_ratio)
            train_size = int(train_size * shrink_ratio)
            validation_size = int(validation_size * shrink_ratio)
            test_size = int(test_size * shrink_ratio)
            logger.info(f"Maximun Dataset Size = %d after Sampling Based on the Sampling Configuation" % (
                train_size + validation_size + test_size))
        logger.info(f"Train: %d | Validation: %d | Test | %d" %
                    (train_size, validation_size, test_size))

        # Sampling according to the sample size and the joint distribution
        df = self.data.copy()

        # If shrink_ratio < 1, limit the union size of ids in each subset for sample efficiency
        enable_prioritize_id = bool(shrink_ratio < 1) and id_col

        train_df, remain_df = data_utils.sampling(data=df, n=train_size, joint_distribution=train_joint_distributions,
                                             attribute_col=attribute_col, label_col=label_col, id_col=id_col, enable_prioritize_id=enable_prioritize_id)
        val_df, remain_df = data_utils.sampling(data=remain_df, n=validation_size, joint_distribution=train_joint_distributions,
                                           attribute_col=attribute_col, label_col=label_col, id_col=id_col, enable_prioritize_id=enable_prioritize_id)
        # Sampling on the same remain_df
        remain_df['test_id'] = np.arange(len(remain_df), dtype=int)
        test_split = [data_utils.sampling(data=remain_df, n=test_size, joint_distribution=test_joint_distribution,
                                     attribute_col=attribute_col, label_col=label_col, id_col=id_col)[0] for test_joint_distribution in test_joint_distributions]

        test_df = pd.concat(test_split).drop_duplicates()
        id_to_iloc = pd.Series(np.arange(len(test_df)),
                               index=test_df['test_id'])
        shift_samples_id = []
        for subset in test_split:
            iloc_ids = id_to_iloc.loc[subset['test_id']].to_numpy(dtype=int)
            shift_samples_id.append(iloc_ids)
        self.shift_samples_id = shift_samples_id
        test_df = test_df.reset_index(drop=True).copy()

        # Sanity check
        if id_col is not None:
            assert not train_df[id_col].isin(val_df[id_col]).any()
            assert not train_df[id_col].isin(test_df[id_col]).any()
            assert not val_df[id_col].isin(test_df[id_col]).any()
            logger.info(f"Pass ID Sanity Check")
        if verbose:
            data_utils.print_pretty_table(train_df=train_df, test_dfs=test_df, test_ids=shift_samples_id, val_df=val_df,
                                     label_col=self.label_col, domain_col=self.attribute_col)
        return train_df, val_df, test_df, shift_samples_id

    def _process(self):
        '''Define df, text_col, attribute_col, label_col, and id_col (optional)'''
        return NotImplementedError


class SHAC(ProvenanceShiftDataset):
    def __init__(self, text_col: str = 'text', attribute_col: str = 'location', label_col: str = 'Drug', id_col: str = None, **kwargs):
        self.input_shape = 1
        self.num_classes = 2
        self.kwargs = kwargs
        super().__init__(text_col, attribute_col, label_col, id_col, **kwargs)

    def _process(self, **kwargs):
        # Define train_df, test_df, text_col, attribute_col, and label_col
        shac = data_utils.load_SHAC(base_dir=kwargs["root"])
        shac = shac[['text', 'location', 'Drug']].fillna(False)
        shac.location = shac.location.apply(lambda x: 0 if x == 'uw' else 1)
        shac.Drug = shac.Drug.astype(int)
        return shac


class SHAC_test(ProvenanceShiftDataset):
    def __init__(self, text_col: str = 'text', attribute_col: str = 'location', label_col: str = 'label', id_col: str = None, **kwargs):
        self.input_shape = 1
        self.num_classes = 2
        self.kwargs = kwargs
        super().__init__(text_col, attribute_col, label_col, id_col, **kwargs)

    def _process(self, **kwargs):
        # Define train_df, test_df, text_col, attribute_col, and label_col
        (df_1, df_2), _, _ = data_utils.load_data("shac")
        return pd.concat([df_1, df_2])


class HateSpeech(ProvenanceShiftDataset):
    def __init__(self, text_col: str = 'text', attribute_col: str = 'domain', label_col: str = 'label', id_col: str = None, **kwargs):
        self.input_shape = 1
        self.num_classes = 2
        self.kwargs = kwargs
        super().__init__(text_col, attribute_col, label_col, id_col, **kwargs)

    def _load_process(self, root):
        df_dynGen = data_utils.load_HateSpeech_dynGen(
            file=os.path.join(
                root, "Dynamically Generated Hate Dataset v0.2.3.csv"),
        )

        df_wsf = data_utils.load_HateSpeech_wsf(
            file=os.path.join(root, "hate-speech-dataset", "all_files"),
            annotation_file=os.path.join(
                root, "hate-speech-dataset", "annotations_metadata.csv"),
        )
        df_dynGen['domain'] = 0
        df_wsf['domain'] = 1
        df = pd.concat([df_dynGen[['text', 'label', 'domain']],
                       df_wsf[['text', 'label', 'domain']]])
        df = df.dropna().reset_index(drop=True)
        df['label'] = df['label'].astype(int).copy()
        df['domain'] = df['domain'].astype(int).copy()

        return df

    def _process(self, **kwargs):
        df = self._load_process(kwargs["root"])
        return df


class Amazon_Reviews_2018(ProvenanceShiftDataset):
    '''
    Amazon Reviews Data(2018, https://nijianmo.github.io/amazon/index.html)
    Following Veitch et al. https://arxiv.org/abs/2106.00545 to Introduce Spurious Corelations
    A 30M Dataset after Processing
    '''

    def __init__(self, text_col: str = 'reviewText', attribute_col: str = 'cloth', label_col: str = 'label', id_col: str = 'asin', **kwargs):
        self.input_shape = 1
        self.num_classes = 2
        self.kwargs = kwargs
        super().__init__(text_col, attribute_col, label_col, id_col, **kwargs)

    def _load_process(self, root):
        if not os.path.exists(root):
            raise FileExistsError
        data_dir = os.path.join(root, 'amazon_decon_dtn_toolkit.csv')
        if os.path.exists(data_dir):
            df_merged = pd.read_csv(data_dir)
            df_merged = df_merged.dropna()
            df_merged['reviewText'] = df_merged['reviewText'].astype('string')
        else:
            logger.info("Preprocessing AmazonReviews")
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
            df_merged = df_merged[['reviewText',
                                   'cloth', 'label', 'asin']].copy()
            df_merged.reset_index(drop=True)
            df_merged = df_merged.dropna()
            df_merged['reviewText'] = df_merged['reviewText'].astype('string')
            df_merged.to_csv(data_dir)
        return df_merged

    def _process(self, **kwargs):
        df = self._load_process(kwargs["root"])
        return df


class CivilComments(ProvenanceShiftDataset):
    def __init__(self, text_col: str = 'comment_text', attribute_col: str = 'black', label_col: str = 'toxicity', id_col: str = 'article_id', **kwargs):
        self.input_shape = 1
        self.num_classes = 2
        self.kwargs = kwargs
        super().__init__(text_col, attribute_col, label_col, id_col, **kwargs)

    def _load_process(self, root):
        if not os.path.exists(root):
            raise FileExistsError
        data_dir = os.path.join(root, 'all_data_with_identities_wilds.csv')
        if not os.path.exists(data_dir):
            logger.info("Preprocessing CivilComments-WILDS")
            civil = data_utils.load_augment_civilcomments(root)
        else:
            civil = pd.read_csv(data_dir)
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

        civil = civil[['article_id', 'group',
                       'comment_text', 'toxicity'] + one_hot_cols]
        civil = civil.dropna()
        return civil

    def _process(self, **kwargs):
        df = self._load_process(kwargs["root"])
        return df


class MultiNLI(ProvenanceShiftDataset):
    def __init__(self, text_col: List[str] = ['premise', 'hypothesis'], attribute_col: str = 'fiction', label_col: str = 'non_entailment', id_col: str = 'promptID', **kwargs):
        self.input_shape = 1
        self.num_classes = 2
        self.kwargs = kwargs
        super().__init__(text_col, attribute_col, label_col, id_col, **kwargs)

    def _process(self, **kwargs):
        splits = {'train': 'data/train-00000-of-00001.parquet', 'validation_matched': 'data/validation_matched-00000-of-00001.parquet',
                  'validation_mismatched': 'data/validation_mismatched-00000-of-00001.parquet'}
        df = pd.read_parquet(
            "hf://datasets/nyu-mll/multi_nli/" + splits["train"])
        df["non_entailment"] = (df["label"] != 0).astype(int)
        for genre in df["genre"].unique():
            df[genre] = (df["genre"] == genre).astype(int)

        return df


class MIMIC_III_SubpopBench(ProvenanceShiftDataset):
    def __init__(self, text_col: str = 'chartext', attribute_col: str = 'gender', label_col: str = 'mort_hosp', id_col: str = 'subject_id', **kwargs):
        self.input_shape = 1
        self.num_classes = 2
        self.kwargs = kwargs
        super().__init__(text_col, attribute_col, label_col, id_col, **kwargs)

    def _process(self, **kwargs):
        root = kwargs["root"]
        if not os.path.exists(root):
            raise FileExistsError
        data_dir = os.path.join(root, 'subpopbench_mimicnote.csv')
        if not os.path.exists(data_dir):
            logger.info("Preprocessing MIMIC-III-SubpopBench")
            mimic_iii = data_utils.preprocess_subpopbench_mimic_note(root)
            mimic_iii.to_csv(os.path.join(root, 'subpopbench_mimicnote.csv'))
        else:
            mimic_iii = pd.read_csv(data_dir)
        mimic_iii["gender"] = mimic_iii["gender"].apply(
            lambda x: x == "M").astype(int)
        return mimic_iii


class MIMIC_III_Location(ProvenanceShiftDataset):
    def __init__(self, text_col: str = 'chartext', attribute_col: str = 'admission_location', label_col: str = 'mort_hosp', id_col: str = 'subject_id', **kwargs):
        self.input_shape = 1
        self.num_classes = 2
        self.kwargs = kwargs
        super().__init__(text_col, attribute_col, label_col, id_col, **kwargs)

    def _process(self, **kwargs):
        root = kwargs["root"]
        if not os.path.exists(root):
            raise FileExistsError
        data_dir = os.path.join(root, 'mimicnote_location.csv')
        if not os.path.exists(data_dir):
            logger.info("Preprocessing MIMIC-III-Location")
            mimic_iii = data_utils.preprocess_subpopbench_mimic_note(root)
            mimic_iii = mimic_iii[mimic_iii["admission_location"].isin(
                ["EMERGENCY ROOM ADMIT", "PHYS REFERRAL/NORMAL DELI"])]
            mimic_iii.to_csv(os.path.join(root, 'mimicnote_location.csv'))
        else:
            mimic_iii = pd.read_csv(data_dir)

        mimic_iii["admission_location"] = mimic_iii["admission_location"].apply(
            lambda x: x == "PHYS REFERRAL/NORMAL DELI").astype(int)
        return mimic_iii
