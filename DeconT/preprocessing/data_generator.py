"""
Generate confounding shift data

Handles:
- Synthetic data creation
- Train/test splitting
- Distribution validation
- Dataset serialization
"""
from pathlib import Path
import logging
from typing import Dict, List, Optional
import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union
from .utils import (
    generate_experiment_configurations, 
    create_joint_split,
    calc_conditional_prob,
    print_pretty_table
)
from .process_data import load_data

logger = logging.getLogger(__name__)

@dataclass
class DataConfig:
    p_pos_train_z0: Union[float, List[float]]
    p_pos_train_z1: Union[float, List[float]]
    alpha_test: Optional[Union[float, List[float]]] = None
    mix_probs_z1: Union[float, List[float]] = (0.5,)
    train_test_ratio: int = 4  # Default ratio of train to test size
    test_size:  Optional[int] = 150
    min_samples: Optional[int] = 10

class CfDataGenerator:
    """Handles dataset creation with controlled confounding effects"""
    
    def __init__(self, data_name: str, data_seed: int, config: DataConfig, save: bool,
                 base_data: Optional[Tuple[pd.DataFrame, pd.DataFrame]] = None) -> None:
        self.data_name = data_name
        self.config = config
        self.seed = data_seed
        self.datasets: Dict[str, pd.DataFrame] = {}
        self.save = save

        if base_data:
            self.base_data = base_data
        
    def generate_dataset(self, save_dir: Path = Path("data")) -> None:
        np.random.seed(self.seed)
        """Generate and save dataset with specified characteristics"""
        base_data, label, confounder = load_data(self.data_name)
        self.label = label
        self.confounder = confounder
                
        
        # replace with user defined base data
        if hasattr(self, 'base_data'):
            base_data = self.base_data

        z0_df = base_data[0].rename(columns={self.label: "target", self.confounder: "confounder"})
        z1_df = base_data[1].rename(columns={self.label: "target", self.confounder: "confounder"})
        
        sett = self._create_settings()
        
        self.datasets = create_joint_split(
            z0_df=z0_df,
            z1_df=z1_df,
            target_col='target',
            setting=sett,
            sample=True,
            seed=self.seed
        )
        
        
        self._validate_distribution()
        if self.save:
            self._save_data(save_dir)


    
    def _create_settings(self) -> List[Dict]:
        """Generate valid dataset configurations"""
        return generate_experiment_configurations(
            train_pos_probs_z0=self.config.p_pos_train_z0,
            train_pos_probs_z1=self.config.p_pos_train_z1,
            alpha_tests=self.config.alpha_test,
            mix_probs_z1=self.config.mix_probs_z1,
            train_test_ratio=self.config.train_test_ratio,
            test_size=self.config.test_size,
            min_samples=self.config.min_samples
        )

         
    def _validate_distribution(self, tol: float = 0.05) -> None:
        """Validate dataset meets distribution requirements"""
        train_df = self.datasets["train"]
        test_df = self.datasets["test"]
        
        # Calculate empirical probabilities
        p_z1_train = calc_conditional_prob(train_df, 1)
        p_z0_train = calc_conditional_prob(train_df, 0)
        p_z1_test = calc_conditional_prob(test_df, 1)
        p_z0_test = calc_conditional_prob(test_df, 0)


        if not (np.isclose(p_z1_train, self.config.p_pos_train_z1, atol=tol, rtol=tol) and
                np.isclose(p_z0_train, self.config.p_pos_train_z0, atol=tol, rtol=tol) and
                np.isclose(p_z1_test/p_z0_test, self.config.alpha_test, atol=tol, rtol=tol)):
            raise ValueError("Generated data distribution validation failed")


    
    def _save_data(self, save_dir: Path) -> None:
        """Save generated datasets to disk"""
        save_dir.mkdir(parents=True, exist_ok=True)
        self.datasets["train"].to_csv(save_dir / "train.csv", index=False)
        self.datasets["test"].to_csv(save_dir / "test.csv", index=False)
        logger.info(f"Datasets saved to {save_dir}")

    def _get_alpha_bounds(self) -> None:
        """Get alpha bounds for the test set"""
        prior_y = self.config.p_pos_train_z1 * self.config.mix_probs_z1 + self.config.p_pos_train_z0 * (1 - self.config.mix_probs_z1)
        prior_z = self.config.mix_probs_z1
        alpha_min = max(0.01, (prior_y + prior_z - 1 ) / prior_z) 
        alpha_max = (1 - prior_z) / (prior_y - prior_z) if prior_y > prior_z else 10 # set to 10 if prior_y < prior_z
        return alpha_min, alpha_max


def cf_train_test_split(
    data_name: str, 
    alpha_train: float,
    test_size: int, 
    alpha_test: Optional[float] = None,
    train_test_ratio: int = 4,  # Default ratio of train to test size
    pz: float = 0.5,
    py: float = 0.5,
    validation_size: Optional[int] = None,
    random_state: int = 2025,
    min_samples: int = 10,
    verbose: bool = True,
    base_data: Optional[Tuple[pd.DataFrame, pd.DataFrame]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split data into train and test sets"""
    train_pos_z0 =  py /(alpha_train * pz + (1 - pz))
    train_pos_z1 = alpha_train * train_pos_z0
    
    # use reciprocal data by default
    if alpha_test is None:
        alpha_test = 1 / alpha_train
    config = DataConfig(
        p_pos_train_z0=train_pos_z0,
        p_pos_train_z1=train_pos_z1,
        alpha_test=alpha_test,
        mix_probs_z1=pz,
        train_test_ratio=train_test_ratio,
        test_size=test_size,
        min_samples=min_samples
        )
    generator = CfDataGenerator(data_name, random_state, config, save=False)
    generator.generate_dataset()
    if validation_size:
        # create a validation set with the same distribution as the train set
        _config = DataConfig(
            p_pos_train_z0=train_pos_z0,
            p_pos_train_z1=train_pos_z1,
            alpha_test=train_pos_z1/train_pos_z0,
            mix_probs_z1=pz,
            train_test_ratio=train_test_ratio,
            test_size=validation_size,
            min_samples=min_samples
        )

        train_data = generator.datasets['train']
        base_data = (train_data[train_data['confounder'] == 0], train_data[train_data['confounder'] == 1])
        val_generator = CfDataGenerator(data_name, random_state, _config, save=False, base_data=base_data)

        val_generator.generate_dataset()

        train_df = val_generator.datasets["train"]
        val_df = val_generator.datasets["test"]
        test_df = generator.datasets["test"]
        
        if verbose:
            print_pretty_table(train_df=train_df, val_df=val_df, test_df=test_df)

        return train_df, val_df, test_df
    
    train_df, test_df = generator.datasets["train"], generator.datasets["test"]
    
    if verbose:
        print_pretty_table(train_df=train_df, test_df=test_df)


    return  train_df, test_df


def cf_split_fixed_train(
        data_name: str,
        alpha_train: Union[float, List[float]],
        alpha_test: Optional[Union[float, List[float]]] = None,
        train_test_ratio: int = 4,  
        test_size: int = 150,
        pz: float = 0.5,
        py: float = 0.5,
        num_test_alphas: Optional[int] = 10,
        min_samples: int = 10,
        random_state: int = 2025,
        validation_size: Optional[int] = None,
        verbose: bool = True,
        base_data: Optional[Tuple[pd.DataFrame, pd.DataFrame]] = None,
) -> pd.DataFrame:
    """This function is used to generate a fixed train set and 
    then generate test sets with different alpha_test values"""
    train_pos_z0 =  py /(alpha_train * pz + (1 - pz))
    train_pos_z1 = alpha_train * train_pos_z0
    config = DataConfig(
        p_pos_train_z0=train_pos_z0,
        p_pos_train_z1=train_pos_z1,
        mix_probs_z1=pz,
        alpha_test = 1, # pseudo balanced test
        train_test_ratio=train_test_ratio,  # Default ratio of train to test size
        test_size=test_size,
        min_samples=min_samples
    )
    generator = CfDataGenerator(data_name, random_state, config, save=False, base_data=base_data)
    generator.generate_dataset()
    train_data =  generator.datasets["train"].reset_index(drop=True)
    remaining_data = generator.datasets["test"]
    # print(remaining_data.index[remaining_data.index.duplicated()])
    alpha_min, alpha_max = generator._get_alpha_bounds()

    if alpha_test is None:
        alpha_min, alpha_max = generator._get_alpha_bounds()
        log_range = min(abs(np.log10(alpha_min)), abs(np.log10(alpha_max)))
        # Create evenly spaced values in log space around 1
        log_values = np.linspace(-log_range, log_range, num_test_alphas, endpoint=True)
        alpha_test = 10**log_values
    
    # check minimum of alpha tests greater than theoretical min and maxium of alpha tests less than theoretical max
    if isinstance(alpha_test, list):
        if min(alpha_test) < alpha_min or max(alpha_test) > alpha_max:
            raise ValueError(f"alpha_test values must be in the range [{alpha_min}, {alpha_max}]")

    if not isinstance(alpha_test, list) and not isinstance(alpha_test, np.ndarray):
        alpha_test = [alpha_test]
    test_seq = {}
 
    for alpha in alpha_test:
        config = DataConfig(
            p_pos_train_z0=0.5,
            p_pos_train_z1=0.5,
            mix_probs_z1=pz,
            alpha_test=alpha,
            train_test_ratio=train_test_ratio,
            test_size=test_size,
            min_samples=min_samples
        )
        # round alpha to 2 decimal places
        alpha = round(alpha, 2)
        generator = CfDataGenerator(data_name, random_state, config, save=False, 
                                    base_data = (remaining_data[remaining_data['confounder'] == 0], 
                                                remaining_data[remaining_data['confounder'] == 1]))
        generator.generate_dataset()
        
        test_set = generator.datasets["test"]
        test_seq[f'alpha_test={alpha}'] = test_set

    if validation_size:
        val_config = DataConfig(
            p_pos_train_z0=train_pos_z0,
            p_pos_train_z1=train_pos_z1,
            mix_probs_z1=pz,
            alpha_test=train_pos_z1/train_pos_z0,
            test_size=validation_size,
            min_samples=min_samples
        )
        val_generator = CfDataGenerator(data_name, random_state, val_config, 
                                        save=False, base_data=(train_data[train_data['confounder'] == 0], train_data[train_data['confounder'] == 1]))
        val_generator.generate_dataset()
        val_df = val_generator.datasets["test"].reset_index(drop=True)
        train_data = val_generator.datasets["train"].reset_index(drop=True)


        if verbose:
            for key, val in test_seq.items():
                print(f'for {key}:')
                print_pretty_table(train_df=train_data, val_df=val_df, test_df=val)

        return train_data, val_df, test_seq
    
    if verbose:
        for key, val in test_seq.items():
            print(f'\nfor {key}:')
            print_pretty_table(train_df=train_data, test_df=val)
    return train_data, test_seq



if __name__ == "__main__":
    config = DataConfig(
        p_pos_train_z0=0.2,
        p_pos_train_z1=0.8,
        alpha_test=0.25,
        test_size=150,
    )
    
    generator = CfDataGenerator("pitts", config)
    generator.generate_dataset()
