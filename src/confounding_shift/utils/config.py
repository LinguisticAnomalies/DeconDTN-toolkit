from dataclasses import dataclass

@dataclass
class DataConfig:
    data_name: str 
    pz0: float
    pz1: float
    alpha_source: float = 0.0  # Default to no confounding in source domain
    alpha_target: float 
    n_samples_source: int
    n_samples_target: int
    feature_dim: int
    label_column: str = "label"
    confounder_column: str = "confounder"
    random_seed: int = 42 