# DeconDTN-toolkit

The codebase structrue of this toolkit can be laid out similarly to [AIF 360](https://github.com/Trusted-AI/AIF360/tree/main) here. 

The skeleton of the repo can be:
```
├── algorithms
│   ├── dist_adjust
│   ├── hidden_state
│   ├── model_spec
│   └── statistical
├── preprocessing
└── evaluations

```
## Dataset
- HateSpeech (TBC)
- Pittsburg

## Preprocessing

```python
from src.preprocessing.data_generator import cf_train_test_split, cf_split_fixed_train

train_df, test_df = cf_train_test_split(
    data_name="pitts",
    train_pos_z0=0.2,
    train_pos_z1=0.8,
    alpha_test=0.25,
    test_size=150,
    pz=0.5,
    random_state=2025,
    validation_size=100,
    min_samples=10,
    verbose=True
)

# INFO:src.preprocessing.utils:Generated 1 valid configurations
# Empirical Probabilities generated datasets:
# +------------+-----------------+-----------------+------------------+
# |  P(Y=1|Z)  | Z=0 (# samples) | Z=1 (# samples) |  # total samples |
# +------------+-----------------+-----------------+------------------+
# |   Train    |    0.20 (40)    |    0.80 (160)   |       400        |
# | Validation |    0.20 (10)    |    0.80 (40)    |       100        |
# |    Test    |    0.80 (60)    |    0.20 (15)    |       150        |
# +------------+-----------------+-----------------+------------------+

train_df, test_series = cf_split_fixed_train(
    data_name="pitts",
    train_pos_z0=0.2,
    train_pos_z1=0.8,
    alpha_test=[0.25, 0.50],
    test_size=150,
    pz=0.5,
    random_state=2025,
    min_samples=10,
    verbose=True,
)

# for alpha_test=0.25:
# Empirical Probabilities generated datasets:
# +----------+-----------------+-----------------+------------------+
# | P(Y=1|Z) | Z=0 (# samples) | Z=1 (# samples) |  # total samples |
# +----------+-----------------+-----------------+------------------+
# |  Train   |    0.20 (60)    |    0.80 (240)   |       600        |
# |   Test   |    0.80 (60)    |    0.20 (15)    |       150        |
# +----------+-----------------+-----------------+------------------+
# 
# for alpha_test=0.5:
# Empirical Probabilities generated datasets:
# +----------+-----------------+-----------------+------------------+
# | P(Y=1|Z) | Z=0 (# samples) | Z=1 (# samples) |  # total samples |
# +----------+-----------------+-----------------+------------------+
# |  Train   |    0.20 (60)    |    0.80 (240)   |       600        |
# |   Test   |    0.67 (50)    |    0.33 (25)    |       150        |
# +----------+-----------------+-----------------+------------------+
```



## Algorithms
Install

```bash
pip install ./
```

We aim to include the following debias algorithms in this toolkit:
### Statistical 
- Backdoor adjustment
```python
from DeconT.confounding_shift.algorithms.statistical import RegressionModel


```

### Distributional adjustment
- Oversampling
- Assorted data augmentation techniques
### Modify loss function / architecture
- Gradient reversal
- MMD
- GDRO
- ConGater
- ModDiffy
### Modify hidden states
- Confounder filtering
- Task vectors





