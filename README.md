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
from src.preprocessing.data_generator import cf_train_test_split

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

print(train_df.head())
# INFO:src.preprocessing.utils:Generated 1 valid configurations

# Empirical Probabilities for train and test
# +----------+-----------------+-----------------+------------------+
# | P(Y=1|Z) | Z=0 (# samples) | Z=1 (# samples) |  # total samples |
# +----------+-----------------+-----------------+------------------+
# |  Train   |    0.20 (60)    |    0.80 (240)   |       600        |
# |   Test   |    0.80 (60)    |    0.20 (15)    |       150        |
# +----------+-----------------+-----------------+------------------+
# INFO:src.preprocessing.utils:Generated 1 valid configurations

# Empirical Probabilities for train and validation
# +------------+-----------------+-----------------+------------------+
# |  P(Y=1|Z)  | Z=0 (# samples) | Z=1 (# samples) |  # total samples |
# +------------+-----------------+-----------------+------------------+
# |   Train    |    0.20 (40)    |    0.80 (160)   |       400        |
# | Validation |    0.20 (10)    |    0.80 (40)    |       100        |
# +------------+-----------------+-----------------+------------------+
```

| id  | file  | source  | gender | text                                                 | label |
|-----|-------|--------|--------|------------------------------------------------------|-------|
| 289 | 289-2 | address | 1      | Wahoo ho ho. Well it's kind of a calamity isn't... | 1     |
| 178 | 178-1 | address | 1      | taking some cookies. And falling over. And mot... | 1     |
| 465 | 465-0 | address | 1      | she's doing the dishes. He's on the cookie try... | 1     |
| 094 | 094-3 | address | 1      | mother son and daughter. The water's spilling ... | 1     |
| 612 | 612-0 | address | 0      | Well for one thing the boy is stealing cookies... | 0     |


## Algorithms
We aim to include the following debias algorithms in this toolkit:
### Statistical 
- Backdoor adjustment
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





