# DeconDTN-Toolkit

This toolkit is developed for researchers working on addressing confounding effects in text classification problems. 


# Dataset
- HateSpeech (public)
- Pittsburg (upon request)
- SHAC (upon request)


# Installation

## Prerequisites
- Python 3.10 or higher
- pip (Python package installer)

## Environment Management
We recommend using virtual environments to avoid conflicts:

```bash
# Using venv (built-in)
python -m venv dedtn-tool
source decon-dtn-env/bin/activate

# Using conda
conda create -n dedtn-tool python=3.12
conda activate dedtn-tool

pip install -e .
``` 

# Preprocessing

Currently for generating different confounding shifts, you can input `shac` or `pitts` as `data_name` in the function, or provide your own dataset to the `base_data` field in the format `(df0, df1)`.

```python
from DeconT.preprocessing.data_generator import cf_train_test_split, cf_split_fixed_train
train_df, eval_df, test_df = cf_train_test_split(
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
# INFO:DeconT.preprocessing.utils:Generated 1 valid configurations
# Empirical Probabilities generated datasets:
# +------------+-----------------+-----------------+------------------+
# |  P(Y=1|Z)  | Z=0 (# samples) | Z=1 (# samples) |  # total samples |
# +------------+-----------------+-----------------+------------------+
# |   Train    |    0.20 (40)    |    0.80 (160)   |       400        |
# | Validation |    0.20 (10)    |    0.80 (40)    |       100        |
# |    Test    |    0.80 (60)    |    0.20 (15)    |       150        |
# +------------+-----------------+-----------------+------------------+
```
If test_alphas is not provided in `cf_split_fixed_train`, the function generates a sequence of test alphas automatically.

```python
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

# Run the model

```python
from DeconT.models.statistical.backdoor import BackDoorAdjust
model = BackDoorAdjust(
    label="target",
    domain_col="confounder",
    txt_col="text",
    transform="binaryUnigram",
)

model.train_and_debias(train_df, backdoor=False)
```

# Evaluation
```python
from DeconT.evaluation.shift_eval import ShiftEval
evaluator = ShiftEval(
    model = model,
    label_col="target",
    confounder_col="confounder"
)

print(evaluator.eval(test_series, output_figs=True))

```





