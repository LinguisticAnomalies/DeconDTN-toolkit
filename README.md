# DeconDTN-Toolkit

This toolkit is developed for researchers working on addressing confounding effects in text classification problems. 


# Dataset
- HateSpeech (public)
- Pittsburg (upon request)
- SHAC (upon request)
    - The Social History Annotated Corpus ([SHAC](https://github.com/Lybarger/sdoh_extraction)), which was used in the 2022 National NLP Clinical Challenges (n2c2) track 2 on extracting SDoH (n2c2/UW SDoH Challenge), is available for broader dissemination. To get access, please fill out this [form](https://docs.google.com/forms/d/e/1FAIpQLSfwjnr_yqBTQhmGvpJqNdd01XwdnPEnCuaOGHCNaTH-2kmnvQ/viewform).


# Installation

## Prerequisites
- Python 3.10 or higher
- pip (Python package installer)

## Environment Management

We **strongly recommend** using virtual environments to isolate dependencies and avoid conflicts. Choose one of the following options:

### Option 1: uv (**Recommended**)
uv is a fast Python package installer and resolver written in Rust, developed by Astral. It's 10-100x faster than pip.

```bash
# Install uv if not already installed
# On Linux/Mac:
curl -LsSf https://astral.sh/uv/install.sh | sh
# On Windows:
# powershell -c "irm https://astral.sh/uv/install.ps1 | iex"

# Create virtual environment
uv venv dedtn-env
source dedtn-env/bin/activate  # On Linux/Mac
# dedtn-env\Scripts\activate  # On Windows

# Install the package in editable mode (for development)
uv pip install -e .
```

### Option 2: Conda
Conda is ideal for managing complex dependencies, especially with CUDA/PyTorch installations. It provides both package and environment management.

```bash
# Create environment with Python 3.12
conda create -n dedtn-tool python=3.12
conda activate dedtn-tool

# Install the package in editable mode
pip install -e .
```

### Option 3: venv (Python Built-in)
venv is Python's built-in virtual environment tool - lightweight and requires no additional installation. Good for standard Python projects.

```bash
# Create virtual environment
python -m venv dedtn-env

# Activate environment
# On Linux/Mac:
source dedtn-env/bin/activate
# On Windows:
# dedtn-env\Scripts\activate

# Install the package
pip install -e .
```


**Note:** After activating your chosen environment, you can verify the installation with:
```bash
python -c "import DeconT; print('DeconDTN-Toolkit installed successfully!')"
``` 

# Preprocessing

Currently for generating different confounding shifts, you can input `shac` or `pitts` as `data_name` in the function, or provide your own dataset to the `base_data` field in the format `(df0, df1)`.

```python

alpha_train = 0.25

from DeconT.preprocessing.data_generator import cf_train_test_split, cf_split_fixed_train
train_df, eval_df, test_df = cf_train_test_split(
    data_name="shac",
    alpha_train=alpha_train,
    alpha_test=4.0,
    test_size=300,
    pz=0.5,
    py=0.5,
    random_state=2025,
    validation_size=120,
    min_samples=1,
    verbose=True,
)
# INFO:DeconT.preprocessing.utils:Generated valid configuration: SampleRequirements(train_total=480, test_total=120, z0_pos_train=192, z0_neg_train=48, z1_pos_train=48, z1_neg_train=192, z0_pos_test=48, z0_neg_test=12, z1_pos_test=12, z1_neg_test=48, parameters=SplitParameters(train_pos_prob_z0=0.8, train_pos_prob_z1=0.2, test_pos_prob_z0=0.8, test_pos_prob_z1=0.2, mix_prob_z0=0.5, mix_prob_z1=0.5, alpha_train=0.25, alpha_test=0.25, marginal_y_prob=0.5, marginal_z_prob=0.5))
# Setting: alpha train=0.25, alpha test=4.0 | Empirical probabilities for generated datasets:
# +------------+-----------------+-----------------+------------------+
# |  P(Y=1|Z)  | Z=0 (# samples) | Z=1 (# samples) |  # total samples |
# +------------+-----------------+-----------------+------------------+
# |   Train    |    0.80 (192)   |    0.20 (48)    |       480        |
# | Validation |    0.80 (48)    |    0.20 (12)    |       120        |
# |    Test    |    0.20 (30)    |    0.80 (120)   |       300        |
# +------------+-----------------+-----------------+------------------+
```
If test_alphas is not provided in `cf_split_fixed_train`, the function generates a sequence of test alphas automatically.

```python
train_df, val_df, test_series = cf_split_fixed_train(
    data_name="shac",
    alpha_train=alpha_train,
    alpha_test=None,
    test_size=300,
    pz=0.5,
    py=0.5,
    num_test_alphas=20,
    random_state=2025,
    validation_size=120,
    min_samples=1,
    verbose=True,
)
```

# Run the model

```python
from DeconT.models.statistical.backdoor import BackDoorAdjust
model = BackDoorAdjust(
    label="target",
    domain_col="confounder",
    txt_col="text",
    transform="Sentence-BERT",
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

# Example Results

The evaluation process generates visualizations showing model performance across different confounding shifts. Below are example results:

## Results 
- Logistic regression
![Vanilla Logistic Regression](assets/backdoor_baseline.png)
- Backdoor adjusted logistic regression
![Backdoor Adjusted](assets/backdoor.png)

---

# Benchmark various methods
Experimental setting: 
- dataset: SHAC
- $\alpha_{train}$: 0.25
- testsize: 300
![Benchmark on SHAC](assets/shift_eval.png)





