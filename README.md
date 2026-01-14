# DeconDTN-Toolkit
<div align="center">
  <img src="assets/icon.png" />
</div>

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)
![PyPI - Python Version](https://img.shields.io/pypi/pyversions/decon-dtn-toolkit?pypiBaseUrl=https%3A%2F%2Ftest.pypi.org)
![PyPI - Version](https://img.shields.io/pypi/v/decon-dtn-toolkit?pypiBaseUrl=https%3A%2F%2Ftest.pypi.org)


DeconDTN Toolkit is a PyTorch suite containing benchmark datasets and algorithms for confounding effects in text classification. 

### Features
If a dataset is drawn from two different sources, one may be enriched for the outcome of interest (i.e. 
$P(Y \mid \text{source1}) \neq P(Y \mid \text{source2})$
). In this situation a model may learn to recognize the data source, and make predictions in accordance with their class distribution, rather than on the basis of relevant features. This scenario, which we refer to as **provenance shift**, was the primary motivating use case for the development of the DeconDTN toolkit, though the same evaluation framework and methods of mitigation can apply to other confounding variables also.
- An [**evaluation framework**](./DeconT/evaluation) for assessment of robustness to confounding shifts in which the proportion of positive examples changes with a confounding variable. 
- A range of [**algorithms**](./DeconT/models) with the potential to mitigate for confounding shift 
- A range of [**benchmark datasets**](./DeconT/preprocessing) to evaluate performance. 

### Available Algorithms

The [**currently available algorithms**](./DeconT/models) are:

* Empirical Risk Minimization (**ERM**, [Vapnik, 1998](https://www.wiley.com/en-fr/Statistical+Learning+Theory-p-9780471030034))
* Data Re-Sampling (**ReSample**, [Japkowicz, 2000](https://site.uottawa.ca/~nat/Papers/ic-ai-2000.ps))
* Domain Adversarial Neural Network (**DANN**, [Ganin et al., 2015](https://arxiv.org/abs/1505.07818))
* Conditional Domain Adversarial Neural Network (**CDANN**, [Li et al., 2018](https://openaccess.thecvf.com/content_ECCV_2018/papers/Ya_Li_Deep_Domain_Generalization_ECCV_2018_paper.pdf))
* Deep Correlation Alignment (**CORAL**, [Sun and Saenko, 2016](https://arxiv.org/abs/1607.01719))
* Maximum Mean Discrepancy (**MMD**, [Li et al., 2018](https://openaccess.thecvf.com/content_cvpr_2018/papers/Li_Domain_Generalization_With_CVPR_2018_paper.pdf))
* Mixup (**Mixup**, [Zhang et al., 2018](https://arxiv.org/abs/1710.09412))
* Learning Invariant Predictors with Selective Augmentation (**LISA**, [Yao et al., 2022](https://arxiv.org/abs/2201.00299))
* Invariant Risk Minimization (**IRM**, [Arjovsky et al., 2019](https://arxiv.org/abs/1907.02893))
* Group Distributionally Robust Optimization (**GroupDRO**, [Sagawa et al., 2020](https://arxiv.org/abs/1911.08731))
* Gradient Matching for Domain Generalization (**Fish**, [Shi et al., 2021](https://arxiv.org/pdf/2104.09937.pdf))
* Learning from Failure (**LfF**, [Nam et al., 2020](https://proceedings.neurips.cc/paper/2020/file/eddc3427c5d77843c2253f1e799fe933-Paper.pdf))
* Just Train Twice (**JTT**, [Liu et al., 2021](http://proceedings.mlr.press/v139/liu21f.html))
* Deep Feature Reweighting (**DFR**, [Kirichenko et al., 2022](https://arxiv.org/abs/2204.02937))
* Optimal Representations for Covariate Shift (**CAD** & **CondCAD**, [Ruan et al., 2022](https://arxiv.org/abs/2201.00057))
* Backdoor Adjustment (**BackDoor**, [Ding et al., 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC10785933/))
* Dual Filter (**DualFilter**, [Sheng et al., 2025](https://aclanthology.org/2025.acl-long.514/))

Send us a PR to add your algorithm! Our implementations use the hyper-parameter grids [described here](./DeconT/models/domainbed/hparams_registry.py).

### Available Datasets

The [**currently available datasets**](./DeconT/data/) are:

* CivilComments ([Borkan et al., 2019](https://arxiv.org/abs/1903.04561)) from the [WILDS benchmark](https://arxiv.org/abs/2012.07421)
* MultiNLI ([Williams et al., 2017](https://arxiv.org/abs/1704.05426))
* MIMICNotes ([Johnson et al., 2016](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4878278/)) from the [SubpopBench](https://arxiv.org/abs/2302.12254)
* AmazonReviews ([Ni et al., 2019](https://aclanthology.org/D19-1018/)) from [Veith et al., 2021](https://arxiv.org/abs/2106.00545)
* SHAC [(Lybarger et al., 2021](https://www.sciencedirect.com/science/article/pii/S1532046420302598))
* HateSpeech ([Vidgen et al., 2021](https://aclanthology.org/2021.acl-long.132) & [Gibert et al., 2018](https://arxiv.org/abs/1809.04444)) from [Ding et al., 2023](https://arxiv.org/abs/2312.05435)


## Installation

### Prerequisites
- Python 3.9 or higher
- pip (Python package installer)

### Quick Start (Beta)
```bash
pip install --index-url https://test.pypi.org/simple/ \
            --extra-index-url https://pypi.org/simple/ \
            decon-dtn-toolkit
```

### Options

#### Option 1: uv (**Recommended**)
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

<details>
<summary style="display: list-item; font-size: 1em; font-weight: bold; cursor: pointer; outline: none;">
    Option 2: conda
</summary>
Conda is ideal for managing complex dependencies, especially with CUDA/PyTorch installations. It provides both package and environment management.

```bash
# Create environment with Python 3.12
conda create -n dedtn-tool python=3.12
conda activate dedtn-tool

# Install the package in editable mode
pip install -e .
```
</details>

<details>
<summary style="display: list-item; font-size: 1em; font-weight: bold; cursor: pointer; outline: none;">
    Option 3: venv (Python Built-in)
</summary>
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
</details>

### Verify Installation
After activating your chosen environment, you can verify the installation with:
```bash
python -c "import decon_dtn_toolkit; print('DeconDTN-Toolkit installed successfully')"
``` 

## Preprocessing (TODO)

Currently for generating different confounding shifts, you can input `shac` or `pitts` as `data_name` in the function, or provide your own dataset to the `base_data` field in the format `(df0, df1)`.

```python

alpha_train = 0.25

from decon_dtn_toolkit.preprocessing.data_generator import cf_train_test_split, cf_split_fixed_train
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
# INFO:decon_dtn_toolkit.preprocessing.utils:Generated valid configuration: SampleRequirements(train_total=480, test_total=120, z0_pos_train=192, z0_neg_train=48, z1_pos_train=48, z1_neg_train=192, z0_pos_test=48, z0_neg_test=12, z1_pos_test=12, z1_neg_test=48, parameters=SplitParameters(train_pos_prob_z0=0.8, train_pos_prob_z1=0.2, test_pos_prob_z0=0.8, test_pos_prob_z1=0.2, mix_prob_z0=0.5, mix_prob_z1=0.5, alpha_train=0.25, alpha_test=0.25, marginal_y_prob=0.5, marginal_z_prob=0.5))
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

## Run the model (TODO)

```python
from decon_dtn_toolkit.models.statistical.backdoor import BackDoorAdjust
model = BackDoorAdjust(
    label="target",
    domain_col="confounder",
    txt_col="text",
    transform="Sentence-BERT",
)

model.train_and_debias(train_df, backdoor=False)
```

## Evaluation (TODO)
```python
from decon_dtn_toolkit.evaluation.shift_eval import ShiftEval
evaluator = ShiftEval(
    model = model,
    label_col="target",
    confounder_col="confounder"
)

print(evaluator.eval(test_series, output_figs=True))

```

## Unittest
```bash
python -m unittest discover
```

## Benchmark various methods
Experimental setting: 
- dataset: SHAC
- $\alpha_{train}$: 0.25
- testsize: 300
![Benchmark on SHAC](assets/shift_eval.png)


## Acknowledgement
This project is built upon
- [DomainBed](https://github.com/facebookresearch/DomainBed) - A PyTorch suite containing benchmark datasets and algorithms for domain generalization - MIT license
- [WILDS](https://github.com/p-lambda/wilds) - A benchmark of in-the-wild distribution shifts spanning diverse data modalities and applications - MIT license
- [SubpopBench](https://github.com/YyzHarry/SubpopBench) - A benchmark of subpopulation shift - MIT license

## Key Contributors (listed alphabetically)
Trevor Cohen

Xiruo Ding

Yongsen Tan

Zhecheng Sheng
