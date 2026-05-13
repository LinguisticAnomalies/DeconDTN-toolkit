# DeconDTN-Toolkit
<div align="center">
  <img src="assets/icon.png" />
</div>

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)
![PyPI - Python Version](https://img.shields.io/pypi/pyversions/decon-dtn-toolkit?pypiBaseUrl=https%3A%2F%2Fpypi.org)
![PyPI - Version](https://img.shields.io/pypi/v/decon-dtn-toolkit?pypiBaseUrl=https%3A%2F%2Fpypi.org)
![CI](https://img.shields.io/github/actions/workflow/status/LinguisticAnomalies/DeconDTN-toolkit/ci.yml?logo=github&label=CI)
![Docs](https://img.shields.io/github/actions/workflow/status/LinguisticAnomalies/DeconDTN-toolkit/docs.yml?logo=github&label=Docs)


DeconDTN Toolkit is a PyTorch suite containing benchmark datasets and algorithms for confounding effects in text classification.

[**[Docs]**](https://LinguisticAnomalies.github.io/DeconDTN-toolkit)

### Features
If a dataset is drawn from two different sources, one may be enriched for the outcome of interest (i.e. 
$P(Y \mid \text{source1}) \neq P(Y \mid \text{source2})$
). In this situation a model may learn to recognize the data source, and make predictions in accordance with their class distribution, rather than on the basis of relevant features. This scenario, which we refer to as **provenance shift**, was the primary motivating use case for the development of the DeconDTN toolkit, though the same evaluation framework and methods of mitigation can apply to other confounding variables also.
- An **evaluation framework** for assessment of robustness to confounding shifts in which the proportion of positive examples changes with a confounding variable. 
- A range of [**algorithms**](src/decon_dtn_toolkit/algorithms.py) with the potential to mitigate for confounding shift 
- A range of [**benchmark datasets**](src/decon_dtn_toolkit/datasets.py) to evaluate performance. 

### Available Algorithms

The [**currently available algorithms**](src/decon_dtn_toolkit/algorithms.py) are:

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
* Task Arithmetic for Provenance Effect Reduction (**TAPER**, [Ding et al., 2025](https://www.sciencedirect.com/science/article/pii/S1532046425000875))
* Dominance-Aligned Polarized Provenance Effect Reduction (**DAPPER**, [Ding et al., 2025](https://www.sciencedirect.com/science/article/pii/S1532046425000875))

Send us a PR to add your algorithm! Our implementations use the hyper-parameter grids [described here](src/decon_dtn_toolkit//hparams_registry.py).

### Available Datasets

The [**currently available datasets**](src/decon_dtn_toolkit/datasets.py) are:

* CivilComments ([Borkan et al., 2019](https://arxiv.org/abs/1903.04561)) from the [WILDS benchmark](https://arxiv.org/abs/2012.07421)
* MultiNLI ([Williams et al., 2017](https://arxiv.org/abs/1704.05426))
* MIMICNotes ([Johnson et al., 2016](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4878278/)) from the [SubpopBench](https://arxiv.org/abs/2302.12254)
* AmazonReviews ([Ni et al., 2019](https://aclanthology.org/D19-1018/)) from [Veith et al., 2021](https://arxiv.org/abs/2106.00545)
* SHAC [(Lybarger et al., 2021](https://www.sciencedirect.com/science/article/pii/S1532046420302598))
* HateSpeech ([Vidgen et al., 2021](https://aclanthology.org/2021.acl-long.132) & [Gibert et al., 2018](https://arxiv.org/abs/1809.04444)) from [Ding et al., 2023](https://arxiv.org/abs/2312.05435)


## Installation

### Prerequisites
- Ubuntu 18.04 or higher
- CUDA 11.8 or higher
- Python 3.10 or higher
- pip

### Python Package
```bash
pip install decon-dtn-toolkit
```
#### uv
```bash
# cd ./YOUR_PROJECT_DIR
uv init
uv add decon-dtn-toolkit
```

### From source

#### uv
```bash
git clone https://github.com/LinguisticAnomalies/DeconDTN-toolkit && cd ./DeconDTN-toolkit
uv sync
```

#### conda
```bash
git clone https://github.com/LinguisticAnomalies/DeconDTN-toolkit && cd ./DeconDTN-toolkit
conda create -n dedtn-tool python=3.11
conda activate dedtn-tool
pip install -e . # Install the package in editable mode
```

#### venv (Python Built-in)
```bash
git clone https://github.com/LinguisticAnomalies/DeconDTN-toolkit && cd ./DeconDTN-toolkit
python -m venv dedtn-env
source dedtn-env/bin/activate
pip install -e .
```

### Verify Installation
After activating your chosen environment, you can verify the installation with:
```bash
python -c "import decon_dtn_toolkit; print('DeconDTN-Toolkit installed successfully')"
``` 

## Quick Start
To train `DANN` on the `Amazon_Reviews` dataset
```python
from decon_dtn_toolkit import datasets
from decon_dtn_toolkit.trainer import TrainConfig, Trainer

data_dir = "PATH_TO_Amazon_Reviews_2018"
amazon_reviews = vars(datasets)["Amazon_Reviews_2018"](root=data_dir)
config = TrainConfig(algorithm='DANN')
model = Trainer(dataset=dataset, config=config)
model.train()
```

## For Developer

```bash
# Install in editable mode (recommended for development)
uv pip install -e .

# Run all tests
just test

# Run a specific test file
just test tests/models/test_algorithms.py

# Run linting with ruff
uv run ruff check . --fix

# Format code
uv run ruff format .

# Type checking with ty
just type-check

# Run QA (format + lint + type check + test)
just qa

# Build package
just build

# Run tests with coverage
just coverage
```

Currently the project is built upon cu118. To upgrade the torch cuda version, follow the [instruction](https://docs.astral.sh/uv/guides/integration/pytorch/#installing-pytorch)
```bash
# pyproject.toml
[[tool.uv.index]]
name = "pytorch-cu118"
url = "https://download.pytorch.org/whl/cu118"
explicit = true

[tool.uv.sources]
torch = [
  { index = "pytorch-cu118", marker = "sys_platform == 'linux' or sys_platform == 'win32'" },
]
torchvision = [
  { index = "pytorch-cu118", marker = "sys_platform == 'linux' or sys_platform == 'win32'" },
]
```

## Acknowledgement
This project is built upon

- [cookiecutter-pypackage](https://github.com/audreyfeldroy/cookiecutter-pypackage) - Cookiecutter template for a Python package with production-ready CI and automated PyPI publishing - MIT license
- [DomainBed](https://github.com/facebookresearch/DomainBed) - A PyTorch suite containing benchmark datasets and algorithms for domain generalization in computer vision - MIT license
- [WILDS](https://github.com/p-lambda/wilds) - A benchmark of in-the-wild distribution shifts spanning diverse data modalities and applications - MIT license
- [SubpopBench](https://github.com/YyzHarry/SubpopBench) - A benchmark of subpopulation shift - MIT license


## Citation
Below are citations of the DeconDTN line of work.
```bib
@inproceedings{ding2024backdoor,
  title={Backdoor adjustment of confounding by provenance for robust text classification of multi-institutional clinical notes},
  author={Ding, Xiruo and Sheng, Zhecheng and Yeti{\c{s}}gen, Meliha and Pakhomov, Serguei and Cohen, Trevor},
  booktitle={AMIA Annual Symposium Proceedings},
  volume={2023},
  pages={923},
  year={2024}
}
@article{ding2025tailoring,
  title={Tailoring task arithmetic to address bias in models trained on multi-institutional datasets},
  author={Ding, Xiruo and Sheng, Zhecheng and Hur, Brian and Tauscher, Justin and Ben-Zeev, Dror and Yeti{\c{s}}gen, Meliha and Pakhomov, Serguei and Cohen, Trevor},
  journal={Journal of Biomedical Informatics},
  pages={104858},
  year={2025},
  publisher={Elsevier}
}
@inproceedings{sheng2025mitigating,
  title={Mitigating confounding in speech-based dementia detection through weight masking},
  author={Sheng, Zhecheng and Ding, Xiruo and Hur, Brian and Li, Changye and Cohen, Trevor and Pakhomov, Serguei VS},
  booktitle={Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)},
  pages={10419--10434},
  year={2025}
}
@misc{sheng2026promptsinteractassessingprompt,
      title={When Prompts Interact: Assessing Prompt Arithmetic for Deconfounding under Distribution Shift}, 
      author={Zhecheng Sheng and Yongsen Tan and Xiruo Ding and Trevor Cohen and Serguei Pakhomov},
      year={2026},
      eprint={2605.03096},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2605.03096}, 
}
@misc{tan2026decondtntoolkitlibraryevaluationenhancement,
      title={DeconDTN-Toolkit: A Library for Evaluation and Enhancement of Robustness to Provenance Shift}, 
      author={Yongsen Tan and Zhecheng Sheng and Xiruo Ding and Serguei V. S. Pakhomov and Trevor Cohen},
      year={2026},
      eprint={2605.11237},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2605.11237}, 
}
```

## Key Contributors (listed alphabetically)
Serguei Pakhomov

Trevor Cohen

Xiruo Ding

Yongsen Tan

Zhecheng Sheng
