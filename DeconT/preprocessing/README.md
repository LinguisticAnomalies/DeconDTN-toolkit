# Datasets
## Processing Datasets in This Toolkit

### CivilComments-wilds processing

#### Instructions

1. Download `all_data.csv` from https://www.kaggle.com/c/jigsaw-unintended-bias-in-toxicity-classification/data.


2. Run `python process_labeled.py --root ROOT`, where `ROOT` is where you downloaded `ROOT`. This will create `all_data_with_identities.csv` in the same folder, which is the labeled data used in WILDS.

#### bash
```bash
mkdir civilcomments && cd civilcomments
# Download the dataset to your path
kaggle competitions download -c jigsaw-unintended-bias-in-toxicity-classification
unzip jigsaw-unintended-bias-in-toxicity-classification.zip
# Specify the path as ROOT
python process_labeled.py --root ROOT
```

### MIMIC-Note-subpopbench processing

#### Instructions

1. [Obtain access](https://mimic.mit.edu/docs/gettingstarted/) to the [MIMIC-III Database](https://physionet.org/content/mimiciii/) on PhysioNet. 

2. Download from [physionet](https://physionet.org/content/mimiciii/1.4/).

3. Unzip the files.

4. Run `python preprocess_subpopbench_mimic_note.py --root ROOT`, , where `ROOT` is where you downloaded `ROOT`. This will create `subpopbench_mimicnote.csv` in the same folder, which is the labeled data used in SubpopBench.

#### bash
```bash
mkdir subpopbench_mimic_note && cd subpopbench_mimic_note
# Download from Physionet
wget -r -N -c -np --user YOUR_USER_NAME --ask-password https://physionet.org/files/mimiciii/1.4/ADMISSIONS.csv.gz
wget -r -N -c -np --user YOUR_USER_NAME --ask-password https://physionet.org/files/mimiciii/1.4/ICUSTAYS.csv.gz
wget -r -N -c -np --user YOUR_USER_NAME --ask-password https://physionet.org/files/mimiciii/1.4/NOTEEVENTS.csv.gz
wget -r -N -c -np --user YOUR_USER_NAME --ask-password https://physionet.org/files/mimiciii/1.4/PATIENTS.csv.gz

# Unzip
gunzip -c ./physionet.org/files/mimiciii/1.4/ADMISSIONS.csv.gz > ADMISSIONS.csv
gunzip -c ./physionet.org/files/mimiciii/1.4/ICUSTAYS.csv.gz > ICUSTAYS.csv
gunzip -c ./physionet.org/files/mimiciii/1.4/NOTEEVENTS.csv.gz > NOTEEVENTS.csv
gunzip -c ./physionet.org/files/mimiciii/1.4/PATIENTS.csv.gz > PATIENTS.csv
python preprocess_subpopbench_mimic_note.py --root ROOT
```

### Amazon_Reviews_2018 processing

#### Instructions

1. Download the reviews from [link](https://mcauleylab.ucsd.edu/public_datasets/data/amazon_v2/categoryFiles/Clothing_Shoes_and_Jewelry.json.gz)
and the meta data from [link](https://mcauleylab.ucsd.edu/public_datasets/data/amazon_v2/metaFiles2/meta_Clothing_Shoes_and_Jewelry.json.gz).

2. Unzip the `gz` files.

#### bash
```bash
mkdir amazon_reviews_2018 && cd amazon_reviews_2018
# Download
wget https://mcauleylab.ucsd.edu/public_datasets/data/amazon_v2/categoryFiles/Clothing_Shoes_and_Jewelry.json.gz
wget https://mcauleylab.ucsd.edu/public_datasets/data/amazon_v2/metaFiles2/meta_Clothing_Shoes_and_Jewelry.json.gz
# Unzip
gunzip Clothing_Shoes_and_Jewelry.json.gz
gunzip meta_Clothing_Shoes_and_Jewelry.json.gz
```

### SHAC processing

#### Instructions

1. Fill the [Access Form](https://docs.google.com/forms/d/e/1FAIpQLSfwjnr_yqBTQhmGvpJqNdd01XwdnPEnCuaOGHCNaTH-2kmnvQ/viewform).

### HateSpeech processing

#### Instructions
1. Download from [Dygen](https://raw.githubusercontent.com/bvidgen/Dynamically-Generated-Hate-Speech-Dataset/refs/heads/main/Dynamically%20Generated%20Hate%20Dataset%20v0.2.3.csv) and [WSF](https://github.com/Vicomtech/hate-speech-dataset).


#### bash
```bash
mkdir hatespeech && cd hatespeech
## DynGen
wget https://raw.githubusercontent.com/bvidgen/Dynamically-Generated-Hate-Speech-Dataset/refs/heads/main/Dynamically%20Generated%20Hate%20Dataset%20v0.2.3.csv
## WSF
git clone https://github.com/Vicomtech/hate-speech-dataset.git
```

## Using Datasets in This Toolkit
### Create an Instance of a Dataset
```python
from DeconT.preprocessing import datasets
data_dir = "PATH_TO_Amazon_Reviews_2018"
amazon_reviews = vars(datasets)["Amazon_Reviews_2018"](root=data_dir)
```
or
```python
from DeconT.preprocessing.datasets import Amazon_Reviews_2018
amazon_reviews = Amazon_Reviews_2018(root=data_dir)
```

### Get the Statistics of the Dataset
```python
print(amazon_reviews.py)
print(amazon_reviews.pz)
```
The full property list can be found at 

### Split a Dataframe w/o Sampling Parameters
Split a dataset with specific size. A constraint will be applied to preserve the proportion of train-val-test size if the requested train+val+test split exceeds the length of the dataframe. However, sampling to adjust $P(Y|Z)$ (where $Z$ represents a confounding variable) will **not** be performed. 
```python
# A greedy sampling strategy while preserving the proportion of train-val-test size
train_df, val_df, test_df= amazon_reviews.alpha_split(
    train_size=500,
    validation_size=120,
    test_size=300,
    random_state=2025,
    verbose=True)
```
or you can specify the proportion instead of a sample size
```python
# A greedy sampling strategy while preserving the proportion of train-val-test size
train_df, val_df, test_df= amazon_reviews.alpha_split(
    train_size=0.7,
    validation_size=0.1,
    test_size=0.2,
    random_state=2025,
    verbose=True)
```

### Split a Dataframe w/ Sampling Parameters
With sampling parameters `[n_test_env, alpha_train, alpha_test, py, pz]`, we can 
- Control the marginal distribution $P_{\sim D}(Y)$ and $P_{\sim D}(Z)$ of the dataset 
- Introduce spurious correlations between the confounder $Y$ and the label $Z$ in train and test time to stress test the model.
```python
# A greedy sampling strategy while preserving the proportion of train-val-test size
train_df, val_df, test_df, test_ids = dataset.alpha_split(
    alpha_train=alpha_train,
    train_size=0.7,
    validation_size=0.1,
    test_size=0.2,
    pz=0.5,
    py=0.5,
    random_state=2025,
    verbose=True)
```
* `py: float` controls the marginal distribution of $P_{\sim D}(Y)$. Defaults to $P_{\sim D}(Y)$. 
* `pz: float` controls the marginal distribution of $P_{\sim D}(Z)$. Defaults to $P_{\sim D}(Z)$.
* `alpha_train: float` controls the strength of the spurious correlation in the training set. Defaults to $\alpha_{\sim D}$.
* `n_test_envs: int` controls the number of test dataframes by speficying. Defaults to 10. 
* `alpha_test: Union[float, List[float]]` controls the strength of the spurious correlation in the test set. If `alpha_test` and `n_test_envs` are not defined, it will create a default test series.

`alpha_split()` returns a train dataframe, a validation dataframe, a test dataframe, and a series of test ids `[n_test_envs, n_test_samples]` corresponding to different strength of spurious correlation. Subset with different strength of spurious correlation can be access via
```python
for test_id in test_ids:
    print(test_df.loc[test_id])
```

### Use an Alternative Attribute/Label
You can either specify the alternative attribute/label in instance creation or modify the property of the dataclass.
```python
from DeconT.preprocessing.datasets import CivilComments

# Specify in instance creation 
civilcomments = CivilComments(root=data_dir, attribute_col='male')
print(civilcomments.pz)

# Get the availabel columns in the dataframe
print(civilcomments.data.columns)

# Modify the property of the dataclass
civilcomments.attribute_col = 'black'
print(civilcomments.pz)
```

## Extending Datasets in This Toolkit
### Init with A Dataframe
Simply init `ProvenanceShiftDataset` with a dataframe to use an arbitrary dataframe in this toolkit
```python
from DeconT.preprocessing.datasets import ProvenanceShiftDataset
my_dataset = ProvenanceShiftDataset(data=my_df, text_col='a', attribute_col='b', label_col='c')
print(my_dataset.attribute_label_cnt)
```

### Add a Data Class
To add your dataset to this toolkit, you need to 
- Create a subclass of `ProvenanceShiftDataset` in `DeconT.preprocessing.datasets`
- Define the default `[text_col, attribute_col, label_col, id_col]`
- Overwrite `_process`, which returns a processed dataframe as the `data` property of the subclass. **The attributes and labels should be binarized**.
- You can add additional parameters and access them via `kwargs`.
```python
class YOUR_DATASET(ProvenanceShiftDataset):
    def __init__(self, text_col: str = 'YOUR_TEXT_COL', 
                    attribute_col: str = 'YOUR_ATTRIBUTE_COL', 
                    label_col: str = 'YOUR_LABEL_COL', 
                    id_col: str = "YOUR_ID_COL, 
                    **kwargs):
        self.kwargs = kwargs
        super().__init__(text_col, attribute_col, label_col, id_col, **kwargs)

    # pass **kwargs
    def _process(self, **kwargs):
        df = self.your_load_process(kwargs["root"])
        return df
```
