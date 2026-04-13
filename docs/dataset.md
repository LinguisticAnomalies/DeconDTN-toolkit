## Using Datasets in This Toolkit
### Create an Instance of a Dataset
```python
from decon_dtn_toolkit import datasets
data_dir = "PATH_TO_Amazon_Reviews_2018"
amazon_reviews = vars(datasets)["Amazon_Reviews_2018"](root=data_dir)
```
or
```python
from decon_dtn_toolkit.datasets import Amazon_Reviews_2018
amazon_reviews = Amazon_Reviews_2018(root=data_dir)
```

### Get the Statistics of the Dataset
```python
print(amazon_reviews.py)
print(amazon_reviews.pz)
```
The full property list can be found at `decon_dtn_toolkit.datasets.ProvenanceShiftDataset`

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
from decon_dtn_toolkit.data.datasets import CivilComments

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
from decon_dtn_toolkit.data.datasets import ProvenanceShiftDataset
my_dataset = ProvenanceShiftDataset(data=my_df, text_col='a', attribute_col='b', label_col='c')
print(my_dataset.attribute_label_cnt)
```

### Add a Data Class
To add your dataset to this toolkit, you need to 
- Create a subclass of `ProvenanceShiftDataset` in `decon_dtn_toolkit.datasets`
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