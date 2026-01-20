import numpy as np
from typing import List, Union
import decon_dtn_toolkit.models.misc as misc
from torch.utils.data import Dataset
from transformers import AutoTokenizer
import numpy as np
import pandas as pd

class Textdataset(Dataset):
    def __init__(self, texts: Union[List[str], np.array], labels, tokenizer, new_token=None, **kwargs):
        self.kwargs = kwargs
        self.labels = np.array(labels, dtype=int)
        texts = pd.DataFrame(texts).reset_index(drop=True)
        for c in texts.columns:
            texts[c] = texts[c].astype('string')

        self.texts = texts
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer)

        if new_token is not None:
            self.tokenizer.add_tokens(new_token)
        if not self.tokenizer.pad_token:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts.iloc[idx].tolist()
        text = misc.tokenize_and_stack(text, self.tokenizer, **self.kwargs)
        return text, self.labels[idx]

def get_attribute_label_cnt(data: pd.DataFrame, attribute_col: str, label_col: str) -> np.array:
        n_attribute = len(data[attribute_col].unique())
        n_label = len(data[attribute_col].unique())
        attribute_label_cnt = np.zeros((n_attribute, n_label))
        for attribute in sorted(data[attribute_col].unique()):
            for label in sorted(data[label_col].unique()):
                attribute_label_cnt[attribute][label] = len(
                    data[(data[attribute_col] == attribute) & (data[label_col] == label)])
        return attribute_label_cnt

def rebalance_attribute_label_distribution(
    data: pd.DataFrame,
    attribute_col: str,
    label_col: str,
    mode: str = "down_sampling"
) -> pd.DataFrame:
    assert mode in {"up_sampling", "down_sampling"}

    cnt = get_attribute_label_cnt(data, attribute_col, label_col)
    non_zero_cnt = cnt[cnt > 0]

    target = int(non_zero_cnt.max()) if mode == "up_sampling" else int(non_zero_cnt.min())

    balanced_chunks = []

    for attr in sorted(data[attribute_col].unique()):
        for lab in sorted(data[label_col].unique()):
            subset = data[
                (data[attribute_col] == attr) &
                (data[label_col] == lab)
            ]
            if len(subset) == 0:
                continue
            if mode == "up_sampling":
                sampled = subset.sample(n=target, replace=True)
            else:
                sampled = subset.sample(n=target, replace=False)
            balanced_chunks.append(sampled)

    balanced_data = pd.concat(balanced_chunks, ignore_index=True)
    return balanced_data

def concat_balanced_subset(
    data: pd.DataFrame,
    attribute_col: str,
    label_col: str,
) -> pd.DataFrame:
    data_balanced = rebalance_attribute_label_distribution(data, attribute_col, label_col, "down_sampling")
    data_balanced[attribute_col] = data_balanced[attribute_col].apply(lambda x: str(x) + '_b')
    return pd.concat([data, data_balanced])