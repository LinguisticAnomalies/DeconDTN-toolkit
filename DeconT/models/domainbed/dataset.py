import numpy as np
from typing import List, Union
import DeconT.models.domainbed.misc as misc
from torch.utils.data import Dataset
from transformers import AutoTokenizer
import numpy as np
import pandas as pd

class Textdataset(Dataset):
    def __init__(self, texts: Union[List[str], np.array], labels, tokenizer, new_token=None):
        self.labels = np.array(labels, dtype=int)
        texts = pd.DataFrame(texts)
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
        text = self.texts.iloc[idx, :].tolist()
        text = misc.tokenize_and_stack(text, self.tokenizer)
        return text, self.labels[idx]