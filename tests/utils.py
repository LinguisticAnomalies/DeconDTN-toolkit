import torch
from decon_dtn_toolkit.utils.train_utils import TextDataset

DEBUG_DATASETS = ["MultiNLI"]
DEBUG_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

def make_minibatches(dataset, batch_size):
    """Test helper to make a minibatches array like train.py"""
    envs = []
    minibatches = []
    domain_names = sorted(dataset.data[dataset.attribute_col].unique())
    
    for domain in domain_names:
        df_domain = dataset.data[dataset.data[dataset.attribute_col] == domain]
        dataset_in = TextDataset(df_domain[dataset.text_col], df_domain[dataset.label_col], DEBUG_MODEL)
        envs.append(dataset_in)
    for env in envs:
        X = torch.stack([env[i][0] for i in range(batch_size)]).cuda()
        y = torch.stack([torch.as_tensor(env[i][1])
            for i in range(batch_size)]).cuda()
        minibatches.append((X, y))
    return minibatches