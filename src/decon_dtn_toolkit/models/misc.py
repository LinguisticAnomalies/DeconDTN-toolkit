import torch
from torchmetrics.classification import CalibrationError, F1Score, Accuracy, AveragePrecision
from typing import List, Dict, Optional, Callable
import numpy as np
import hashlib
import sys
from collections import OrderedDict
from numbers import Number
import operator

class Tee:
    def __init__(self, fname, mode="a"):
        self.stdout = sys.stdout
        self.file = open(fname, mode)

    def write(self, message):
        self.stdout.write(message)
        self.file.write(message)
        self.flush()

    def flush(self):
        self.stdout.flush()
        self.file.flush()

def seed_hash(*args):
    """
    Derive an integer hash from all args, for use as a random seed.
    """
    args_str = str(args)
    return int(hashlib.md5(args_str.encode("utf-8")).hexdigest(), 16) % (2**31)


def tokenize_and_stack(x, tokenizer, **kwargs):
    '''
    Tokenize a batch of string and convert BatchEncoding to a stacked tensor.
    '''
    def encode(texts, tokenizer_params):
        encoded = tokenizer(
            texts,
            **tokenizer_params
        )
        input_ids = encoded['input_ids'].unsqueeze(-1)      # (B, 256, 1)
        attention_mask = encoded['attention_mask'].unsqueeze(-1)  # (B, 256, 1)
        return torch.cat([input_ids, attention_mask], dim=-1).squeeze()     # (B, 256, 2)

    # Default tokenizer params
    tokenizer_params = {
        "padding": "max_length",
        "truncation": True,
        "max_length": 256,
        "return_tensors": "pt"
    }
    tokenizer_params.update(kwargs)

    if all(isinstance(s, str) for s in x):
        x = encode(x, tokenizer_params)  # (B, 256, 2)
    else:
        x = torch.cat(
            [encode(group, tokenizer_params).unsqueeze(1) for group in x],  # (B, 1, 256, 2)
            dim=1                                          # concat over group dimension
        ).squeeze()    # (B, G, 256, 2)
    
    return x

def get_metrics(logits: List[float], 
                          labels: List[int], 
                          attributes: List[int], 
                          num_classes: int, 
                          subset_name: str, 
                          loader_names: List[str], 
                          device: str, 
                          ids: Optional[List[int]]= None
                          ) -> Dict:
    '''
    Calculate the micro-averged, macro-averaged, attribute specific, worst-group metrics across attributes.
    
    Args:
        logits (List[float]): The list of logits
        labels (List[int]): The list of labels
        attributes (List[int]): The list of attribute/domains
        num_classes (int): The number of classes/labels.
        subset_name (str): Key prefix of micro amd macro metrics. Example: subset_name +'_acc_micro'.
        loader_names (List[str]): Key prefix of attribute specific metrics. Example: loader_names[i] + '_acc'
        device (str): CUDA device.
        ids (List[int], optional): The index of included samples
    Returns:
        Dict: a dictionary containing micro-averged, macro-averaged, attribute specific, worst-group metrics across attributes
    Note:
        If ids is provided, only indexed samples are included in metrics caculation
    '''
    if ids is None:
        ids = np.arange(len(labels)).ravel()
    else:
        ids = np.array(ids)
    with torch.no_grad():
        results = {}
            
        all_logits = logits[ids].to(device)
        all_preds = all_logits.argmax(1)
        all_labels = labels[ids].to(device)
        all_attributes = attributes[ids]
        
        if num_classes <= 2:
            accuracy = Accuracy(task='binary').to(device)
            f1 = F1Score(task='binary').to(device)
            ece = CalibrationError(task='binary', n_bins=2, norm='l1').to(device)
            auprc = AveragePrecision(task="binary").to(device)
            all_logits = all_logits[:, 1]
        else:
            accuracy = Accuracy(task='multiclass', num_classes=num_classes).to(device)
            f1 = F1Score(task='multiclass', num_classes=num_classes, average='macro').to(device)
            ece = CalibrationError(task='multiclass', num_classes=num_classes, n_bins=num_classes, norm='l1').to(device)
            auprc = AveragePrecision(task="multiclass", num_classes=num_classes, average='macro').to(device)
        
        # micro-averged
        acc_micro = accuracy(all_preds, all_labels).item()
        f1_micro = f1(all_preds, all_labels).item()
        ece_micro = ece(all_logits, all_labels).item()
        auprc_micro = auprc(all_logits, all_labels).item()

        acc_group = [accuracy(all_preds[all_attributes==att], all_labels[all_attributes==att]).item() for att in np.unique(all_attributes)]
        for i, acc in enumerate(acc_group):
            results[loader_names[i] + '_acc'] = acc
        f1_group = [f1(all_preds[all_attributes==att], all_labels[all_attributes==att]).item() for att in np.unique(all_attributes)]
        for i, f1 in enumerate(f1_group):
            results[loader_names[i] + '_f1'] = f1
        ece_group = [ece(all_logits[all_attributes==att], all_labels[all_attributes==att]).item() for att in np.unique(all_attributes)]
        for i, ece in enumerate(ece_group):
            results[loader_names[i] + '_ece'] = ece
        auprc_group = [auprc(all_logits[all_attributes==att] , all_labels[all_attributes==att]).item() for att in np.unique(all_attributes)]
        for i, auprc in enumerate(auprc_group):
            results[loader_names[i] + '_auprc'] = auprc

        # group macro-averged
        acc_macro = np.mean(acc_group)
        f1_macro = np.mean(f1_group)
        ece_macro = np.mean(ece_group)
        auprc_macro = np.mean(auprc_group)

        # worst group
        acc_worst = np.min(acc_group)
        f1_worst = np.min(f1_group)
        ece_worst = np.min(ece_group)
        auprc_worst = np.min(auprc_group)
        
        results[subset_name +'_acc_micro'] = acc_micro
        results[subset_name +'_f1_micro'] = f1_micro
        results[subset_name + '_ece_micro'] = ece_micro
        results[subset_name +'_auprc_micro'] = auprc_micro

        results[subset_name +'_acc_macro'] = acc_macro
        results[subset_name +'_f1_macro'] = f1_macro
        results[subset_name +'_ece_macro'] = ece_macro
        results[subset_name +'_auprc_macro'] = auprc_macro

        results[subset_name +'_acc_worst'] = acc_worst
        results[subset_name +'_f1_worst'] = f1_worst
        results[subset_name +'_ece_worst'] = ece_worst
        results[subset_name +'_auprc_worst'] = auprc_worst

    return results

def get_prediction(network, loader, device):
    all_logits = []
    all_labels = []
    network.eval()
    with torch.no_grad():
        for x, label in loader:
            x = x.to(device)
            p = network.predict(x)
            all_logits.append(p)
            all_labels.append(label)
    network.train()
    all_logits = torch.cat(all_logits, dim=0)
    all_labels = torch.cat(all_labels, dim=0)
    return all_logits, all_labels

def evaluate(algorithm,
              loaders, 
              device, 
              num_classes, 
              subset_name, 
              loader_names,
              attribute_prediction: bool = False,
              attributes: List = None,
              sample_ids:List = None):
    """
    Evaluate a given algorithm on specified data loaders and compute metrics.
    This function handles both single and multiple data loaders, computing predictions
    and metrics for each. It supports attribute prediction mode where labels and 
    attributes are swapped, and can compute metrics for specific sample IDs.
    Args:
        algorithm: The algorithm/model to evaluate
        loaders: Either a single data loader or a list of data loaders
        device: The device to run evaluation on (e.g., 'cuda' or 'cpu')
        num_classes: Number of classes in the classification task
        subset_name: Name of the subset being evaluated
        loader_names: Names of the data loaders for metric reporting
        attribute_prediction: If True, swaps labels and attributes for evaluation
        attributes: List of attributes corresponding to the single loader case
        sample_ids: List of sample IDs to compute metrics for (optional)
    Returns:
        Dict: Dictionary containing evaluation metrics
    Note:
        When loaders is a list, each loader's predictions are concatenated and 
        attributes are assigned based on loader index. When loaders is a single
        loader, attributes must be provided.
    """
    # Get logits and labels
    if isinstance(loaders, List):
        # List of loaders w/o an attribute list
        all_label, all_logits, all_attribute = [], [], []
        for env_i, loader in enumerate(loaders):
            logits, labels = get_prediction(algorithm, loader, device)
            all_logits.append(logits)
            all_label.append(labels)
            all_attribute.extend([env_i for _ in range(len(logits))])
        all_attribute = torch.tensor(all_attribute)
        all_logits = torch.cat(all_logits, dim=0)
        all_label = torch.cat(all_label, dim=0)
    else:
        # One single loader w/ an attribute list
        assert attributes is not None
        all_logits, all_label = get_prediction(algorithm, loaders, device)
        all_attribute = torch.tensor(attributes)
    
    if attribute_prediction:
        # swap attributes and labels
        tmp = all_attribute
        all_attribute = all_label
        all_label = tmp
    
    if not sample_ids:
        results =  get_metrics(logits=all_logits, 
                                labels=all_label, 
                                attributes=all_attribute, 
                                num_classes=num_classes,
                                subset_name=subset_name,
                                loader_names=loader_names,
                                ids=sample_ids,
                                device=device)
    else:
        # Input a list of sample IDs
        assert len(loader_names) == len(sample_ids)
        results = {}
        for i, ids in enumerate(sample_ids):
            result_i = get_metrics(ids=ids, 
                                        logits=all_logits, 
                                        labels=all_label, 
                                        attributes=all_attribute, 
                                        num_classes=num_classes,
                                        subset_name=subset_name + str(i),
                                        loader_names=loader_names[i],
                                        device=device)
            results.update(result_i)
    return results

def print_row(row, colwidth=10, latex=False):
    if latex:
        sep = " & "
        end_ = "\\\\"
    else:
        sep = "  "
        end_ = ""

    def format_val(x):
        if np.issubdtype(type(x), np.floating):
            x = "{:.3f}".format(x)
        return str(x).ljust(colwidth)[:colwidth]
    print(sep.join([format_val(x) for x in row]), end_)


class _InfiniteSampler(torch.utils.data.Sampler):
    """Wraps another Sampler to yield an infinite stream."""
    def __init__(self, sampler):
        self.sampler = sampler

    def __iter__(self):
        while True:
            for batch in self.sampler:
                yield batch

class InfiniteDataLoader:
    def __init__(self, dataset, weights, batch_size, num_workers):
        super().__init__()

        if weights is not None:
            sampler = torch.utils.data.WeightedRandomSampler(weights,
                replacement=True,
                num_samples=batch_size)
        else:
            sampler = torch.utils.data.RandomSampler(dataset,
                replacement=True)

        if weights == None:
            weights = torch.ones(len(dataset))

        batch_sampler = torch.utils.data.BatchSampler(
            sampler,
            batch_size=batch_size,
            drop_last=True)

        self._infinite_iterator = iter(torch.utils.data.DataLoader(
            dataset,
            num_workers=num_workers,
            batch_sampler=_InfiniteSampler(batch_sampler)
        ))

    def __iter__(self):
        while True:
            yield next(self._infinite_iterator)

    def __len__(self):
        raise ValueError


class FastDataLoader:
    """DataLoader wrapper with slightly improved speed by not respawning worker
    processes at every epoch."""
    def __init__(self, dataset, batch_size, num_workers):
        super().__init__()

        batch_sampler = torch.utils.data.BatchSampler(
            torch.utils.data.RandomSampler(dataset, replacement=False),
            batch_size=batch_size,
            drop_last=False
        )

        self._infinite_iterator = iter(torch.utils.data.DataLoader(
            dataset,
            num_workers=num_workers,
            batch_sampler=_InfiniteSampler(batch_sampler)
        ))

        self._length = len(batch_sampler)

    def __iter__(self):
        for _ in range(len(self)):
            yield next(self._infinite_iterator)

    def __len__(self):
        return self._length
    
class ParamDict(OrderedDict):
    """Code adapted from https://github.com/Alok/rl_implementations/tree/master/reptile.
    A dictionary where the values are Tensors, meant to represent weights of
    a model. This subclass lets you perform arithmetic on weights directly."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, *kwargs)

    def _prototype(self, other, op):
        if isinstance(other, Number):
            return ParamDict({k: op(v, other) for k, v in self.items()})
        elif isinstance(other, dict):
            return ParamDict({k: op(self[k], other[k]) for k in self})
        else:
            raise NotImplementedError

    def __add__(self, other):
        return self._prototype(other, operator.add)

    def __rmul__(self, other):
        return self._prototype(other, operator.mul)

    __mul__ = __rmul__

    def __neg__(self):
        return ParamDict({k: -v for k, v in self.items()})

    def __rsub__(self, other):
        # a- b := a + (-b)
        return self.__add__(other.__neg__())

    __sub__ = __rsub__

    def __truediv__(self, other):
        return self._prototype(other, operator.truediv)
    
def random_pairs_of_minibatches(minibatches):
    perm = torch.randperm(len(minibatches)).tolist()
    pairs = []

    for i in range(len(minibatches)):
        j = i + 1 if i < (len(minibatches) - 1) else 0

        xi, yi = minibatches[perm[i]][0], minibatches[perm[i]][1]
        xj, yj = minibatches[perm[j]][0], minibatches[perm[j]][1]

        min_n = min(len(xi), len(xj))

        pairs.append(((xi[:min_n], yi[:min_n]), (xj[:min_n], yj[:min_n])))

    return pairs

def sort_key(x):
    if 'train' in str(x) or 'val' in str(x):
        if '_b' in str(x):
            priority = 1
        else:
            priority = 0
    else:
        if '_b' in str(x):
            priority = 3
        else:
            priority = 2
    return (priority, str(x))

def track_layers(model, n: int = -1, classifier: bool = True, emb: bool = True):
    """
    Args:
        model: The Sequential model (featurizer + classifier)
        n: Number of top encoder layers to include (from the end). -1 for all.
        classifier: Include the 'classifier' block parameters.
        emb: Include the 'embeddings' parameters inside the featurizer.
    """
    named_params = list(model.named_parameters())
    selected_params = []
    
    # 1. Identify all encoder layers present in the featurizer
    # We look for the pattern "featurizer...layer.X."
    layer_indices = set()
    for name, _ in named_params:
        if "featurizer" in name and ".layer." in name:
            # Extract the digit after '.layer.'
            parts = name.split(".layer.")
            if len(parts) > 1:
                idx = int(parts[1].split(".")[0])
                layer_indices.add(idx)
    
    sorted_layers = sorted(list(layer_indices))
    total_layers = len(sorted_layers)
    
    # Determine which layer indices to keep based on n
    if n == -1:
        keep_indices = sorted_layers
    else:
        # Get the last n indices
        keep_indices = sorted_layers[-n:] if n > 0 else []

    # 2. Filter parameters
    for name, param in named_params:
        # Handle Embeddings
        if emb and "embeddings" in name:
            selected_params.append(name)
            continue
            
        # Handle Encoder Layers
        if ".layer." in name:
            parts = name.split(".layer.")
            idx = int(parts[1].split(".")[0])
            if idx in keep_indices:
                selected_params.append(name)
            continue
            
        # Handle Classifier
        if classifier and name.startswith("classifier"):
            selected_params.append(name)
            continue
            
        # Handle Pooler (Optional: often treated as part of the 'top' of the featurizer)
        if n != 0 and "pooler" in name:
            selected_params.append(name)

    return selected_params