import logging

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from torchmetrics.classification import Accuracy, AveragePrecision, CalibrationError, F1Score
from transformers import AutoTokenizer

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-5s %(message)s", datefmt="%Y/%m/%d %H:%M:%S")
logger = logging.getLogger(__name__)


class _InfiniteSampler(torch.utils.data.Sampler):
    """Wraps another Sampler to yield an infinite stream."""

    def __init__(self, sampler):
        self.sampler = sampler

    def __iter__(self):
        while True:
            yield from self.sampler


class InfiniteDataLoader:
    """An Infinite DataLoader"""

    def __init__(self, dataset, weights, batch_size, num_workers):
        super().__init__()

        if weights is None and len(dataset) < batch_size:
            # with drop_last=True no batch could ever be formed and iteration would hang forever
            raise ValueError(
                f"Training split has {len(dataset)} samples, fewer than batch_size={batch_size}. "
                "Reduce batch_size or enlarge the split."
            )

        if weights is not None:
            sampler = torch.utils.data.WeightedRandomSampler(weights, replacement=True, num_samples=batch_size)
        else:
            sampler = torch.utils.data.RandomSampler(dataset, replacement=True)

        if weights is None:
            weights = torch.ones(len(dataset))

        batch_sampler = torch.utils.data.BatchSampler(sampler, batch_size=batch_size, drop_last=True)

        self._infinite_iterator = iter(
            torch.utils.data.DataLoader(dataset, num_workers=num_workers, batch_sampler=_InfiniteSampler(batch_sampler))
        )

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
            torch.utils.data.RandomSampler(dataset, replacement=False), batch_size=batch_size, drop_last=False
        )

        self._infinite_iterator = iter(
            torch.utils.data.DataLoader(dataset, num_workers=num_workers, batch_sampler=_InfiniteSampler(batch_sampler))
        )

        self._length = len(batch_sampler)

    def __iter__(self):
        for _ in range(len(self)):
            yield next(self._infinite_iterator)

    def __len__(self):
        return self._length


def sort_key(x):
    """Sort key for result table display.

    Keys are ordered by (priority, string):

    - priority 0: train/val keys without "_b" (native train/val metrics)
    - priority 1: train/val keys with "_b" (balanced subset metrics)
    - priority 2: other keys without "_b"
    - priority 3: other keys with "_b"

    This ensures train/val results appear before test results,
    and native results appear before balanced-subset results.
    """
    if "train" in str(x) or "val" in str(x):
        priority = 1 if "_b" in str(x) else 0
    else:
        priority = 3 if "_b" in str(x) else 2
    return (priority, str(x))


def tokenize_and_stack(x, tokenizer, **kwargs):
    """
    Tokenize a batch of string and convert BatchEncoding to a stacked tensor.
    """

    def encode(texts, tokenizer_params):
        encoded = tokenizer(texts, **tokenizer_params)
        input_ids = encoded["input_ids"].unsqueeze(-1)  # (B, 256, 1)
        attention_mask = encoded["attention_mask"].unsqueeze(-1)  # (B, 256, 1)
        # (B, 256, 2)
        return torch.cat([input_ids, attention_mask], dim=-1).squeeze()

    # Default tokenizer params
    tokenizer_params = {"padding": "max_length", "truncation": True, "max_length": 256, "return_tensors": "pt"}
    tokenizer_params.update(kwargs)

    if all(isinstance(s, str) for s in x):
        x = encode(x, tokenizer_params)  # (B, 256, 2)
    else:
        x = torch.cat(
            [encode(group, tokenizer_params).unsqueeze(1) for group in x],  # (B, 1, 256, 2)
            dim=1,  # concat over group dimension
        ).squeeze()  # (B, G, 256, 2)

    return x


class TextDataset(Dataset):
    """A simple torch Dataset for text"""

    def __init__(self, texts: list[str] | np.ndarray, labels, tokenizer, **kwargs):
        self.kwargs = kwargs
        self.labels = np.array(labels, dtype=int)
        text_df = pd.DataFrame(texts).reset_index(drop=True)
        for c in text_df.columns:
            text_df[c] = text_df[c].astype("string")

        self.texts = text_df
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer, **kwargs)

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):
        text = self.texts.iloc[index].tolist()
        text = tokenize_and_stack(text, self.tokenizer, **self.kwargs)
        return text, self.labels[index]


def get_metrics(
    logits: torch.Tensor,
    labels: torch.Tensor,
    attributes: torch.Tensor,
    num_classes: int,
    subset_name: str,
    loader_names: list[str],
    device: str,
    ids: list[int] | np.ndarray | None = None,
) -> dict:
    """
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
        Dict: a dictionary containing micro-averged, macro-averaged, attribute specific,
        worst-group metrics across attributes

    Note:
        If ids is provided, only indexed samples are included in metrics caculation
    """
    if ids is None:
        idx = np.arange(len(labels)).ravel()
    else:
        idx = np.array(ids)
    with torch.no_grad():
        results = {}

        all_logits = logits[idx].to(device)
        all_preds = all_logits.argmax(1)
        all_labels = labels[idx].to(device)
        all_attributes = attributes[idx]

        if num_classes <= 2:
            accuracy = Accuracy(task="binary").to(device)
            f1 = F1Score(task="binary").to(device)
            ece = CalibrationError(task="binary", n_bins=2, norm="l1").to(device)
            auprc = AveragePrecision(task="binary").to(device)
            all_logits = all_logits[:, 1]
        else:
            accuracy = Accuracy(task="multiclass", num_classes=num_classes).to(device)
            f1 = F1Score(task="multiclass", num_classes=num_classes, average="macro").to(device)
            ece = CalibrationError(task="multiclass", num_classes=num_classes, n_bins=num_classes, norm="l1").to(device)
            auprc = AveragePrecision(task="multiclass", num_classes=num_classes, average="macro").to(device)

        # micro-averged
        acc_micro = accuracy(all_preds, all_labels).item()
        f1_micro = f1(all_preds, all_labels).item()
        ece_micro = ece(all_logits, all_labels).item()
        auprc_micro = auprc(all_logits, all_labels).item()

        acc_group = [
            accuracy(all_preds[all_attributes == att], all_labels[all_attributes == att]).item()
            for att in np.unique(all_attributes)
        ]
        for i, acc in enumerate(acc_group):
            results[loader_names[i] + "_acc"] = acc
        f1_group = [
            f1(all_preds[all_attributes == att], all_labels[all_attributes == att]).item()
            for att in np.unique(all_attributes)
        ]
        for i, f1 in enumerate(f1_group):
            results[loader_names[i] + "_f1"] = f1
        ece_group = [
            ece(all_logits[all_attributes == att], all_labels[all_attributes == att]).item()
            for att in np.unique(all_attributes)
        ]
        for i, ece in enumerate(ece_group):
            results[loader_names[i] + "_ece"] = ece
        auprc_group = [
            auprc(all_logits[all_attributes == att], all_labels[all_attributes == att]).item()
            for att in np.unique(all_attributes)
        ]
        for i, auprc in enumerate(auprc_group):
            results[loader_names[i] + "_auprc"] = auprc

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

        results[subset_name + "_acc_micro"] = acc_micro
        results[subset_name + "_f1_micro"] = f1_micro
        results[subset_name + "_ece_micro"] = ece_micro
        results[subset_name + "_auprc_micro"] = auprc_micro

        results[subset_name + "_acc_macro"] = acc_macro
        results[subset_name + "_f1_macro"] = f1_macro
        results[subset_name + "_ece_macro"] = ece_macro
        results[subset_name + "_auprc_macro"] = auprc_macro

        results[subset_name + "_acc_worst"] = acc_worst
        results[subset_name + "_f1_worst"] = f1_worst
        results[subset_name + "_ece_worst"] = ece_worst
        results[subset_name + "_auprc_worst"] = auprc_worst

    return results


def get_prediction(network, loader, device):
    """Run the network on a loader and collect all logits and labels."""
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


def evaluate(
    algorithm,
    loaders,
    device,
    num_classes,
    subset_name,
    loader_names,
    attribute_prediction: bool | None = False,
    attributes: list | np.ndarray | None = None,
    sample_ids: list | np.ndarray | None = None,
):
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
    if isinstance(loaders, list):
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
        results = get_metrics(
            logits=all_logits,
            labels=all_label,
            attributes=all_attribute,
            num_classes=num_classes,
            subset_name=subset_name,
            loader_names=loader_names,
            ids=sample_ids,
            device=device,
        )
    else:
        # Input a list of sample IDs
        assert len(loader_names) == len(sample_ids)
        results = {}
        for i, ids in enumerate(sample_ids):
            result_i = get_metrics(
                ids=ids,
                logits=all_logits,
                labels=all_label,
                attributes=all_attribute,
                num_classes=num_classes,
                subset_name=subset_name + str(i),
                loader_names=loader_names[i],
                device=device,
            )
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
            x = f"{x:.3f}"
        return str(x).ljust(colwidth)[:colwidth]

    print(sep.join([format_val(x) for x in row]), end_)


def get_attribute_label_cnt(data: pd.DataFrame, attribute_col: str, label_col: str) -> np.ndarray:
    """Count co-occurrences of attributes and labels.

    Builds a 2D array where entry ``[i, j]`` is the number of samples
    with ``attribute_col == i`` and ``label_col == j``.

    Args:
        data: DataFrame containing the dataset.
        attribute_col: Name of the attribute/provenance column.
        label_col: Name of the label column.

    Returns:
        An ``(n_attribute, n_label)`` numpy array of counts.
    """
    n_attribute = len(data[attribute_col].unique())
    n_label = len(data[attribute_col].unique())
    attribute_label_cnt = np.zeros((n_attribute, n_label))
    for attribute in sorted(data[attribute_col].unique()):
        for label in sorted(data[label_col].unique()):
            attribute_label_cnt[attribute][label] = len(
                data[(data[attribute_col] == attribute) & (data[label_col] == label)]
            )
    return attribute_label_cnt


def rebalance_attribute_label_distribution(
    data: pd.DataFrame, attribute_col: str, label_col: str, mode: str = "down_sampling"
) -> pd.DataFrame:
    """Re-sample to a joint balance distribution.

    The function groups by ``attribute_col`` and ``label_col`` and resamples
    each group to a joint balance distribution:

    - ``"up_sampling"``: replicate rows to match the largest group size (with replacement)
    - ``"down_sampling"``: prune rows to match the smallest group size (without replacement)

    Args:
        data: DataFrame containing the dataset.
        attribute_col: Name of the attribute/provenance column.
        label_col: Name of the label column.
        mode: Either ``"up_sampling"`` or ``"down_sampling"`` (default: ``"down_sampling"``).

    Returns:
        A new DataFrame with balanced attribute-label counts.
    """
    assert mode in {"up_sampling", "down_sampling"}

    cnt = get_attribute_label_cnt(data, attribute_col, label_col)
    non_zero_cnt = cnt[cnt > 0]

    target = int(non_zero_cnt.max()) if mode == "up_sampling" else int(non_zero_cnt.min())

    balanced_chunks = []

    for attr in sorted(data[attribute_col].unique()):
        for lab in sorted(data[label_col].unique()):
            subset = data[(data[attribute_col] == attr) & (data[label_col] == lab)]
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
    """Concat a Dataframe wtit a subset re-sampled to a joint balance distribution."""
    data_balanced = rebalance_attribute_label_distribution(data, attribute_col, label_col, "down_sampling")
    data_balanced[attribute_col] = data_balanced[attribute_col].apply(lambda x: str(x) + "_b")
    return pd.concat([data, data_balanced])
