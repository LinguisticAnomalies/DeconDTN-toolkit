import operator
from collections import OrderedDict
from numbers import Number

import torch


def track_layers(model: torch.nn.Module, n: int = -1, classifier: bool = True, emb: bool = True):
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

    # Determine which layer indices to keep based on n
    if n == -1:
        keep_indices = sorted_layers
    else:
        # Get the last n indices
        keep_indices = sorted_layers[-n:] if n > 0 else []

    # 2. Filter parameters
    for name, _ in named_params:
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
    """Create random pairs of minibatches for Mixup.

    Pairs each minibatch with another by randomly shuffling indices and
    pairing consecutive elements (wrapping around). Both minibatches in
    each pair are truncated to the shorter of the two lengths.
    """
    perm = torch.randperm(len(minibatches)).tolist()
    pairs = []

    for i in range(len(minibatches)):
        j = i + 1 if i < (len(minibatches) - 1) else 0

        xi, yi = minibatches[perm[i]][0], minibatches[perm[i]][1]
        xj, yj = minibatches[perm[j]][0], minibatches[perm[j]][1]

        min_n = min(len(xi), len(xj))

        pairs.append(((xi[:min_n], yi[:min_n]), (xj[:min_n], yj[:min_n])))

    return pairs
