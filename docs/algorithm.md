## Quick Start
All algorithms are subclasses of `Algorithm`.

- `input_shape`: number of input texts per sample. For example, the NLI task has an `input_shape` of 2 (a premise and a hypothesis), while sentiment classification has an `input_shape` of 1 (one review only).
- `num_classes`: number of classes
- `num_domains`: number of provenances
- `hparams`: hyperparameters that pass to the algorithm.

```python
class Algorithm(torch.nn.Module):
    """
 A subclass of Algorithm implements an algorithm.
 Subclasses should implement the following:
 - update()
 - predict()
 """
    def __init__(self, input_shape, num_classes, num_domains, hparams):
        super(Algorithm, self).__init__()
        self.hparams = hparams

    def update(self, minibatches):
        """
 Perform one update step, given a list of (x, y) tuples for all
 provenances.

 Admits an optional list of unlabeled minibatches from the test domains,
 when task is domain_adaptation.
 """
        raise NotImplementedError

    def predict(self, x):
        raise NotImplementedError
```

To get an instance of the algorithm
```python
from decon_dtn_toolkit import algorithms

algorithm_class = algorithms.get_algorithm_class("MY_ALG")
algorithm = algorithm_class(input_shape, num_classes, num_domain, hparams)
```

To load weights to this instance
```python
algorithm.load_state_dict(torch.load("path/to/alg"))
```

## Extending Algorithms in This Toolkit
Subclasses should implement `update()` and `predict()`. The `update()` method should update the algorithm given a minibatch and return a dictionary for logging. Example `update()` in `ERM`:
```python
def update(self, minibatches):
 all_x = torch.cat([x for x, y in minibatches])
 all_y = torch.cat([y for x, y in minibatches])
 loss = F.cross_entropy(self.predict(all_x), all_y)

    self.optimizer.zero_grad()
 loss.backward()
    self.optimizer.step()

    return {'loss': loss.item()}
```
The `predict()` method should predict the logits given an unlabeled minibatch and return a tensor for evaluation. Example `predict()` in `ERM`:
and return a dictionary for logging. Example `update()` in `ERM`:
```python
# self.network = torch.nn.Sequential(self.featurizer, self.classifier)

def predict(self, x):
    return self.network(x)
```

To get a concatenated minimatch
```python
# len(minibatches) == n_provenance

all_x = torch.cat([x for x, y in minibatches])
all_y = torch.cat([y for x, y in minibatches])
all_z = torch.cat([
 torch.full((x.shape[0], ), i, dtype=torch.int64, device=device)
            for i, (x, y) in enumerate(minibatches)
 ])
```

::: decon_dtn_toolkit.algorithms
    options:
      show_source: true
      heading-level: 4