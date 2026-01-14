import itertools
import unittest


from decon_dtn_toolkit.data import datasets
from decon_dtn_toolkit.models import hparams_registry
from decon_dtn_toolkit.models import algorithms
from tests import utils

from parameterized import parameterized


class TestAlgorithms(unittest.TestCase):

    @parameterized.expand(itertools.product(utils.DEBUG_DATASETS, algorithms.ALGORITHMS))
    def test_init_update_predict(self, dataset_name, algorithm_name):
        """Test that a given algorithm inits, updates and predicts without raising
        errors."""
        batch_size = 8
        hparams = hparams_registry.default_hparams(algorithm_name, dataset_name)
        # Encoder param
        hparams["model_id"] = utils.DEBUG_MODEL
        # For 2-stage algs
        hparams["steps"] = 2
        dataset = datasets.get_dataset_class(dataset_name)()
        minibatches = utils.make_minibatches(dataset, batch_size)
        algorithm_class = algorithms.get_algorithm_class(algorithm_name)
        input_shape, num_classes, num_domains = len(dataset.text_col), dataset.n_label, dataset.n_attribute
        algorithm = algorithm_class(input_shape, num_classes, num_domains,
            hparams).cuda()
        for _ in range(3):
            self.assertIsNotNone(algorithm.update(minibatches))
        algorithm.eval()
        self.assertEqual(list(algorithm.predict(minibatches[0][0]).shape),
            [batch_size, num_classes])
