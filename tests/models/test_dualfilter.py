"""Regression tests for DualFilter, using a tiny stub featurizer (no model download)."""

import unittest
from unittest import mock

import torch

from decon_dtn_toolkit import algorithms, hparams_registry


class StubFeaturizer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embeddings = torch.nn.Module()
        self.embeddings.word_embeddings = torch.nn.Linear(4, 4)
        self.embeddings.position_embeddings = torch.nn.Linear(4, 4)
        self.LayerNorm = torch.nn.LayerNorm(4)
        self.n_outputs = 4

    def forward(self, x):
        h = self.embeddings.word_embeddings(x) + self.embeddings.position_embeddings(x)
        return self.LayerNorm(h)


def build(**overrides):
    hparams = hparams_registry.default_hparams("DualFilter", "CivilComments")
    hparams.update(steps=4, steps_warm_up=1, lr=1e-2, nonlinear_classifier=False, **overrides)
    with mock.patch.object(algorithms.networks, "Featurizer", lambda *_: StubFeaturizer()):
        return algorithms.DualFilter(1, 2, 2, hparams)


def batches(labels=(0, 1, 0, 1)):
    y = torch.tensor(labels)
    return [(torch.randn(len(labels), 4).to(device()), y.to(device())) for _ in range(2)]


def device():
    return "cuda" if torch.cuda.is_available() else "cpu"


class TestDualFilter(unittest.TestCase):
    def test_reference_reset_at_phase_switch(self):
        alg = build()
        for _ in range(alg.switch_step):
            alg.update(batches())
        captured = {}
        original = alg._update_cum_delta

        def spy(model, cum_delta):
            captured.setdefault("ref", {k: v.clone() for k, v in alg.reference_w.items()})
            return original(model, cum_delta)

        start = {k: v.detach().clone() for k, v in alg.featurizer.named_parameters()}
        alg._update_cum_delta = spy
        alg.update(batches())
        self.assertTrue(captured["ref"])
        for name, ref in captured["ref"].items():
            torch.testing.assert_close(ref, start[name.removeprefix("featurizer.")])

    def test_partial_ablation_scales_weights(self):
        alg = build(ablat_rate=0.5, mask_type="A", mask_threshold=0.5)
        for _ in range(alg.step, 4):
            alg.update(batches())
        ratios = torch.cat(
            [
                (dict(alg.ft_model_masked.named_parameters())[n] / dict(alg.ft_model.named_parameters())[n]).flatten()
                for n in alg.tracked_layers
            ]
        )
        self.assertTrue(torch.isclose(ratios, torch.tensor(0.5, device=ratios.device)).any())
        self.assertTrue(
            (torch.isclose(ratios, ratios.new_tensor(0.5)) | torch.isclose(ratios, ratios.new_tensor(1.0))).all()
        )

    def test_confounder_label_filter(self):
        x, d = build(confounder_label=0)._confounder_batch(batches((0, 1, 1, 1)))
        self.assertEqual(d.tolist(), [0, 1])
        self.assertEqual(x.shape[0], 2)
        _, d_all = build()._confounder_batch(batches((0, 1, 1, 1)))
        self.assertEqual(d_all.numel(), 8)

    def test_empty_confounder_batch_still_advances(self):
        alg = build(confounder_label=0)
        alg.update(batches((1, 1, 1, 1)))
        self.assertEqual(alg.step, 1)

    def test_only_weight_matrices_tracked(self):
        alg = build()
        self.assertEqual(alg.tracked_layers, ["featurizer.embeddings.word_embeddings.weight"])

    def test_binarize_selects_requested_fraction(self):
        alg = build()
        torch.manual_seed(0)
        # heavily skewed values, where the old histogram threshold selected ~100%
        cum = {"a": torch.distributions.LogNormal(0, 3).sample((300, 100)), "b": torch.rand(50, 20) * 1e3}
        n = sum(v.numel() for v in cum.values())
        for frac in (0.05, 0.15, 0.25):
            selected = sum(v.sum().item() for v in alg._binarize(cum, frac).values())
            self.assertAlmostEqual(selected / n, frac, delta=0.002)

    def test_union_mask_is_confounder_topk(self):
        alg = build(mask_type="A", mask_threshold=0.25, ablat_rate=0.0)
        for _ in range(alg.step, 4):
            alg.update(batches())
        name = alg.tracked_layers[0]
        expected = alg._binarize(alg.cum_delta_c, 0.25)[name].bool()
        zeroed = dict(alg.ft_model_masked.named_parameters())[name] == 0
        self.assertTrue(expected.any())
        self.assertTrue(torch.equal(zeroed & expected, expected))


class TestSmallSplit(unittest.TestCase):
    def test_raises_instead_of_hanging(self):
        from decon_dtn_toolkit.utils.train_utils import InfiniteDataLoader

        with self.assertRaises(ValueError):
            InfiniteDataLoader(list(range(5)), weights=None, batch_size=8, num_workers=0)

    def test_dataframe_can_be_passed(self):
        import pandas as pd

        from decon_dtn_toolkit.datasets import ProvenanceShiftDataset

        df = pd.DataFrame({"t": ["a", "b"], "z": [0, 1], "y": [1, 0]})
        ds = ProvenanceShiftDataset(text_col="t", attribute_col="z", label_col="y", data=df)
        self.assertEqual(len(ds.data), 2)


if __name__ == "__main__":
    unittest.main()
