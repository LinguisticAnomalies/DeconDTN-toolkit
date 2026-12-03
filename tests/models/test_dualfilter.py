"""Regression tests for DualFilter, using a tiny stub featurizer (no model download)."""

import unittest
from unittest import mock

import torch

from decon_dtn_toolkit import algorithms, hparams_registry


class StubFeaturizer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embeddings = torch.nn.Linear(4, 4)
        self.n_outputs = 4

    def forward(self, x):
        return self.embeddings(x)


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
        for name, value in start.items():
            torch.testing.assert_close(captured["ref"][f"featurizer.{name}"], value)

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
        self.assertTrue((torch.isclose(ratios, ratios.new_tensor(0.5)) | torch.isclose(ratios, ratios.new_tensor(1.0))).all())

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


if __name__ == "__main__":
    unittest.main()
