import copy
from collections import OrderedDict

import numpy as np
import torch
import torch.autograd as autograd
import torch.nn as nn
import torch.nn.functional as F
from transformers import get_scheduler

from decon_dtn_toolkit import networks
from decon_dtn_toolkit.utils import alg_utils

ALGORITHMS = [
    "ERM",
    "UpSampling",
    "DownSampling",
    "IRM",
    "GroupDRO",
    "MTL",
    "Fish",
    "CAD",
    "MMD",
    "CORAL",
    "DANN",
    "CDANN",
    "Mixup",
    "LISA",
    "LfF",
    "JTT",
    "DFR",
    "Backdoor",
    "DualFilter",
    "TAPER",
    "DAPPER",
]


def get_algorithm_class(algorithm_name):
    """Return the algorithm class with the given name."""
    if algorithm_name not in globals():
        raise NotImplementedError(f"Algorithm not found: {algorithm_name}")
    return globals()[algorithm_name]


class Algorithm(torch.nn.Module):
    """
    A subclass of Algorithm implements a domain generalization algorithm.
    Subclasses should implement the following:
    - update()
    - predict()
    """

    def __init__(self, input_shape, num_classes, num_domains, hparams):
        super().__init__()
        self.hparams = hparams

    def update(self, minibatches):
        """
        Perform one update step, given a list of (x, y) tuples for all
        environments.

        Admits an optional list of unlabeled minibatches from the test domains,
        when task is domain_adaptation.
        """
        raise NotImplementedError

    def predict(self, x):
        raise NotImplementedError


class ERM(Algorithm):
    """
    Empirical Risk Minimization (ERM)
    """

    def __init__(self, input_shape, num_classes, num_domains, hparams):
        super().__init__(input_shape, num_classes, num_domains, hparams)
        self.featurizer = networks.Featurizer(input_shape, self.hparams)
        self.classifier = networks.Classifier(
            self.featurizer.n_outputs, num_classes, self.hparams["nonlinear_classifier"]
        )

        self.network = torch.nn.Sequential(self.featurizer, self.classifier)
        self.optimizer = torch.optim.Adam(
            self.network.parameters(), lr=self.hparams["lr"], weight_decay=self.hparams["weight_decay"]
        )

    def update(self, minibatches):
        all_x = torch.cat([x for x, y in minibatches])
        all_y = torch.cat([y for x, y in minibatches])
        loss = F.cross_entropy(self.predict(all_x), all_y)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return {"loss": loss.item()}

    def predict(self, x):
        return self.network(x)


class ERM_Single_Batch(ERM):
    """Ablation Class of ERM without provenance-balanced minibatches"""

    def __init__(self, input_shape, num_classes, num_domains, hparams):
        super().__init__(input_shape, num_classes, num_domains, hparams)


class UpSampling(ERM):
    """Up Sampling"""

    def __init__(self, input_shape, num_classes, num_domains, hparams):
        super().__init__(input_shape, num_classes, num_domains, hparams)


class DownSampling(ERM):
    """Down Sampling"""

    def __init__(self, input_shape, num_classes, num_domains, hparams):
        super().__init__(input_shape, num_classes, num_domains, hparams)


class Fish(Algorithm):
    """
    Implementation of Fish, as seen in Gradient Matching for Domain
    Generalization, Shi et al. 2021.
    """

    def __init__(self, input_shape, num_classes, num_domains, hparams):
        super().__init__(input_shape, num_classes, num_domains, hparams)
        self.input_shape = input_shape
        self.num_classes = num_classes

        self.network = networks.WholeFish(input_shape, num_classes, hparams)
        self.optimizer = torch.optim.Adam(
            self.network.parameters(), lr=self.hparams["lr"], weight_decay=self.hparams["weight_decay"]
        )
        self.optimizer_inner_state = None

    def create_clone(self, device):
        self.network_inner = networks.WholeFish(
            self.input_shape, self.num_classes, self.hparams, weights=self.network.state_dict()
        ).to(device)
        self.optimizer_inner = torch.optim.Adam(
            self.network_inner.parameters(), lr=self.hparams["lr"], weight_decay=self.hparams["weight_decay"]
        )
        if self.optimizer_inner_state is not None:
            self.optimizer_inner.load_state_dict(self.optimizer_inner_state)

    def fish(self, meta_weights, inner_weights, lr_meta):
        meta_weights = alg_utils.ParamDict(meta_weights)
        inner_weights = alg_utils.ParamDict(inner_weights)
        meta_weights += lr_meta * (inner_weights - meta_weights)
        return meta_weights

    def update(self, minibatches):
        self.create_clone(minibatches[0][0].device)

        for x, y in minibatches:
            loss = F.cross_entropy(self.network_inner(x), y)
            self.optimizer_inner.zero_grad()
            loss.backward()
            self.optimizer_inner.step()

        self.optimizer_inner_state = self.optimizer_inner.state_dict()
        meta_weights = self.fish(
            meta_weights=self.network.state_dict(),
            inner_weights=self.network_inner.state_dict(),
            lr_meta=self.hparams["meta_lr"],
        )
        self.network.reset_weights(meta_weights)

        return {"loss": loss.item()}

    def predict(self, x):
        return self.network(x)


class AbstractDANN(Algorithm):
    """Domain-Adversarial Neural Networks (abstract class)"""

    def __init__(self, input_shape, num_classes, num_domains, hparams, conditional, class_balance):

        super().__init__(input_shape, num_classes, num_domains, hparams)

        self.update_count = 0
        self.conditional = conditional
        self.class_balance = class_balance

        # Algorithms
        self.featurizer = networks.Featurizer(input_shape, self.hparams)
        self.classifier = networks.Classifier(
            self.featurizer.n_outputs, num_classes, self.hparams["nonlinear_classifier"]
        )
        self.discriminator = networks.MLP(self.featurizer.n_outputs, num_domains, self.hparams)
        self.class_embeddings = nn.Embedding(num_classes, self.featurizer.n_outputs)

        # Optimizers
        self.disc_opt = torch.optim.Adam(
            (list(self.discriminator.parameters()) + list(self.class_embeddings.parameters())),
            lr=self.hparams["lr_d"],
            weight_decay=self.hparams["weight_decay_d"],
            betas=(self.hparams["beta1"], 0.9),
        )

        self.gen_opt = torch.optim.Adam(
            (list(self.featurizer.parameters()) + list(self.classifier.parameters())),
            lr=self.hparams["lr_g"],
            weight_decay=self.hparams["weight_decay_g"],
            betas=(self.hparams["beta1"], 0.9),
        )

    def update(self, minibatches):
        device = "cuda" if minibatches[0][0].is_cuda else "cpu"
        self.update_count += 1
        all_x = torch.cat([x for x, y in minibatches])
        all_y = torch.cat([y for x, y in minibatches])
        all_z = self.featurizer(all_x)
        if self.conditional:
            disc_input = all_z + self.class_embeddings(all_y)
        else:
            disc_input = all_z
        disc_out = self.discriminator(disc_input)
        disc_labels = torch.cat(
            [torch.full((x.shape[0],), i, dtype=torch.int64, device=device) for i, (x, y) in enumerate(minibatches)]
        )

        if self.class_balance:
            y_counts = F.one_hot(all_y).sum(dim=0)
            weights = 1.0 / (y_counts[all_y] * y_counts.shape[0]).float()
            disc_loss = F.cross_entropy(disc_out, disc_labels, reduction="none")
            disc_loss = (weights * disc_loss).sum()
        else:
            disc_loss = F.cross_entropy(disc_out, disc_labels)

        input_grad = autograd.grad(
            F.cross_entropy(disc_out, disc_labels, reduction="sum"), [disc_input], create_graph=True
        )[0]
        grad_penalty = (input_grad**2).sum(dim=1).mean(dim=0)
        disc_loss += self.hparams["grad_penalty"] * grad_penalty

        d_steps_per_g = self.hparams["d_steps_per_g_step"]
        if self.update_count % (1 + d_steps_per_g) < d_steps_per_g:
            self.disc_opt.zero_grad()
            disc_loss.backward()
            self.disc_opt.step()
            return {"disc_loss": disc_loss.item()}
        else:
            all_preds = self.classifier(all_z)
            classifier_loss = F.cross_entropy(all_preds, all_y)
            gen_loss = classifier_loss + (self.hparams["lambda"] * -disc_loss)
            self.disc_opt.zero_grad()
            self.gen_opt.zero_grad()
            gen_loss.backward()
            self.gen_opt.step()
            return {"gen_loss": gen_loss.item()}

    def predict(self, x):
        return self.classifier(self.featurizer(x))


class DANN(AbstractDANN):
    """Unconditional DANN"""

    def __init__(self, input_shape, num_classes, num_domains, hparams):
        super().__init__(input_shape, num_classes, num_domains, hparams, conditional=False, class_balance=False)


class CDANN(AbstractDANN):
    """Conditional DANN"""

    def __init__(self, input_shape, num_classes, num_domains, hparams):
        super().__init__(input_shape, num_classes, num_domains, hparams, conditional=True, class_balance=True)


class IRM(ERM):
    """Invariant Risk Minimization"""

    def __init__(self, input_shape, num_classes, num_domains, hparams):
        super().__init__(input_shape, num_classes, num_domains, hparams)
        self.update_count = 0

    @staticmethod
    def _irm_penalty(logits, y):
        device = "cuda" if logits[0][0].is_cuda else "cpu"
        scale = torch.tensor(1.0).to(device).requires_grad_()
        loss_1 = F.cross_entropy(logits[::2] * scale, y[::2])
        loss_2 = F.cross_entropy(logits[1::2] * scale, y[1::2])
        grad_1 = autograd.grad(loss_1, [scale], create_graph=True)[0]
        grad_2 = autograd.grad(loss_2, [scale], create_graph=True)[0]
        result = torch.sum(grad_1 * grad_2)
        return result

    def update(self, minibatches):
        device = "cuda" if minibatches[0][0].is_cuda else "cpu"
        penalty_weight = (
            self.hparams["irm_lambda"] if self.update_count >= self.hparams["irm_penalty_anneal_iters"] else 1.0
        )
        nll = torch.tensor(0.0).to(device)
        penalty = torch.tensor(0.0).to(device)

        all_x = torch.cat([x for x, y in minibatches])
        all_logits = self.network(all_x)
        all_logits_idx = 0
        for _, (x, y) in enumerate(minibatches):
            logits = all_logits[all_logits_idx : all_logits_idx + x.shape[0]]
            all_logits_idx += x.shape[0]
            nll += F.cross_entropy(logits, y)
            penalty += self._irm_penalty(logits, y)
        nll /= len(minibatches)
        penalty /= len(minibatches)
        loss = nll + (penalty_weight * penalty)

        if self.update_count == self.hparams["irm_penalty_anneal_iters"]:
            # Reset Adam, because it doesn't like the sharp jump in gradient
            # magnitudes that happens at this step.
            self.optimizer = torch.optim.Adam(
                self.network.parameters(), lr=self.hparams["lr"], weight_decay=self.hparams["weight_decay"]
            )

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self.update_count += 1
        return {"loss": loss.item(), "nll": nll.item(), "penalty": penalty.item()}


class Mixup(ERM):
    """
    Embedding Mixup of minibatches from different domains
    https://arxiv.org/pdf/2001.00677.pdf
    https://arxiv.org/pdf/1912.01805.pdf
    """

    def __init__(self, input_shape, num_classes, num_domains, hparams):
        super().__init__(input_shape, num_classes, num_domains, hparams)

    def update(self, minibatches):
        device = "cuda" if minibatches[0][0].is_cuda else "cpu"
        objective = torch.tensor(0.0).to(device)

        tmp = []
        for minibatch in minibatches:
            embedding = self.featurizer(minibatch[0])
            tmp.append((embedding, minibatch[1]))
        minibatches = tmp

        for (xi, yi), (xj, yj) in alg_utils.random_pairs_of_minibatches(minibatches):
            lam = np.random.beta(self.hparams["mixup_alpha"], self.hparams["mixup_alpha"])

            x = lam * xi + (1 - lam) * xj
            predictions = self.classifier(x)

            objective += lam * F.cross_entropy(predictions, yi)
            objective += (1 - lam) * F.cross_entropy(predictions, yj)

        objective /= len(minibatches)

        self.optimizer.zero_grad()
        objective.backward()
        self.optimizer.step()

        return {"loss": objective.item()}


class GroupDRO(ERM):
    """
    Robust ERM minimizes the error at the worst minibatch
    Algorithm 1 from [https://arxiv.org/pdf/1911.08731.pdf]
    """

    def __init__(self, input_shape, num_classes, num_domains, hparams):
        super().__init__(input_shape, num_classes, num_domains, hparams)
        self.register_buffer("q", None)

    def update(self, minibatches):
        device = "cuda" if minibatches[0][0].is_cuda else "cpu"

        if self.q is None:
            self.q = torch.ones(len(minibatches)).to(device)

        losses = torch.zeros(len(minibatches)).to(device)

        for m in range(len(minibatches)):
            x, y = minibatches[m]
            losses[m] = F.cross_entropy(self.predict(x), y)
            self.q[m] *= (self.hparams["groupdro_eta"] * losses[m].data).exp()

        self.q = self.q / self.q.sum()

        loss = torch.dot(losses, self.q)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return {"loss": loss.item()}


class LISA(ERM):
    """
    Improving Out-of-Distribution Robustness via Selective Augmentation [https://arxiv.org/pdf/2201.00299.pdf]

    Adapt from [https://github.com/YyzHarry/SubpopBench/tree/main]
    """

    def __init__(self, input_shape, num_classes, num_domains, hparams, data_type="text"):
        super().__init__(input_shape, num_classes, num_domains, hparams)
        self.data_type = data_type
        self.num_classes = num_classes

    def _to_ohe(self, y):
        return F.one_hot(y, num_classes=self.num_classes)

    def _lisa_mixup_data(self, s, a, x, y, alpha):
        if (not self.data_type == "images") or self.hparams["LISA_mixup_method"] == "mixup":
            fn = self._mix_up
        elif self.hparams["LISA_mixup_method"] == "cutmix":
            fn = self._cut_mix_up

        all_mix_x, all_mix_y = [], []
        bs = len(x)
        # repeat until enough samples
        while sum(list(map(len, all_mix_x))) < bs:
            start_len = sum(list(map(len, all_mix_x)))
            # same label, mixup between attributes
            if s:
                # can't do intra-label mixup with only one attribute
                if len(torch.unique(a)) < 2:
                    return x, y

                for y_i in range(self.num_classes):
                    mask = y[:, y_i].squeeze().bool().to(y.device)
                    x_i, y_i, a_i = x[mask], y[mask], a[mask]
                    unique_a_is = torch.unique(a_i)
                    if len(unique_a_is) < 2:
                        continue

                    # if there are multiple attributes, choose a random pair
                    a_i1, a_i2 = unique_a_is[torch.randperm(len(unique_a_is))][:2]
                    mask2_1 = a_i == a_i1
                    mask2_2 = a_i == a_i2
                    all_mix_x_i, all_mix_y_i = fn(alpha, x_i[mask2_1], x_i[mask2_2], y_i[mask2_1], y_i[mask2_2])
                    all_mix_x.append(all_mix_x_i)
                    all_mix_y.append(all_mix_y_i)

            # same attribute, mixup between labels
            else:
                # can't do intra-attribute mixup with only one label
                if len(y.sum(axis=0).nonzero()) < 2:
                    return x, y

                for a_i in torch.unique(a):
                    mask = a == a_i
                    x_i, y_i = x[mask], y[mask]
                    unique_y_is = y_i.sum(axis=0).nonzero()
                    if len(unique_y_is) < 2:
                        continue

                    # if there are multiple labels, choose a random pair
                    y_i1, y_i2 = unique_y_is[torch.randperm(len(unique_y_is))][:2]
                    mask2_1 = y_i[:, y_i1].squeeze().bool()
                    mask2_2 = y_i[:, y_i2].squeeze().bool()
                    all_mix_x_i, all_mix_y_i = fn(alpha, x_i[mask2_1], x_i[mask2_2], y_i[mask2_1], y_i[mask2_2])
                    all_mix_x.append(all_mix_x_i)
                    all_mix_y.append(all_mix_y_i)

            end_len = sum(list(map(len, all_mix_x)))
            # each attribute only has one unique label
            if end_len == start_len:
                return x, y

        all_mix_x = torch.cat(all_mix_x, dim=0)
        all_mix_y = torch.cat(all_mix_y, dim=0)

        shuffle_idx = torch.randperm(len(all_mix_x))
        return all_mix_x[shuffle_idx][:bs], all_mix_y[shuffle_idx][:bs]

    @staticmethod
    def _rand_bbox(size, lam):
        W = size[2]
        H = size[3]
        cut_rat = np.sqrt(1.0 - lam)
        cut_w = np.int_(W * cut_rat)
        cut_h = np.int_(H * cut_rat)

        # uniform
        cx = np.random.randint(W)
        cy = np.random.randint(H)

        bbx1 = np.clip(cx - cut_w // 2, 0, W)
        bby1 = np.clip(cy - cut_h // 2, 0, H)
        bbx2 = np.clip(cx + cut_w // 2, 0, W)
        bby2 = np.clip(cy + cut_h // 2, 0, H)

        return bbx1, bby1, bbx2, bby2

    @staticmethod
    def _mix_up(alpha, x1, x2, y1, y2):
        # y1, y2 should be one-hot label, which means the shape of y1 and y2 should be [bsz, n_classes]
        length = min(len(x1), len(x2))
        x1 = x1[:length]
        x2 = x2[:length]
        y1 = y1[:length]
        y2 = y2[:length]

        n_classes = y1.shape[1]
        bsz = len(x1)
        lmbda = np.random.beta(alpha, alpha, [bsz, 1])
        if len(x1.shape) == 4:
            l_x = np.tile(lmbda[..., None, None], (1, *x1.shape[1:]))
        else:
            l_x = np.tile(lmbda, (1, *x1.shape[1:]))
        l_y = np.tile(lmbda, [1, n_classes])

        # mixed_input = l * x + (1 - l) * x2
        mixed_x = (
            torch.tensor(l_x, dtype=torch.float32).to(x1.device) * x1
            + torch.tensor(1 - l_x, dtype=torch.float32).to(x2.device) * x2
        )
        mixed_y = (
            torch.tensor(l_y, dtype=torch.float32).to(y1.device) * y1
            + torch.tensor(1 - l_y, dtype=torch.float32).to(y2.device) * y2
        )

        return mixed_x, mixed_y

    def _cut_mix_up(self, alpha, x1, x2, y1, y2):
        length = min(len(x1), len(x2))
        x1 = x1[:length]
        x2 = x2[:length]
        y1 = y1[:length]
        y2 = y2[:length]

        input = torch.cat([x1, x2])
        target = torch.cat([y1, y2])

        rand_index = torch.cat([torch.arange(len(y2)) + len(y1), torch.arange(len(y1))])

        lam = np.random.beta(alpha, alpha)
        target_a = target
        target_b = target[rand_index]
        bbx1, bby1, bbx2, bby2 = self._rand_bbox(input.size(), lam)
        input[:, :, bbx1:bbx2, bby1:bby2] = input[rand_index, :, bbx1:bbx2, bby1:bby2]
        # adjust lambda to exactly match pixel ratio
        lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (input.size()[-1] * input.size()[-2]))

        return input, lam * target_a + (1 - lam) * target_b

    def update(self, minibatches):
        all_x = torch.cat([x for x, y in minibatches])
        all_y = torch.cat([y for x, y in minibatches])

        all_z = []
        cnt = [len(x) for x, y in minibatches]
        for i, z in enumerate(cnt):
            all_z.extend(i for _ in range(z))
        all_z = torch.tensor(all_z, dtype=torch.long, device=all_y.device)

        s = np.random.random() <= self.hparams["LISA_p_sel"]
        y_ohe = self._to_ohe(all_y)

        if self.data_type == "text":
            feats = self.featurizer(all_x)
            mixed_feats, mixed_y = self._lisa_mixup_data(s, all_z, feats, y_ohe, self.hparams["LISA_alpha"])
            predictions = self.classifier(mixed_feats)
        else:
            mixed_x, mixed_y = self._lisa_mixup_data(s, all_z, all_x, y_ohe, self.hparams["LISA_alpha"])
            predictions = self.predict(mixed_x)

        mixed_y_float = mixed_y.type(torch.FloatTensor)
        loss = F.cross_entropy(predictions, mixed_y_float.to(predictions.device))

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return {"loss": loss.item()}


class AbstractMMD(ERM):
    """
    Perform ERM while matching the pair-wise domain feature distributions
    using MMD (abstract class)
    """

    def __init__(self, input_shape, num_classes, num_domains, hparams, gaussian):
        super().__init__(input_shape, num_classes, num_domains, hparams)
        if gaussian:
            self.kernel_type = "gaussian"
        else:
            self.kernel_type = "mean_cov"

    def my_cdist(self, x1, x2):
        x1_norm = x1.pow(2).sum(dim=-1, keepdim=True)
        x2_norm = x2.pow(2).sum(dim=-1, keepdim=True)
        res = torch.addmm(x2_norm.transpose(-2, -1), x1, x2.transpose(-2, -1), alpha=-2).add_(x1_norm)
        return res.clamp_min_(1e-30)

    def gaussian_kernel(self, x, y, gamma=None):
        if gamma is None:
            gamma = [0.001, 0.01, 0.1, 1, 10, 100, 1000]
        D = self.my_cdist(x, y)
        K = torch.zeros_like(D)

        for g in gamma:
            K.add_(torch.exp(D.mul(-g)))

        return K

    def mmd(self, x, y):
        if self.kernel_type == "gaussian":
            Kxx = self.gaussian_kernel(x, x).mean()
            Kyy = self.gaussian_kernel(y, y).mean()
            Kxy = self.gaussian_kernel(x, y).mean()
            return Kxx + Kyy - 2 * Kxy
        else:
            mean_x = x.mean(0, keepdim=True)
            mean_y = y.mean(0, keepdim=True)
            cent_x = x - mean_x
            cent_y = y - mean_y
            cova_x = (cent_x.t() @ cent_x) / (len(x) - 1)
            cova_y = (cent_y.t() @ cent_y) / (len(y) - 1)

            mean_diff = (mean_x - mean_y).pow(2).mean()
            cova_diff = (cova_x - cova_y).pow(2).mean()

            return mean_diff + cova_diff

    def update(self, minibatches):
        device = "cuda" if minibatches[0][0].is_cuda else "cpu"
        objective = torch.tensor(0.0).to(device)
        penalty = torch.tensor(0.0).to(device)
        nmb = len(minibatches)

        features = [self.featurizer(xi) for xi, _ in minibatches]
        classifs = [self.classifier(fi) for fi in features]
        targets = [yi for _, yi in minibatches]

        for i in range(nmb):
            objective += F.cross_entropy(classifs[i], targets[i])
            for j in range(i + 1, nmb):
                penalty += self.mmd(features[i], features[j])

        objective /= nmb
        if nmb > 1:
            penalty /= nmb * (nmb - 1) / 2

        self.optimizer.zero_grad()
        (objective + (self.hparams["mmd_gamma"] * penalty)).backward()
        self.optimizer.step()

        if torch.is_tensor(penalty):
            penalty = penalty.item()

        return {"loss": objective.item(), "penalty": penalty}


class MMD(AbstractMMD):
    """
    MMD using Gaussian kernel
    """

    def __init__(self, input_shape, num_classes, num_domains, hparams):
        super().__init__(input_shape, num_classes, num_domains, hparams, gaussian=True)


class CORAL(AbstractMMD):
    """
    MMD using mean and covariance difference
    """

    def __init__(self, input_shape, num_classes, num_domains, hparams):
        super().__init__(input_shape, num_classes, num_domains, hparams, gaussian=False)


class MTL(Algorithm):
    """
    A neural network version of
    Domain Generalization by Marginal Transfer Learning
    (https://arxiv.org/abs/1711.07910)
    """

    def __init__(self, input_shape, num_classes, num_domains, hparams):
        super().__init__(input_shape, num_classes, num_domains, hparams)
        self.featurizer = networks.Featurizer(input_shape, self.hparams)
        self.classifier = networks.Classifier(
            self.featurizer.n_outputs * 2, num_classes, self.hparams["nonlinear_classifier"]
        )
        self.optimizer = torch.optim.Adam(
            list(self.featurizer.parameters()) + list(self.classifier.parameters()),
            lr=self.hparams["lr"],
            weight_decay=self.hparams["weight_decay"],
        )
        self.embeddings = nn.Embedding(num_domains, self.featurizer.n_outputs)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.ema = self.hparams["mtl_ema"]

    def update(self, minibatches):
        loss = torch.tensor(0.0).to(self.device)
        for env, (x, y) in enumerate(minibatches):
            loss += F.cross_entropy(self.predict(x, env), y)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return {"loss": loss.item()}

    def update_embeddings_(self, features, env=None):
        return_embedding = features.mean(0)

        if env is not None:
            env_tensor = torch.tensor(env, device=self.device)
            return_embedding = self.ema * return_embedding + (1 - self.ema) * self.embeddings(env_tensor)

            self.embeddings.weight.data[env] = return_embedding.clone().detach()

        return return_embedding.view(1, -1).repeat(len(features), 1)

    def predict(self, x, env=None):
        features = self.featurizer(x)
        embedding = self.update_embeddings_(features, env).normal_()
        return self.classifier(torch.cat((features, embedding), 1))


class AbstractCAD(Algorithm):
    """Contrastive adversarial domain bottleneck (abstract class)
    from Optimal Representations for Covariate Shift <https://arxiv.org/abs/2201.00057>
    """

    def __init__(self, input_shape, num_classes, num_domains, hparams, is_conditional):
        super().__init__(input_shape, num_classes, num_domains, hparams)

        self.featurizer = networks.Featurizer(input_shape, self.hparams)
        self.classifier = networks.Classifier(
            self.featurizer.n_outputs, num_classes, self.hparams["nonlinear_classifier"]
        )
        params = list(self.featurizer.parameters()) + list(self.classifier.parameters())

        # parameters for domain bottleneck loss
        # whether to use bottleneck conditioned on the label
        self.is_conditional = is_conditional
        self.base_temperature = 0.07
        self.temperature = hparams["temperature"]
        # whether apply projection head
        self.is_project = hparams["is_project"]
        # whether apply normalization to representation when computing loss
        self.is_normalized = hparams["is_normalized"]

        # whether flip maximize log(p) (False) to minimize -log(1-p) (True) for the bottleneck loss
        # the two versions have the same optima, but we find the latter is more stable
        self.is_flipped = hparams["is_flipped"]

        if self.is_project:
            self.project = nn.Sequential(
                nn.Linear(self.featurizer.n_outputs, self.featurizer.n_outputs),
                nn.ReLU(inplace=True),
                nn.Linear(self.featurizer.n_outputs, 128),
            )
            params += list(self.project.parameters())

        # Optimizers
        self.optimizer = torch.optim.Adam(params, lr=self.hparams["lr"], weight_decay=self.hparams["weight_decay"])

    def bn_loss(self, z, y, dom_labels):
        """Contrastive based domain bottleneck loss
         The implementation is based on the supervised contrastive loss (SupCon) introduced by
         P. Khosla, et al., in “Supervised Contrastive Learning“.
        Modified from  https://github.com/HobbitLong/SupContrast/blob/8d0963a7dbb1cd28accb067f5144d61f18a77588/losses.py#L11
        """
        device = z.device
        batch_size = z.shape[0]

        y = y.contiguous().view(-1, 1)
        dom_labels = dom_labels.contiguous().view(-1, 1)
        mask_y = torch.eq(y, y.T).to(device)
        mask_d = (torch.eq(dom_labels, dom_labels.T)).to(device)
        mask_drop = ~torch.eye(batch_size).bool().to(device)  # drop the "current"/"self" example
        mask_y &= mask_drop
        # contain the same label but from different domains
        mask_y_n_d = mask_y & (~mask_d)
        mask_y_d = mask_y & mask_d  # contain the same label and the same domain
        mask_y, mask_drop, mask_y_n_d, mask_y_d = (
            mask_y.float(),
            mask_drop.float(),
            mask_y_n_d.float(),
            mask_y_d.float(),
        )

        # compute logits
        if self.is_project:
            z = self.project(z)
        if self.is_normalized:
            z = F.normalize(z, dim=1)
        outer = z @ z.T
        logits = outer / self.temperature
        logits = logits * mask_drop
        # for numerical stability
        logits_max, _ = torch.max(logits, dim=1, keepdim=True)
        logits = logits - logits_max.detach()

        if not self.is_conditional:
            # unconditional CAD loss
            denominator = torch.logsumexp(logits + mask_drop.log(), dim=1, keepdim=True)
            log_prob = logits - denominator

            mask_valid = mask_y.sum(1) > 0
            log_prob = log_prob[mask_valid]
            mask_d = mask_d[mask_valid]

            if self.is_flipped:  # maximize log prob of samples from different domains
                bn_loss = -(self.temperature / self.base_temperature) * torch.logsumexp(
                    log_prob + (~mask_d).float().log(), dim=1
                )
            else:  # minimize log prob of samples from same domain
                bn_loss = (self.temperature / self.base_temperature) * torch.logsumexp(
                    log_prob + (mask_d).float().log(), dim=1
                )
        else:
            # conditional CAD loss
            if self.is_flipped:
                mask_valid = mask_y_n_d.sum(1) > 0
            else:
                mask_valid = mask_y_d.sum(1) > 0

            mask_y = mask_y[mask_valid]
            mask_y_d = mask_y_d[mask_valid]
            mask_y_n_d = mask_y_n_d[mask_valid]
            logits = logits[mask_valid]

            # compute log_prob_y with the same label
            denominator = torch.logsumexp(logits + mask_y.log(), dim=1, keepdim=True)
            log_prob_y = logits - denominator

            if self.is_flipped:  # maximize log prob of samples from different domains and with same label
                bn_loss = -(self.temperature / self.base_temperature) * torch.logsumexp(
                    log_prob_y + mask_y_n_d.log(), dim=1
                )
            else:  # minimize log prob of samples from same domains and with same label
                bn_loss = (self.temperature / self.base_temperature) * torch.logsumexp(
                    log_prob_y + mask_y_d.log(), dim=1
                )

        def finite_mean(x):
            # only 1D for now
            num_finite = (torch.isfinite(x).float()).sum()
            mean = torch.where(torch.isfinite(x), x, torch.tensor(0.0).to(x)).sum()
            if num_finite != 0:
                mean = mean / num_finite
            else:
                return torch.tensor(0.0).to(x)
            return mean

        return finite_mean(bn_loss)

    def update(self, minibatches):
        device = "cuda" if minibatches[0][0].is_cuda else "cpu"
        all_x = torch.cat([x for x, y in minibatches])
        all_y = torch.cat([y for x, y in minibatches])
        all_z = self.featurizer(all_x)
        all_d = torch.cat(
            [torch.full((x.shape[0],), i, dtype=torch.int64, device=device) for i, (x, y) in enumerate(minibatches)]
        )

        bn_loss = self.bn_loss(all_z, all_y, all_d)
        clf_out = self.classifier(all_z)
        clf_loss = F.cross_entropy(clf_out, all_y)
        total_loss = clf_loss + self.hparams["lmbda"] * bn_loss

        self.optimizer.zero_grad()
        total_loss.backward()
        self.optimizer.step()

        return {"clf_loss": clf_loss.item(), "bn_loss": bn_loss.item(), "total_loss": total_loss.item()}

    def predict(self, x):
        return self.classifier(self.featurizer(x))


class CAD(AbstractCAD):
    """Contrastive Adversarial Domain (CAD) bottleneck

    Properties:
    - Minimize I(D;Z)
    - Require access to domain labels but not task labels
    """

    def __init__(self, input_shape, num_classes, num_domains, hparams):
        super().__init__(input_shape, num_classes, num_domains, hparams, is_conditional=False)


class CondCAD(AbstractCAD):
    """Conditional Contrastive Adversarial Domain (CAD) bottleneck

    Properties:
    - Minimize I(D;Z|Y)
    - Require access to both domain labels and task labels
    """

    def __init__(self, input_shape, num_classes, num_domains, hparams):
        super().__init__(input_shape, num_classes, num_domains, hparams, is_conditional=True)


class JTT(Algorithm):
    """
    Just-train-twice (JTT) [https://arxiv.org/pdf/2107.09044.pdf]
    """

    def __init__(self, input_shape, num_classes, num_domains, hparams):
        super().__init__(input_shape, num_classes, num_domains, hparams)
        self.switch_step = int(hparams["first_stage_step_frac"] * hparams["steps"])
        self.step = 0
        self.stage1_model = ERM(input_shape, num_classes, num_domains, hparams)
        self.stage2_model = ERM(input_shape, num_classes, num_domains, hparams)

    def update(self, minibatches):
        all_x = torch.cat([x for x, y in minibatches])
        all_y = torch.cat([y for x, y in minibatches])
        if self.step < self.switch_step:
            loss = F.cross_entropy(self.stage1_model.predict(all_x), all_y)
            self.stage1_model.optimizer.zero_grad()
            loss.backward()
            self.stage1_model.optimizer.step()
        else:
            with torch.no_grad():
                self.stage1_model.eval()
                predictions = self.stage1_model.predict(all_x)
            if predictions.squeeze().ndim == 1:
                wrong_predictions = (predictions > 0).detach().ne(all_y).float()
            else:
                wrong_predictions = predictions.argmax(1).detach().ne(all_y).float()
            weights = torch.ones(wrong_predictions.shape).to(all_x.device).float()
            weights[wrong_predictions == 1] = self.hparams["jtt_lambda"]
            loss = (F.cross_entropy(self.predict(all_x), all_y) * weights).mean()
            self.stage2_model.optimizer.zero_grad()
            loss.backward()
            self.stage2_model.optimizer.step()
        self.step += 1

        return {"loss": loss.item()}

    def predict(self, x):
        if self.step < self.switch_step:
            return self.stage1_model.predict(x)
        else:
            return self.stage2_model.predict(x)


class DFR(ERM):
    """
    Classifier re-training with sub-sampled, group-balanced, held-out(validation) data and l1 regularization.
    https://openreview.net/pdf?id=Zb6c8A-Fghk
    """

    def __init__(self, input_shape, num_classes, num_domains, hparams):
        super().__init__(input_shape, num_classes, num_domains, hparams)
        self.switch_step = int(hparams["first_stage_step_frac"] * hparams["steps"])
        self.step = 0

    def update(self, minibatches):
        num_env = int(len(minibatches) / 2)
        if self.step < self.switch_step:
            # train on imbalaced full set
            all_x = torch.cat([x for x, y in minibatches[:num_env]])
            all_y = torch.cat([y for x, y in minibatches[:num_env]])
            loss = F.cross_entropy(self.predict(all_x), all_y)
            penalty = torch.tensor([0])
        else:
            if self.step == self.switch_step:
                for _name, param in self.featurizer.named_parameters():
                    param.requires_grad = False
                # Reset Adam, because it doesn't like the sharp jump in gradient
                # magnitudes that happens at this step.
                self.optimizer = torch.optim.Adam(
                    self.network.parameters(), lr=self.hparams["lr"], weight_decay=self.hparams["weight_decay"]
                )

            # train on balaced subset
            all_x = torch.cat([x for x, y in minibatches[num_env:]])
            all_y = torch.cat([y for x, y in minibatches[num_env:]])
            penalty = self.hparams["dfr_reg"] * torch.norm(self.classifier.weight, 1)
            loss = F.cross_entropy(self.predict(all_x), all_y) + penalty
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self.step += 1

        return {"loss": loss.item(), "penalty": penalty.item()}


class LfF(Algorithm):
    """
    Learning from Failure (LfF) [https://arxiv.org/pdf/2007.02561.pdf]
    """

    def __init__(self, input_shape, num_classes, num_domains, hparams):
        super().__init__(input_shape, num_classes, num_domains, hparams)

        self.pred_model = ERM(input_shape, num_classes, num_domains, hparams)

        self.biased_featurizer = networks.Featurizer(input_shape, hparams)
        self.biased_classifier = networks.Classifier(
            self.biased_featurizer.n_outputs, num_classes, self.hparams["nonlinear_classifier"]
        )
        self.biased_network = nn.Sequential(self.biased_featurizer, self.biased_classifier)
        self.biased_network.zero_grad()
        self.optimizer_b = torch.optim.Adam(
            self.biased_network.parameters(), lr=self.hparams["lr"], weight_decay=self.hparams["weight_decay"]
        )

        self.q = self.hparams["LfF_q"]

    def GCE(self, logits, targets):
        p = F.softmax(logits, dim=1)
        Yg = torch.gather(p, 1, torch.unsqueeze(targets, 1))
        loss = F.cross_entropy(logits, targets, reduction="none") * (Yg.squeeze().detach() ** self.q) * self.q
        return loss

    def update(self, minibatches):
        all_x = torch.cat([x for x, y in minibatches])
        all_y = torch.cat([y for x, y in minibatches])
        pred_logits = self.pred_model.predict(all_x)
        biased_logits = self.biased_network(all_x)
        loss_gce = self.GCE(biased_logits, all_y)
        ce_b = F.cross_entropy(biased_logits, all_y, reduction="none")
        ce_d = F.cross_entropy(pred_logits, all_y, reduction="none")
        weights = (ce_b / (ce_b + ce_d + 1e-8)).detach()

        self.optimizer_b.zero_grad()
        self.pred_model.optimizer.zero_grad()

        loss_pred = (ce_d * weights).mean()
        loss = loss_pred.mean() + loss_gce.mean()
        loss.backward()

        self.optimizer_b.step()
        self.pred_model.optimizer.step()

        self.biased_network.zero_grad()
        self.pred_model.zero_grad()

        return {"loss": loss.item(), "loss_pred": loss_pred.mean().item(), "loss_gce": loss_gce.mean().item()}

    def predict(self, x):
        return self.pred_model.predict(x)


class Backdoor(Algorithm):
    """
    Backdoor Adjustment from ttps://pmc.ncbi.nlm.nih.gov/articles/PMC10785933.
    """

    def __init__(self, input_shape, num_classes, num_domains, hparams):
        super().__init__(input_shape, num_classes, num_domains, hparams)
        self.num_domains = num_domains
        self.num_classes = num_classes
        self.featurizer = networks.Featurizer(input_shape, self.hparams)
        for _name, param in self.featurizer.named_parameters():
            param.requires_grad = False
        self.classifier = networks.Classifier(self.featurizer.n_outputs + self.num_domains, num_classes, False)
        self.optimizer = torch.optim.Adam(
            self.classifier.parameters(),
            # lr=hparams["lr"],
            lr=1e-4,
            weight_decay=self.hparams["weight_decay"],
        )

        self.v = hparams["v"]
        self.pz = [1 - hparams["pz"], hparams["pz"]]
        self.reg = hparams["reg"]

    def update(self, minibatches):
        device = "cuda" if minibatches[0][0].is_cuda else "cpu"
        all_x = torch.cat([x for x, y in minibatches])
        all_y = torch.cat([y for x, y in minibatches])
        all_d = torch.cat(
            [torch.full((x.shape[0],), i, dtype=torch.int64, device=device) for i, (x, y) in enumerate(minibatches)]
        )

        all_d_onehot = F.one_hot(all_d, num_classes=len(minibatches)).to(torch.float32)
        domain_emd = all_d_onehot * self.v

        all_z = self.featurizer(all_x)
        input_concated = torch.cat([all_z, domain_emd], dim=1)

        logits = self.classifier(input_concated)
        loss = F.cross_entropy(logits, all_y)
        penalty = self.reg * torch.norm(self.classifier.weight, 1)
        loss += penalty
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return {"loss": loss.item(), "penalty": penalty.item()}

    def predict(self, x):
        all_z = self.featurizer(x)
        probs = torch.zeros(len(all_z), self.num_classes).to(x.device)

        for i in range(self.num_domains):
            domain_emd_i = torch.zeros(len(all_z), self.num_domains).to(x.device)
            domain_emd_i[:, i] = self.v
            probs_i = self.classifier(torch.cat([all_z, domain_emd_i], dim=1))
            probs += probs_i * self.pz[i]

        return probs


class DualFilter(Algorithm):
    """DualFilter from https://aclanthology.org/2025.acl-long.514."""

    def __init__(self, input_shape, num_classes, num_domains, hparams):
        super().__init__(input_shape, num_classes, num_domains, hparams)
        self.step = 0
        self.switch_step = int(0.5 * hparams["steps"])
        self.hparams = hparams
        self.num_classes = num_classes

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.featurizer = networks.Featurizer(input_shape, self.hparams)
        self.classifier = networks.Classifier(
            self.featurizer.n_outputs, num_domains, self.hparams["nonlinear_classifier"]
        )
        self.reference_model = torch.nn.Sequential(
            OrderedDict([("featurizer", self.featurizer), ("classifier", self.classifier)])
        )

        self.tracked_layers = self._maskable(
            alg_utils.track_layers(
                self.reference_model, emb=self.hparams["mask_emb"], classifier=self.hparams["mask_clf"]
            )
        )
        self.reference_w = {
            name: param.data.to(self.device)
            for name, param in self.reference_model.named_parameters()
            if name in self.tracked_layers
        }

        self.ft_model = copy.deepcopy(self.reference_model).to(self.device)
        self.cum_delta = {name: torch.zeros_like(weight).to(self.device) for name, weight in self.reference_w.items()}
        self.optimizer = torch.optim.AdamW(self.ft_model.parameters(), lr=self.hparams["lr"])
        self.lr_scheduler = get_scheduler(
            "linear",
            optimizer=self.optimizer,
            num_warmup_steps=hparams["steps_warm_up"],
            num_training_steps=self.switch_step,
        )

    def _update_cum_delta(self, model, cum_delta):
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name in self.reference_w:
                    weights = param.data.clone().detach()
                    delta = weights - self.reference_w[name]
                    if torch.max(torch.abs(delta)) > 0:  # only track non-zero changes
                        # normalized weight update for single batch
                        cum_delta[name] += torch.abs(delta) / torch.abs(delta).max()
                        self.reference_w[name] = weights
        return cum_delta

    def _maskable(self, names):
        """Keep only weight matrices (attention, feed-forward, classifier) and the word
        embeddings, as in the original DualFilter. Biases, LayerNorm and position/token-type
        embeddings are excluded: zeroing them breaks the network."""
        params = dict(self.reference_model.named_parameters())
        keep = []
        for name in names:
            if params[name].dim() != 2 or "LayerNorm" in name or "pooler" in name:
                continue
            if "embeddings" in name and "word_embeddings" not in name:
                continue
            keep.append(name)
        return keep

    def _binarize(self, cum_delta: dict[str, torch.Tensor], mask_threshold: float) -> dict[str, torch.Tensor]:
        """Select the top `mask_threshold` fraction of weights by cumulative change, using an
        exact global quantile across all tracked tensors."""
        assert 0 < mask_threshold and mask_threshold <= 1
        flat = torch.cat([d.flatten().float().cpu() for d in cum_delta.values()])
        k = max(1, int(round(flat.numel() * (1 - mask_threshold))))
        threshold = flat.kthvalue(k).values.item()
        return {name: (v > threshold).to(v.dtype) for name, v in cum_delta.items()}

    def _confounder_batch(self, minibatches):
        """Inputs and domain targets for the confounder phase. If the `confounder_label`
        hparam is set, only samples with that task label are used (e.g. 0 for controls only)."""
        label = self.hparams.get("confounder_label")
        xs, ds = [], []
        for i, (x, y) in enumerate(minibatches):
            if label is not None:
                x = x[y == label]
            xs.append(x)
            ds.append(torch.full((x.shape[0],), i, dtype=torch.int64, device=self.device))
        return torch.cat(xs), torch.cat(ds)

    def update(self, minibatches):
        if self.step < self.switch_step:
            all_x, all_d = self._confounder_batch(minibatches)
            if all_d.numel() == 0:  # no eligible sample in this step
                self.step += 1
                return {"loss": 0.0, "delta_w": 0.0}
            logits_d = self.ft_model(all_x)
            loss = F.cross_entropy(logits_d, all_d)
        else:
            all_x = torch.cat([x for x, y in minibatches])
            all_y = torch.cat([y for x, y in minibatches])
            if self.step == self.switch_step:
                # checkpointing cum_delta_c
                self.cum_delta_c = copy.deepcopy(self.cum_delta)
                # reinitalize
                classifier = networks.Classifier(
                    self.featurizer.n_outputs, self.num_classes, self.hparams["nonlinear_classifier"]
                )
                self.ft_model = torch.nn.Sequential(
                    OrderedDict([("featurizer", self.featurizer), ("classifier", classifier)])
                ).to(self.device)
                # measure task-phase changes from this model's starting weights,
                # not from the end of the confounder phase
                self.reference_w = {
                    name: param.detach().clone()
                    for name, param in self.ft_model.named_parameters()
                    if name in self.tracked_layers
                }
                self.cum_delta = {
                    name: torch.zeros_like(weight).to(self.device) for name, weight in self.reference_w.items()
                }
                self.optimizer = torch.optim.AdamW(self.ft_model.parameters(), lr=self.hparams["lr"])
                self.lr_scheduler = get_scheduler(
                    "linear",
                    optimizer=self.optimizer,
                    num_warmup_steps=self.hparams["steps_warm_up"],
                    num_training_steps=self.switch_step,
                )
            logtis_y = self.ft_model(all_x)
            loss = F.cross_entropy(logtis_y, all_y)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self.lr_scheduler.step()

        self.cum_delta = self._update_cum_delta(self.ft_model, self.cum_delta)
        all_elements = torch.cat([v.flatten() for v in self.cum_delta.values()])
        delta_mean = all_elements.mean()

        if self.step >= self.switch_step:
            self._mask_model()
        self.step += 1
        return {"loss": loss.item(), "delta_w": delta_mean.item()}

    def _mask_model(self):
        mask_threshold = self.hparams["mask_threshold"]
        mask_type = self.hparams["mask_type"]
        ablat_rate = self.hparams["ablat_rate"]

        mask_dict: dict[str, torch.Tensor] = {}

        # get binarized delta weights
        bi_delta_p = self._binarize(self.cum_delta, mask_threshold)
        bi_delta_c = self._binarize(self.cum_delta_c, mask_threshold)

        for (kp, wp), (kc, wc) in zip(bi_delta_p.items(), bi_delta_c.items(), strict=True):
            assert kp == kc, f"Layer mismatch: {kp} != {kc}"
            assert wp.size() == wc.size(), "layer weight shape mismatch"

            if mask_type == "D":
                mask = (wp == 0.0) & (wc == 1.0)
            elif mask_type == "I":
                mask = (wp == 1.0) & (wc == 1.0)
            elif mask_type == "A":  # union M_I | M_D = top-k of the confounder model
                mask = wc == 1.0
            else:
                raise ValueError(f"Invalid mask type: {mask_type}")

            # multiplicative factor: ablat_rate on selected weights, 1 elsewhere.
            # Must be floating point, a boolean mask would turn any nonzero rate into 1.
            mask_dict[kp] = torch.ones_like(wp).masked_fill_(mask, ablat_rate)

        self.ft_model_masked = copy.deepcopy(self.ft_model)
        with torch.no_grad():
            for name, param in self.ft_model_masked.named_parameters():
                if name in mask_dict:
                    mask_layer = mask_dict[name].to(self.device)
                    param.mul_(mask_layer)
        return

    def predict(self, x):
        if self.step > self.switch_step:
            return self.ft_model_masked(x)
        else:
            return self.ft_model(x)


class AbstractPER(Algorithm):
    """Task Arithmetic (abstract class)
    from https://www.sciencedirect.com/science/article/pii/S1532046425000875.
    """

    def __init__(self, input_shape, num_classes, num_domains, hparams):
        super().__init__(input_shape, num_classes, num_domains, hparams)
        self.step = 0
        self.switch_step = int(0.5 * hparams["steps"])
        self.hparams = hparams
        self.num_classes = num_classes

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.featurizer = networks.Featurizer(input_shape, self.hparams)
        classifier = networks.Classifier(
            self.featurizer.n_outputs,
            num_domains,
        )
        self.base_model = torch.nn.Sequential(
            OrderedDict([("featurizer", self.featurizer), ("classifier", classifier)])
        ).to(self.device)
        self.ft_model = copy.deepcopy(self.base_model).to(self.device)
        self.optimizer = torch.optim.Adam(self.ft_model.parameters(), lr=self.hparams["lr"])
        self.vector_source = None
        self.t_lambda = self.hparams["t_lambda"]

    def update(self, minibatches):
        all_x = torch.cat([x for x, y in minibatches])

        if self.step < self.switch_step:
            # task 1: provenance prediction
            all_d = torch.cat(
                [
                    torch.full((x.shape[0],), i, dtype=torch.int64, device=self.device)
                    for i, (x, y) in enumerate(minibatches)
                ]
            )

            logits_d = self.ft_model(all_x)
            loss = F.cross_entropy(logits_d, all_d)
        else:
            if self.step == self.switch_step:
                # switch to label prediction
                # vector_source = lambda_1 * weight_source - weight_base
                self.vector_source = self.amplify_weights(self.ft_model, self.base_model, self.t_lambda)
                # initialize label prediction label
                classifier = networks.Classifier(
                    self.featurizer.n_outputs,
                    self.num_classes,
                )
                self.ft_model = torch.nn.Sequential(
                    OrderedDict([("featurizer", self.featurizer), ("classifier", classifier)])
                ).to(self.device)
                self.optimizer = torch.optim.Adam(self.ft_model.parameters(), lr=self.hparams["lr"])

            # task 2: label prediction
            all_y = torch.cat([y for x, y in minibatches])
            logtis_y = self.ft_model(all_x)
            loss = F.cross_entropy(logtis_y, all_y)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        if self.step >= self.switch_step:
            # unlearned_model = weight_base - vector_source + vector_main
            #                 = weight_base - vector_source + (lambda_2 * weight_main - weight_base)
            #                 = lambda_2 * weight_main - vector_source
            self.apper = self.amplify_weights(self.ft_model, self.vector_source, 1.0)
        self.step += 1
        return {"loss": loss.item()}

    def amplify_weights(self, weights, weights_base, magnitude=1.0):
        result = copy.deepcopy(weights_base)

        with torch.no_grad():
            for (_name, weight), (_, weight_base), (_, result_param) in zip(
                weights.named_parameters(), weights_base.named_parameters(), result.named_parameters(), strict=True
            ):
                diff = (weight - weight_base) * magnitude
                result_param.copy_(diff)
                del diff
        return result

    def predict(self, x):
        if self.step > self.switch_step:
            return self.apper(x)
        else:
            return self.ft_model(x)


class TAPER(AbstractPER):
    def __init__(self, input_shape, num_classes, num_domains, hparams):
        super().__init__(input_shape, num_classes, num_domains, hparams)


class DAPPER(AbstractPER):
    def __init__(self, input_shape, num_classes, num_domains, hparams):
        super().__init__(input_shape, num_classes, num_domains, hparams)
