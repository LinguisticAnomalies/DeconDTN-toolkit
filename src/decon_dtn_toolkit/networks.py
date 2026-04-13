import torch
from torch import nn
import torch.nn.functional as F
from transformers import AutoModel
import copy


def Classifier(in_features, out_features, is_nonlinear=False):
    if is_nonlinear:
        return torch.nn.Sequential(
            torch.nn.Linear(in_features, in_features // 2),
            torch.nn.ReLU(),
            torch.nn.Linear(in_features // 2, in_features // 4),
            torch.nn.ReLU(),
            torch.nn.Linear(in_features // 4, out_features))
    else:
        return torch.nn.Linear(in_features, out_features)


def Featurizer(input_shape, hparams):
    """Auto-select an appropriate featurizer for the given input shape."""
    if input_shape == 1:
        return TextEncoder(hparams["model_id"])
    elif input_shape == 2:
        return TextEncoder_NLI(hparams["model_id"])


class MLP(nn.Module):
    """Just  an MLP"""

    def __init__(self, n_inputs, n_outputs, hparams):
        super(MLP, self).__init__()
        self.input = nn.Linear(n_inputs, hparams['mlp_width'])
        self.dropout = nn.Dropout(hparams['mlp_dropout'])
        self.hiddens = nn.ModuleList([
            nn.Linear(hparams['mlp_width'], hparams['mlp_width'])
            for _ in range(hparams['mlp_depth']-2)])
        self.output = nn.Linear(hparams['mlp_width'], n_outputs)
        self.n_outputs = n_outputs
        self.activation = nn.Identity()  # for URM; does not affect other algorithms

    def forward(self, x):
        x = self.input(x)
        x = self.dropout(x)
        x = F.relu(x)
        for hidden in self.hiddens:
            x = hidden(x)
            x = self.dropout(x)
            x = F.relu(x)
        x = self.output(x)
        x = self.activation(x)  # for URM; does not affect other algorithms
        return x


class TextEncoder(torch.nn.Module):
    """Text encoder with Mean Pooling"""

    def __init__(self, model_id='sentence-transformers/all-MiniLM-L6-v2'):
        super(TextEncoder, self).__init__()
        self.encoder = AutoModel.from_pretrained(model_id)
        self.n_outputs = self.encoder.config.hidden_size

    def mean_pooling(self, model_output, attention_mask):
        # First element of model_output contains all token embeddings
        token_embeddings = model_output[0]
        input_mask_expanded = attention_mask.unsqueeze(
            -1).expand(token_embeddings.size()).float()
        return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)

    def forward(self, x):
        # x = [batch_size, n_dim ,encoded_input + attention_mask]
        inputs = {
            'input_ids': x[:, :, 0],
            'attention_mask': x[:, :, 1]
        }
        output = self.encoder(**inputs)
        if hasattr(output, 'pooler_output'):
            return output.last_hidden_state[:, 0, :]
        else:
            # Perform pooling
            pooler_output = self.mean_pooling(output, inputs['attention_mask'])
            # Normalize embeddings
            pooler_output = F.normalize(pooler_output, p=2, dim=1)
            return pooler_output


class TextEncoder_NLI(TextEncoder):
    """TextEncoder for Natural Language Inference"""

    def __init__(self, hparams):
        super(TextEncoder_NLI, self).__init__(
            model_id='sentence-transformers/all-MiniLM-L6-v2')
        self.n_outputs = self.encoder.config.hidden_size * 4

    def forward(self, x):
        # x = [batch_size, n_text, n_dim ,encoded_input + attention_mask]
        premise_embedding = super().forward(x[:, 0, :, :])
        hypothesis_embedding = super().forward(x[:, 1, :, :])
        difference = premise_embedding - hypothesis_embedding
        product = premise_embedding * hypothesis_embedding
        embeddings = torch.cat(
            [premise_embedding, hypothesis_embedding, difference, product], dim=-1)
        return embeddings


class WholeFish(nn.Module):
    def __init__(self, model_id, num_classes, hparams, weights=None):
        super(WholeFish, self).__init__()
        featurizer = Featurizer(model_id, hparams)
        classifier = Classifier(
            featurizer.n_outputs,
            num_classes,
            hparams['nonlinear_classifier'])
        self.net = nn.Sequential(
            featurizer, classifier
        )
        if weights is not None:
            self.load_state_dict(copy.deepcopy(weights))

    def reset_weights(self, weights):
        self.load_state_dict(copy.deepcopy(weights))

    def forward(self, x):
        return self.net(x)
