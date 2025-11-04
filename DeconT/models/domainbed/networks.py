import torch
import torch.nn.functional as F
from transformers import AutoModel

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
    
    
class SentenceBERT(torch.nn.Module):
    """Sentence BERT"""

    def __init__(self, model_id='sentence-transformers/all-MiniLM-L6-v2'):
        super(SentenceBERT, self).__init__()
        self.sentence_bert = AutoModel.from_pretrained(model_id)
        self.n_outputs = self.sentence_bert.config.hidden_size

    def mean_pooling(self, model_output, attention_mask):
        token_embeddings = model_output[0] #First element of model_output contains all token embeddings
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)

    def forward(self, x):
        # x = [batch_size, n_dim ,encoded_input + attention_mask]
        encoded_input, attention_mask = x[:, :, 0], x[:, :, 1]
        # Compute token embeddings
        model_output = self.sentence_bert(encoded_input, attention_mask)
        # Perform pooling
        sentence_embeddings = self.mean_pooling(model_output, attention_mask)
        # Normalize embeddings
        sentence_embeddings = F.normalize(sentence_embeddings, p=2, dim=1)
        return sentence_embeddings