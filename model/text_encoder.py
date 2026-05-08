import torch
import torch.nn as nn
from transformers import BertModel


class TextEncoder(nn.Module):
    def __init__(self, bert_name="bert-base-multilingual-cased", hidden_dim=256):
        super().__init__()

        self.bert = BertModel.from_pretrained(bert_name)

        bert_dim = self.bert.config.hidden_size

        # 将 BERT 输出统一映射
        self.proj = nn.Linear(bert_dim, hidden_dim)

        # 字段级 attention
        self.attn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )

        self.fields = ["title", "tags", "description", "category", "user_id"]

    def encode_field(self, input_ids, mask):
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=mask
        )
        cls = outputs.last_hidden_state[:, 0]  # [CLS]
        return self.proj(cls)

    def forward(self, text_dict):
        field_embeddings = []

        for field in self.fields:
            input_ids, mask = text_dict[field]
            emb = self.encode_field(input_ids, mask)
            field_embeddings.append(emb)

        # [B, F, D]
        x = torch.stack(field_embeddings, dim=1)

        # attention
        scores = self.attn(x)          # [B, F, 1]
        weights = torch.softmax(scores, dim=1)

        out = (x * weights).sum(dim=1)  # [B, D]

        return out