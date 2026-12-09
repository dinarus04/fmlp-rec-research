"""PyTorch implementation of the ID-only model in github.com/kang205/SASRec."""
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset

from datasets import neg_sample
from trainers import FMLPRecTrainer


class SASRecBlock(nn.Module):
    def __init__(self, args):
        super().__init__()
        width = args.hidden_size
        self.heads = args.num_attention_heads
        self.query_norm = nn.LayerNorm(width, eps=1e-8)
        self.query = nn.Linear(width, width)
        self.key = nn.Linear(width, width)
        self.value = nn.Linear(width, width)
        self.attention_dropout = args.attention_probs_dropout_prob
        self.ff_norm = nn.LayerNorm(width, eps=1e-8)
        self.feed_forward = nn.Sequential(
            nn.Linear(width, width), nn.ReLU(), nn.Dropout(args.hidden_dropout_prob),
            nn.Linear(width, width), nn.Dropout(args.hidden_dropout_prob),
        )

    def split_heads(self, x):
        batch, length, width = x.shape
        return x.reshape(batch, length, self.heads, width // self.heads).transpose(1, 2)

    def mix(self, x, allowed):
        normalized = self.query_norm(x)
        attention = F.scaled_dot_product_attention(
            self.split_heads(self.query(normalized)), self.split_heads(self.key(x)),
            self.split_heads(self.value(x)), attn_mask=allowed,
            dropout_p=self.attention_dropout if self.training else 0.,
        )
        return normalized + attention.transpose(1, 2).reshape_as(x)

    def forward(self, x, allowed):
        hidden = self.ff_norm(self.mix(x, allowed))
        return hidden + self.feed_forward(hidden)


class OriginalSASRec(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.item_embeddings = nn.Embedding(args.item_size, args.hidden_size, padding_idx=0)
        self.positions = nn.Embedding(args.max_seq_length, args.hidden_size)
        self.dropout = nn.Dropout(args.hidden_dropout_prob)
        self.blocks = nn.ModuleList(SASRecBlock(args) for _ in range(args.num_hidden_layers))
        self.output_norm = nn.LayerNorm(args.hidden_size, eps=1e-8)
        for layer in self.modules():
            if isinstance(layer, (nn.Embedding, nn.Linear)):
                nn.init.xavier_uniform_(layer.weight)
            if isinstance(layer, nn.Linear):
                nn.init.zeros_(layer.bias)
        with torch.no_grad():
            self.item_embeddings.weight[0].zero_()

    def forward(self, ids):
        positions = torch.arange(ids.size(1), device=ids.device)
        visible = ids.ne(0)
        causal = positions[:, None] >= positions[None, :]
        # Padding queries attend to themselves and are discarded after each block.
        allowed = (causal & visible[:, None, :]) | torch.eye(ids.size(1), device=ids.device, dtype=torch.bool)
        x = self.item_embeddings(ids) * math.sqrt(self.args.hidden_size) + self.positions(positions)
        x = self.dropout(x) * visible.unsqueeze(-1)
        for block in self.blocks:
            x = block(x, allowed[:, None]) * visible.unsqueeze(-1)
        return self.output_norm(x)


class SASRecTrainingDataset(Dataset):
    def __init__(self, args, histories):
        self.length = args.max_seq_length
        self.item_size = args.item_size
        self.samples = []
        for history in histories:
            train = history[:-2]
            if len(train) >= 2:
                seen = set(train)
                if len(seen) == self.item_size - 1:
                    raise ValueError("No unseen item available for a training negative")
                self.samples.append((train[-(self.length + 1):], seen))
        if not self.samples:
            raise ValueError("SASRec requires at least one train history with two events")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sequence, seen = self.samples[index]
        pad = [0] * (self.length + 1 - len(sequence))
        positives = sequence[1:]
        negatives = [neg_sample(seen, self.item_size) for _ in positives]
        return (index, torch.tensor(pad + sequence[:-1]), torch.tensor(pad + positives),
                torch.tensor(pad + negatives))


class OriginalSASRecTrainer(FMLPRecTrainer):
    def cross_entropy(self, seq_out, pos_ids, neg_ids):
        pos = (seq_out * self.model.item_embeddings(pos_ids)).sum(-1)
        neg = (seq_out * self.model.item_embeddings(neg_ids)).sum(-1)
        active = pos_ids.ne(0)
        return ((F.softplus(-pos) + F.softplus(neg)) * active).sum() / active.sum()
