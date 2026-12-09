# @Time   : 2022/2/13
# @Author : Hui Yu
# @Email  : ishyu@outlook.com

import torch
import torch.nn as nn
from modules import Encoder, LayerNorm

def normalized_decay(input_ids, age_days, half_life_days):
    valid = input_ids.ne(0)
    weights = torch.exp2(-age_days / half_life_days)
    count = valid.sum(dim=1, keepdim=True)
    mean_square = (weights.square() * valid).sum(dim=1, keepdim=True) / count.clamp(min=1)
    rms = torch.where(count > 0, mean_square, 1.).sqrt()
    return torch.where(valid, weights / rms, 1.)


def prefix_alpha(ids, embeddings):
    pairs = ids[:, 1:].ne(0) & ids[:, :-1].ne(0)
    vectors = embeddings.detach()
    similarity = nn.functional.cosine_similarity(vectors[:, :-1], vectors[:, 1:], dim=-1)
    count = pairs.sum(dim=1)
    distance = ((1 - similarity.clamp(-1, 1)) * pairs).sum(dim=1)
    alpha = torch.where(count > 0, distance / (2 * count.clamp_min(1)), 0.5)
    return alpha[:, None, None]


class FMLPRecModel(nn.Module):
    def __init__(self, args):
        super(FMLPRecModel, self).__init__()
        self.args = args
        self.use_attention = args.no_filters
        self.item_embeddings = nn.Embedding(args.item_size, args.hidden_size, padding_idx=0)
        self.position_embeddings = nn.Embedding(args.max_seq_length, args.hidden_size)
        self.LayerNorm = LayerNorm(args.hidden_size, eps=1e-12)
        self.dropout = nn.Dropout(args.hidden_dropout_prob)
        self.item_encoder = Encoder(args)

        self.apply(self.init_weights)

        if getattr(args, "time_mode", "none") in ("gap", "gap_concat"):
            # Keep the sampler and dropout RNG aligned with the baseline.
            with torch.random.fork_rng(devices=[]):
                self.gap_embeddings = nn.Embedding(18, args.hidden_size, padding_idx=0)
                nn.init.normal_(self.gap_embeddings.weight, std=args.initializer_range)
                with torch.no_grad():
                    self.gap_embeddings.weight[0].zero_()
                if args.time_mode == "gap_concat":
                    self.gap_projection = nn.Linear(2 * args.hidden_size, args.hidden_size)
                    self.init_weights(self.gap_projection)

    def pool_calendar_bins(self, embeddings, slots):
        # Accumulate visible events into bins. Multiple reviews in a bin share its mean.
        batch, length, hidden = embeddings.shape
        idx = (slots - 1).clamp(min=0)
        visible = (slots > 0).unsqueeze(-1).to(embeddings.dtype)
        sums = torch.zeros_like(embeddings).scatter_add(
            1, idx.unsqueeze(-1).expand(-1, -1, hidden), embeddings * visible)
        counts = embeddings.new_zeros(batch, length, 1).scatter_add(1, idx.unsqueeze(-1), visible)
        pooled = sums / counts.clamp(min=1)
        # Before the first known event, preserve the baseline's padding embedding.
        first = torch.where(slots == 0, length + 1, slots).amin(dim=1, keepdim=True)
        before_history = torch.arange(1, length + 1, device=slots.device) < first
        padding = self.item_embeddings(torch.zeros_like(slots))
        return torch.where(before_history.unsqueeze(-1), padding, pooled)

    def add_position_embedding(self, sequence, time_features=None, item_embeddings=None):
        seq_length = sequence.size(1)
        position_ids = torch.arange(seq_length, dtype=torch.long, device=sequence.device)
        position_ids = position_ids.unsqueeze(0).expand_as(sequence)
        if item_embeddings is None:
            item_embeddings = self.item_embeddings(sequence)
        if time_features is not None:
            if self.args.time_mode == "gap":
                item_embeddings = item_embeddings + self.gap_embeddings(time_features)
            elif self.args.time_mode == "gap_concat":
                features = torch.cat((item_embeddings, self.gap_embeddings(time_features)), dim=-1)
                item_embeddings = self.gap_projection(features)
            elif self.args.time_mode == "grid":
                item_embeddings = self.pool_calendar_bins(item_embeddings, time_features)
        position_embeddings = self.position_embeddings(position_ids)
        sequence_emb = item_embeddings + position_embeddings
        sequence_emb = self.LayerNorm(sequence_emb)
        sequence_emb = self.dropout(sequence_emb)

        return sequence_emb

    def _sasrec_attention_mask(self, input_ids):
        attention_mask = (input_ids > 0).long()
        extended_attention_mask = attention_mask.unsqueeze(1).unsqueeze(2) # torch.int64
        max_len = attention_mask.size(-1)
        attn_shape = (1, max_len, max_len)
        subsequent_mask = torch.triu(torch.ones(attn_shape, device=input_ids.device), diagonal=1)
        subsequent_mask = (subsequent_mask == 0).unsqueeze(1)
        subsequent_mask = subsequent_mask.long()

        extended_attention_mask = extended_attention_mask * subsequent_mask
        extended_attention_mask = extended_attention_mask.to(dtype=next(self.parameters()).dtype) # fp16 compatibility
        return (1.0 - extended_attention_mask) * -10000.0

    def forward(self, input_ids, time_features=None, age_days=None):
        half_life = getattr(self.args, "decay_half_life_days", None)
        if half_life is not None and self.args.time_mode == "none":
            # The base dataset supplies only ages. The gap dataset supplies buckets, then ages.
            age_days, time_features = time_features, None
        attention_mask = self._sasrec_attention_mask(input_ids) if self.use_attention else None
        items = self.item_embeddings(input_ids)
        filter_context = None
        if getattr(self.args, "model_name", "") == "drift_adaptive":
            filter_context = prefix_alpha(input_ids, items)
        sequence_emb = self.add_position_embedding(input_ids, time_features, items)

        if getattr(self.args, "model_name", "") == "causal_fft":
            filter_context = input_ids.ne(0).unsqueeze(-1)
            sequence_emb = sequence_emb * filter_context

        if half_life is not None:
            weights = normalized_decay(input_ids, age_days, half_life)
            sequence_emb = sequence_emb * weights.unsqueeze(-1)

        item_encoded_layers = self.item_encoder(sequence_emb,
                                                attention_mask,
                                                output_all_encoded_layers=True,
                                                filter_context=filter_context,
                                                )
        sequence_output = item_encoded_layers[-1]

        return sequence_output

    def init_weights(self, module):
        """ Initialize the weights.
        """
        if isinstance(module, (nn.Linear, nn.Embedding)):
            # Slightly different from the TF version which uses truncated_normal for initialization
            # cf https://github.com/pytorch/pytorch/pull/5617
            module.weight.data.normal_(mean=0.0, std=self.args.initializer_range)
        elif isinstance(module, LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)
        if isinstance(module, nn.Linear) and module.bias is not None:
            module.bias.data.zero_()
