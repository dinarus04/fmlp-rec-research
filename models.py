# @Time   : 2022/2/13
# @Author : Hui Yu
# @Email  : ishyu@outlook.com

import torch
import torch.nn as nn
from modules import Encoder, LayerNorm

class FMLPRecModel(nn.Module):
    def __init__(self, args):
        super(FMLPRecModel, self).__init__()
        self.args = args
        self.item_embeddings = nn.Embedding(args.item_size, args.hidden_size, padding_idx=0)
        self.position_embeddings = nn.Embedding(args.max_seq_length, args.hidden_size)
        self.LayerNorm = LayerNorm(args.hidden_size, eps=1e-12)
        self.dropout = nn.Dropout(args.hidden_dropout_prob)
        self.soft_popularity_gate = getattr(args, 'soft_popularity_gate', False)
        if self.soft_popularity_gate:
            self.popularity_head = nn.Linear(args.hidden_size + 1, 3)
            self.register_buffer('item_log_popularity', torch.as_tensor(args.item_log_popularity, dtype=torch.float32))
            self.register_buffer('popularity_thresholds', torch.as_tensor(args.popularity_thresholds, dtype=torch.float32))
        self.item_encoder = Encoder(args)

        self.apply(self.init_weights)

    def add_position_embedding(self, sequence):
        seq_length = sequence.size(1)
        position_ids = torch.arange(seq_length, dtype=torch.long, device=sequence.device)
        position_ids = position_ids.unsqueeze(0).expand_as(sequence)
        item_embeddings = self.item_embeddings(sequence)
        position_embeddings = self.position_embeddings(position_ids)
        sequence_emb = item_embeddings + position_embeddings
        sequence_emb = self.LayerNorm(sequence_emb)
        sequence_emb = self.dropout(sequence_emb)

        return sequence_emb

    # same as SASRec
    def popularity_routing(self, input_ids, sequence_emb):
        mask = input_ids.ne(0)
        lengths = mask.sum(dim=1)
        denom = lengths.clamp(min=1).to(sequence_emb.dtype)
        pooled = (sequence_emb * mask.unsqueeze(-1)).sum(dim=1) / denom.unsqueeze(-1)
        popularity = (self.item_log_popularity[input_ids] * mask).sum(dim=1) / denom
        logits = self.popularity_head(torch.cat((pooled, popularity.unsqueeze(-1)), dim=-1))
        # A label is defined only for non-empty observed histories.
        labels = (popularity.unsqueeze(-1) > self.popularity_thresholds).sum(dim=-1).long()
        return logits, labels, lengths > 0

    def forward(self, input_ids, mask_padding_before_fft=False, return_gate=False):
        attention_mask = (input_ids > 0).long()
        extended_attention_mask = attention_mask.unsqueeze(1).unsqueeze(2) # torch.int64
        max_len = attention_mask.size(-1)
        attn_shape = (1, max_len, max_len)
        subsequent_mask = torch.triu(torch.ones(attn_shape, device=input_ids.device), diagonal=1)
        subsequent_mask = (subsequent_mask == 0).unsqueeze(1)
        subsequent_mask = subsequent_mask.long()

        extended_attention_mask = extended_attention_mask * subsequent_mask
        extended_attention_mask = extended_attention_mask.to(dtype=next(self.parameters()).dtype) # fp16 compatibility
        extended_attention_mask = (1.0 - extended_attention_mask) * -10000.0

        sequence_emb = self.add_position_embedding(input_ids)
        gate_logits = labels = valid_history = gate_weights = None
        if self.soft_popularity_gate:
            gate_logits, labels, valid_history = self.popularity_routing(input_ids, sequence_emb)
            gate_weights = torch.softmax(gate_logits, dim=-1)

        item_encoded_layers = self.item_encoder(sequence_emb,
                                                extended_attention_mask,
                                                output_all_encoded_layers=True,
                                                padding_mask=attention_mask.bool() if mask_padding_before_fft else None,
                                                gate_weights=gate_weights,
                                                )
        sequence_output = item_encoded_layers[-1]

        if return_gate:
            return sequence_output, gate_logits, labels, valid_history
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
