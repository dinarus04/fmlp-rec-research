# @Time   : 2022/2/14
# @Author : Hui Yu
# @Email  : ishyu@outlook.com

import torch
import random
from torch.utils.data import Dataset

class FMLPRecDataset(Dataset):
    def __init__(self, args, user_seq, test_neg_items=None, data_type='train', timestamps=None):
        self.args = args
        self.max_len = args.max_seq_length
        self.data_type = data_type
        self.test_neg_items = test_neg_items
        self.user_seq = self.split_sequences(user_seq)
        self.timestamps = None if timestamps is None else self.split_sequences(timestamps)

    def split_sequences(self, sequences):
        if self.data_type == "train":
            prefixes = []
            for sequence in sequences:
                train = sequence[-(self.max_len + 2):-2]
                prefixes.extend(train[:end] for end in range(1, len(train) + 1))
            return prefixes
        if self.data_type == "valid":
            return [sequence[:-1] for sequence in sequences]
        return sequences

    def time_features(self, index):
        # All calendar features depend only on the visible prefix.
        times = self.timestamps[index][:-1][-self.max_len:]
        if self.args.time_mode in ("gap", "gap_concat"):
            features = [1] if times else []  # first event has no observed previous gap
            for previous, current in zip(times, times[1:]):
                days = (current - previous) // 86400
                bucket = min((1 + days).bit_length() - 1, 15)
                features.append(2 + bucket)
        else:
            width = self.args.grid_days * 86400
            bins = [t // width for t in times]
            # 1..L are visible bins, -1 precedes the grid, 0 is sequence padding.
            slots = [self.max_len - (bins[-1] - b) for b in bins]
            features = [slot if slot > 0 else -1 for slot in slots]
        return torch.tensor([0] * (self.max_len - len(times)) + features, dtype=torch.long)

    def __len__(self):
        return len(self.user_seq)

    def __getitem__(self, index):
        items = self.user_seq[index]
        input_ids = items[:-1]
        answer = items[-1]

        seq_set = set(items)
        neg_answer = neg_sample(seq_set, self.args.item_size)

        pad_len = self.max_len - len(input_ids)
        input_ids = [0] * pad_len + input_ids
        input_ids = input_ids[-self.max_len:]
        assert len(input_ids) == self.max_len
        # Associated Attribute Prediction
        # Masked Attribute Prediction

        if self.test_neg_items is not None:
            test_samples = self.test_neg_items[index]

            cur_tensors = (
                torch.tensor(index, dtype=torch.long),  # user_id for testing
                torch.tensor(input_ids, dtype=torch.long),
                #torch.tensor(attribute, dtype=torch.long),
                torch.tensor(answer, dtype=torch.long),
                torch.tensor(neg_answer, dtype=torch.long),
                torch.tensor(test_samples, dtype=torch.long),
            )
        else:
            cur_tensors = (
                torch.tensor(index, dtype=torch.long),  # user_id for testing
                torch.tensor(input_ids, dtype=torch.long),
                #torch.tensor(attribute, dtype=torch.long),
                torch.tensor(answer, dtype=torch.long),
                torch.tensor(neg_answer, dtype=torch.long),
            )

        if self.timestamps is not None and self.args.time_mode != "none":
            cur_tensors += (self.time_features(index),)
        if getattr(self.args, "decay_half_life_days", None) is not None:
            times = self.timestamps[index][:-1][-self.max_len:]
            ages = [(times[-1] - t) / 86400 for t in times]
            ages = [0.] * (self.max_len - len(ages)) + ages
            cur_tensors += (torch.tensor(ages, dtype=torch.float32),)
        return cur_tensors

def neg_sample(item_set, item_size):  # 前闭后闭
    item = random.randint(1, item_size - 1)
    while item in item_set:
        item = random.randint(1, item_size - 1)
    return item
