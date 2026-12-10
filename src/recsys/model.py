"""Two Tower retrieval model and contrastive objective."""
import torch
from torch import nn
from torch.nn import functional as F


class UserTower(nn.Module):
    def __init__(self, n_users: int, n_items: int, n_categories: int, dimension: int):
        super().__init__()
        self.user = nn.Embedding(n_users, dimension, padding_idx=0)
        self.item = nn.Embedding(n_items, dimension, padding_idx=0)
        self.category = nn.Embedding(n_categories, dimension, padding_idx=0)
        self.network = nn.Sequential(nn.Linear(dimension * 3, dimension * 2), nn.ReLU(),
                                     nn.Linear(dimension * 2, dimension))

    def forward(self, user_ids, history_ids, history_categories, mask):
        weights = mask.unsqueeze(-1).float()
        denominator = weights.sum(dim=1).clamp(min=1)
        items = (self.item(history_ids) * weights).sum(dim=1) / denominator
        categories = (self.category(history_categories) * weights).sum(dim=1) / denominator
        return self.network(torch.cat([self.user(user_ids), items, categories], dim=-1))


class ItemTower(nn.Module):
    def __init__(self, n_items: int, n_categories: int, dimension: int):
        super().__init__()
        self.item = nn.Embedding(n_items, dimension, padding_idx=0)
        self.category = nn.Embedding(n_categories, dimension, padding_idx=0)
        self.network = nn.Sequential(nn.Linear(dimension * 2, dimension * 2), nn.ReLU(),
                                     nn.Linear(dimension * 2, dimension))

    def forward(self, item_ids, categories):
        return self.network(torch.cat([self.item(item_ids), self.category(categories)], dim=-1))


def retrieval_loss(scores: torch.Tensor, targets: torch.Tensor, histories: list[list[int]]) -> torch.Tensor:
    """Mask duplicate targets and prior positives from each row's negatives."""
    mask = torch.zeros_like(scores, dtype=torch.bool)
    ids = targets.tolist()
    for row, target in enumerate(ids):
        prior = set(histories[row])
        for col, candidate in enumerate(ids):
            if row != col and (candidate == target or candidate in prior):
                mask[row, col] = True
    return F.cross_entropy(scores.masked_fill(mask.to(scores.device), float("-inf")),
                           torch.arange(len(ids), device=scores.device))
