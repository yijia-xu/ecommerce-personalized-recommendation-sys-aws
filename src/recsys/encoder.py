"""Shared feature encoding for training and inference."""
from __future__ import annotations
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd


@dataclass
class FeatureEncoder:
    users: dict[str, int]
    items: dict[str, int]
    categories: dict[str, int]
    item_categories: dict[str, int]
    max_history: int

    @classmethod
    def fit(cls, train: pd.DataFrame, products: dict[str, str], max_history: int = 20):
        if max_history < 1:
            raise ValueError("max_history must be positive")
        users = {v: i + 2 for i, v in enumerate(sorted(set(train.user_id)))}
        items = {v: i + 2 for i, v in enumerate(sorted(set(train.parent_asin)))}
        categories = {v: i + 2 for i, v in enumerate(sorted({products[p] for p in items if p in products}))}
        item_categories = {p: categories.get(products.get(p), 1) for p in items}
        return cls(users, items, categories, item_categories, max_history)

    def encode_user(self, user: str, history: list[str]):
        history = history[-self.max_history:]
        padding = self.max_history - len(history)
        ids = [0] * padding + [self.items.get(p, 1) for p in history]
        cats = [0] * padding + [self.item_categories.get(p, 1) for p in history]
        return self.users.get(user, 1), ids, cats, [False] * padding + [True] * len(history)
