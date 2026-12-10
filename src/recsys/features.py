"""Time-aware examples and shared training and serving encoders."""
from dataclasses import dataclass

import pandas as pd


def split_by_time(reviews: pd.DataFrame, validation_start: str, test_start: str):
    validation_start = pd.to_datetime(validation_start, utc=True)
    test_start = pd.to_datetime(test_start, utc=True)
    if validation_start >= test_start:
        raise ValueError("validation_start must precede test_start")
    times = reviews["timestamp"]
    return (
        reviews[times < validation_start].copy(),
        reviews[(times >= validation_start) & (times < test_start)].copy(),
        reviews[times >= test_start].copy(),
    )


def build_examples(reviews: pd.DataFrame, max_history: int) -> pd.DataFrame:
    if max_history < 1:
        raise ValueError("max_history must be positive")
    positives = reviews[reviews.rating >= 4].sort_values(["user_id", "timestamp", "parent_asin"])
    examples = []
    for user, group in positives.groupby("user_id", sort=True):
        history = []
        for _, simultaneous in group.groupby("timestamp", sort=True):
            items = list(dict.fromkeys(simultaneous.parent_asin))
            for item in items:
                if item not in history:
                    examples.append({"user_id": user, "history": history[-max_history:], "target": item})
            history.extend(item for item in items if item not in history)
    return pd.DataFrame(examples, columns=["user_id", "history", "target"])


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
