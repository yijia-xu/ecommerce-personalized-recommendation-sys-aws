"""Dependency-free inference for an exported Two Tower model."""
from dataclasses import dataclass
import json
from pathlib import Path


@dataclass
class PortableEncoder:
    users: dict[str, int]
    items: dict[str, int]
    categories: dict[str, int]
    item_categories: dict[str, int]
    max_history: int

    def encode_user(self, user: str, history: list[str]):
        history = history[-self.max_history:]
        padding = self.max_history - len(history)
        return (self.users.get(user, 1),
                [0] * padding + [self.items.get(p, 1) for p in history],
                [0] * padding + [self.item_categories.get(p, 1) for p in history],
                [False] * padding + [True] * len(history))


def _linear(vector, weights, bias):
    return [sum(w * x for w, x in zip(row, vector)) + b
            for row, b in zip(weights, bias)]


@dataclass
class PortableBundle:
    version: str
    cutoff: str
    dimension: int
    encoder: PortableEncoder
    user_weights: dict
    item_vectors: list
    catalog: list[str]
    popularity: list[str]
    seen: dict[str, list[str]]
    histories: dict[str, list[str]]

    def scores(self, user: str, history: list[str]) -> list[float]:
        uid, ids, cats, mask = self.encoder.encode_user(user, history)
        weights = self.user_weights
        count = max(sum(mask), 1)
        item_pool = [sum(weights["item.weight"][i][d] for i, keep in zip(ids, mask) if keep) / count
                     for d in range(self.dimension)]
        category_pool = [sum(weights["category.weight"][i][d] for i, keep in zip(cats, mask) if keep) / count
                         for d in range(self.dimension)]
        vector = weights["user.weight"][uid] + item_pool + category_pool
        hidden = _linear(vector, weights["network.0.weight"], weights["network.0.bias"])
        hidden = [max(x, 0.0) for x in hidden]
        vector = _linear(hidden, weights["network.2.weight"], weights["network.2.bias"])
        return [sum(a * b for a, b in zip(vector, item)) for item in self.item_vectors]


def load_portable(path: str | Path) -> PortableBundle:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.pop("format_version", None) != 1:
        raise ValueError("Unsupported portable bundle format")
    data["encoder"] = PortableEncoder(**data["encoder"])
    bundle = PortableBundle(**data)
    if (bundle.dimension < 1 or bundle.encoder.max_history < 1
            or len(bundle.catalog) != len(bundle.item_vectors)
            or set(bundle.catalog) != set(bundle.encoder.items)
            or any(len(row) != bundle.dimension for row in bundle.item_vectors)):
        raise ValueError("Invalid portable bundle dimensions or catalog")
    return bundle
