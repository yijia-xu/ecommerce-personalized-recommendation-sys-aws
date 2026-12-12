"""Score a bounded catalog with a versioned Two Tower bundle."""
from __future__ import annotations
from typing import TYPE_CHECKING

from .portable import PortableBundle

if TYPE_CHECKING:
    from .artifacts import ModelBundle
from .popularity import rank_popularity


def retrieve(bundle: ModelBundle, user_id: str, history: list[str], seen: set[str],
             k: int = 10) -> list[str]:
    if k < 1:
        raise ValueError("k must be positive")
    excluded = set(seen) | set(history)
    if user_id not in bundle.encoder.users and not any(p in bundle.encoder.items for p in history):
        return rank_popularity(bundle.popularity, excluded, k)
    if isinstance(bundle, PortableBundle):
        scores = bundle.scores(user_id, history)
    else:
        import torch
        uid, ids, categories, mask = bundle.encoder.encode_user(user_id, history)
        with torch.no_grad():
            vector = bundle.user_tower(torch.tensor([uid]), torch.tensor([ids]),
                                       torch.tensor([categories]), torch.tensor([mask], dtype=torch.bool))
            scores = (vector @ bundle.item_vectors.T).squeeze(0).tolist()
    ranked = sorted(zip(bundle.catalog, scores), key=lambda pair: (-pair[1], pair[0]))
    return [item for item, _ in ranked if item not in excluded][:k]
