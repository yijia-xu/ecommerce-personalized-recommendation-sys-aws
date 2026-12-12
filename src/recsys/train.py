"""Train a Two Tower retrieval model on chronological review examples."""
from dataclasses import dataclass
from collections import defaultdict

import pandas as pd
import torch

from .artifacts import ModelBundle
from .encoder import FeatureEncoder
from .features import build_examples
from .model import ItemTower, UserTower, retrieval_loss
from .popularity import fit_popularity


@dataclass
class TrainConfig:
    dimension: int = 32
    epochs: int = 5
    batch_size: int = 64
    max_history: int = 20
    learning_rate: float = 0.003
    seed: int = 42
    user_mask_rate: float = 0.1


def training_state(train: pd.DataFrame, max_history: int):
    seen, histories = defaultdict(set), defaultdict(list)
    for row in train.sort_values(["timestamp", "parent_asin"]).itertuples():
        seen[row.user_id].add(row.parent_asin)
        if row.rating >= 4 and row.parent_asin not in histories[row.user_id]:
            histories[row.user_id].append(row.parent_asin)
    return ({u: sorted(items) for u, items in seen.items()},
            {u: items[-max_history:] for u, items in histories.items()})


def train_model(train: pd.DataFrame, products: dict[str, str], config: TrainConfig,
                version: str, cutoff: str) -> ModelBundle:
    if config.dimension < 1 or config.epochs < 1 or config.batch_size < 2:
        raise ValueError("Invalid training configuration")
    if not 0 <= config.user_mask_rate <= 1:
        raise ValueError("user_mask_rate must be between zero and one")
    examples = build_examples(train, config.max_history)
    if examples.empty:
        raise ValueError("Training requires positive reviews")
    encoder = FeatureEncoder.fit(train, products, config.max_history)
    torch.manual_seed(config.seed)
    torch.set_num_threads(1)
    user = UserTower(len(encoder.users) + 2, len(encoder.items) + 2,
                     len(encoder.categories) + 2, config.dimension)
    item = ItemTower(len(encoder.items) + 2, len(encoder.categories) + 2, config.dimension)
    optimizer = torch.optim.Adam(list(user.parameters()) + list(item.parameters()), lr=config.learning_rate)
    generator = torch.Generator().manual_seed(config.seed)
    records = examples.to_dict("records")
    for _ in range(config.epochs):
        order = torch.randperm(len(records), generator=generator).tolist()
        for start in range(0, len(order), config.batch_size):
            batch = [records[i] for i in order[start:start + config.batch_size]]
            if len(batch) < 2:
                continue
            encoded = [encoder.encode_user(r["user_id"], r["history"]) for r in batch]
            uid = torch.tensor([x[0] for x in encoded])
            uid[torch.rand(len(uid), generator=generator) < config.user_mask_rate] = 1
            history = torch.tensor([x[1] for x in encoded])
            categories = torch.tensor([x[2] for x in encoded])
            mask = torch.tensor([x[3] for x in encoded], dtype=torch.bool)
            targets = torch.tensor([encoder.items[r["target"]] for r in batch])
            target_categories = torch.tensor([encoder.item_categories[r["target"]] for r in batch])
            scores = user(uid, history, categories, mask) @ item(targets, target_categories).T
            loss = retrieval_loss(scores, targets, [x[1] for x in encoded])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    user.eval()
    item.eval()
    catalog = sorted(encoder.items)
    with torch.no_grad():
        vectors = item(torch.tensor([encoder.items[p] for p in catalog]),
                       torch.tensor([encoder.item_categories[p] for p in catalog]))
    seen, histories = training_state(train, config.max_history)
    return ModelBundle(version, cutoff, config.dimension, encoder, user, item, vectors, catalog,
                       fit_popularity(train, min_count=1), seen, histories)
