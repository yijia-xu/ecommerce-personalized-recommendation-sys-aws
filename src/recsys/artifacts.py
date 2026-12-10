"""Versioned model bundles for inference."""
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from .features import FeatureEncoder
from .model import ItemTower, UserTower


@dataclass
class ModelBundle:
    version: str
    cutoff: str
    dimension: int
    encoder: FeatureEncoder
    user_tower: UserTower
    item_tower: ItemTower
    item_vectors: torch.Tensor
    catalog: list[str]
    popularity: list[str]
    seen: dict[str, list[str]]
    histories: dict[str, list[str]]


def save_bundle(bundle: ModelBundle, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": bundle.version, "cutoff": bundle.cutoff, "dimension": bundle.dimension,
        "encoder": asdict(bundle.encoder), "user_weights": bundle.user_tower.state_dict(),
        "item_weights": bundle.item_tower.state_dict(), "item_vectors": bundle.item_vectors.cpu(),
        "catalog": bundle.catalog, "popularity": bundle.popularity, "seen": bundle.seen,
        "histories": bundle.histories,
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def load_bundle(path: str | Path) -> ModelBundle:
    data = torch.load(path, map_location="cpu", weights_only=True)
    encoder = FeatureEncoder(**data["encoder"])
    dims = data["dimension"]
    user = UserTower(len(encoder.users) + 2, len(encoder.items) + 2, len(encoder.categories) + 2, dims)
    item = ItemTower(len(encoder.items) + 2, len(encoder.categories) + 2, dims)
    user.load_state_dict(data["user_weights"])
    item.load_state_dict(data["item_weights"])
    vectors = data["item_vectors"]
    catalog = data["catalog"]
    if vectors.shape != (len(catalog), dims) or set(catalog) != set(encoder.items):
        raise ValueError("Model bundle catalog and vector dimensions do not match")
    user.eval()
    item.eval()
    return ModelBundle(data["version"], data["cutoff"], dims, encoder, user, item, vectors,
                       catalog, data["popularity"], data["seen"], data["histories"])
