"""Export a trained PyTorch bundle for dependency-free Lambda inference."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

from .artifacts import load_bundle


def export_portable(bundle, path: str | Path) -> None:
    payload = {
        "format_version": 1, "version": bundle.version, "cutoff": bundle.cutoff,
        "dimension": bundle.dimension, "encoder": asdict(bundle.encoder),
        "user_weights": {key: value.detach().cpu().tolist()
                         for key, value in bundle.user_tower.state_dict().items()},
        "item_vectors": bundle.item_vectors.detach().cpu().tolist(),
        "catalog": bundle.catalog, "popularity": bundle.popularity,
        "seen": bundle.seen, "histories": bundle.histories,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle")
    parser.add_argument("output")
    args = parser.parse_args()
    export_portable(load_bundle(args.bundle), args.output)


if __name__ == "__main__":
    main()
