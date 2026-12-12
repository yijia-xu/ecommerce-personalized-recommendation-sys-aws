"""Compare an exported portable model with its PyTorch reference."""
import argparse
import json
from pathlib import Path

import torch

from .artifacts import load_bundle
from .portable import load_portable
from .retrieval import retrieve


def compare_portable(reference, portable) -> dict:
    if reference.version != portable.version or reference.catalog != portable.catalog:
        raise ValueError("Model version and catalog must match")
    users = sorted(reference.encoder.users)
    maximum = 0.0
    ordered = sets = 0
    with torch.no_grad():
        for user in users:
            history = reference.histories.get(user, [])
            uid, ids, cats, mask = reference.encoder.encode_user(user, history)
            vector = reference.user_tower(torch.tensor([uid]), torch.tensor([ids]),
                                          torch.tensor([cats]), torch.tensor([mask], dtype=torch.bool))
            scores = (vector @ reference.item_vectors.T).squeeze(0).tolist()
            maximum = max(maximum, max((abs(a - b) for a, b in zip(scores, portable.scores(user, history))), default=0.0))
            seen = set(reference.seen.get(user, []))
            a = retrieve(reference, user, history, seen, 10)
            b = retrieve(portable, user, history, seen, 10)
            ordered += a == b
            sets += set(a) == set(b)
    return {"model_version": reference.version, "users_checked": len(users),
            "max_absolute_score_error": maximum, "top10_ordered_matches": ordered,
            "top10_set_matches": sets}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference")
    parser.add_argument("portable")
    parser.add_argument("--report")
    args = parser.parse_args()
    torch.set_num_threads(1)
    report = compare_portable(load_bundle(args.reference), load_portable(args.portable))
    output = json.dumps(report, indent=2) + "\n"
    if args.report:
        Path(args.report).write_text(output, encoding="utf-8")
    print(output, end="")
    if report["max_absolute_score_error"] > 1e-5 or report["top10_ordered_matches"] != report["users_checked"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
