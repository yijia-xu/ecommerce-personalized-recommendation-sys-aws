"""Replay deterministic simulated events into the local state store."""
import argparse
import json
from collections import Counter

from .artifacts import load_bundle
from .consumer import process_event
from .events import generate_events
from .sqlite_store import SQLiteStateStore


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--state-db", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--count", type=int, default=20)
    args = parser.parse_args()
    bundle = load_bundle(args.bundle)
    store = SQLiteStateStore(args.state_db)
    counts = Counter(process_event(event, store, bundle)
                     for event in generate_events(bundle, args.seed, args.count))
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
