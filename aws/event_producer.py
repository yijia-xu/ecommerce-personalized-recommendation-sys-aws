"""Send reproducible synthetic shopping events to a Kinesis stream."""
import argparse
import json

from recsys.artifacts import load_bundle
from recsys.events import generate_events


def main():
    import boto3
    parser = argparse.ArgumentParser()
    parser.add_argument("--stream", required=True)
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--count", type=int, default=20)
    args = parser.parse_args()
    client = boto3.client("kinesis")
    for event in generate_events(load_bundle(args.bundle), args.seed, args.count):
        client.put_record(StreamName=args.stream, PartitionKey=event["user_id"],
                          Data=json.dumps(event).encode())


if __name__ == "__main__":
    main()
