"""Build a Lambda ZIP containing only the standard-library inference runtime."""
import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


RUNTIME_MODULES = (
    "__init__", "encoder", "portable", "retrieval", "popularity", "consumer", "events",
    "state_store", "dynamodb_store", "runtime", "aws_stream",
)


def package_lambda(path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    source = Path(__file__).parent
    with ZipFile(path, "w", ZIP_DEFLATED) as archive:
        for module in RUNTIME_MODULES:
            archive.write(source / (module + ".py"), "recsys/" + module + ".py")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    args = parser.parse_args()
    package_lambda(args.output)


if __name__ == "__main__":
    main()
