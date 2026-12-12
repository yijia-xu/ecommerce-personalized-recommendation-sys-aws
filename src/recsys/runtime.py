"""Load a model bundle from a local file or an S3 object."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlparse


def _load_bundle(path):
    if Path(path).suffix.lower() == ".json":
        from .portable import load_portable
        return load_portable(path)
    from .artifacts import load_bundle
    return load_bundle(path)


def load_runtime_bundle():
    uri = os.environ.get("RECSYS_BUNDLE_S3_URI")
    if not uri:
        return _load_bundle(os.environ.get("RECSYS_BUNDLE", "work/bundle.pt"))
    import boto3
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path.lstrip("/"):
        raise ValueError("RECSYS_BUNDLE_S3_URI must be an S3 object URI")
    with TemporaryDirectory() as directory:
        path = Path(directory) / ("bundle.json" if parsed.path.lower().endswith(".json") else "bundle.pt")
        boto3.client("s3").download_file(parsed.netloc, parsed.path.lstrip("/"), str(path))
        return _load_bundle(path)


def runtime_store():
    table = os.environ.get("RECSYS_DYNAMODB_TABLE")
    if table:
        import boto3
        from .dynamodb_store import DynamoStateStore
        return DynamoStateStore(boto3.client("dynamodb"), table)
    from .sqlite_store import SQLiteStateStore
    return SQLiteStateStore(os.environ.get("RECSYS_STATE_DB", "work/state.db"))
