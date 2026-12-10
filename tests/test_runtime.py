from recsys import runtime


def test_local_store_is_default(monkeypatch, tmp_path):
    monkeypatch.delenv("RECSYS_DYNAMODB_TABLE", raising=False)
    monkeypatch.setenv("RECSYS_STATE_DB", str(tmp_path / "state.db"))
    store = runtime.runtime_store()
    assert store.get("unknown") is None


def test_invalid_s3_uri_fails_before_download(monkeypatch):
    monkeypatch.setenv("RECSYS_BUNDLE_S3_URI", "invalid")
    import pytest
    pytest.importorskip("boto3")
    with pytest.raises(ValueError):
        runtime.load_runtime_bundle()
