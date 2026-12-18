from __future__ import annotations

import pytest

from utils.object_storage import get_blob_bytes, put_blob_bytes


def test_blob_storage_is_optional_in_local_development(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "VERCEL",
        "BLOB_READ_WRITE_TOKEN",
        "VERCEL_BLOB_READ_WRITE_TOKEN",
        "BLOB_STORE_ID",
    ):
        monkeypatch.delenv(name, raising=False)

    assert get_blob_bytes("datasets/raw.csv") is None
    assert put_blob_bytes("datasets/raw.csv", b"data", "text/csv") is None


def test_blob_writes_fail_clearly_when_vercel_store_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VERCEL", "1")
    for name in (
        "BLOB_READ_WRITE_TOKEN",
        "VERCEL_BLOB_READ_WRITE_TOKEN",
        "BLOB_STORE_ID",
    ):
        monkeypatch.delenv(name, raising=False)

    with pytest.raises(RuntimeError, match="private Vercel Blob store"):
        put_blob_bytes("datasets/raw.csv", b"data", "text/csv")
