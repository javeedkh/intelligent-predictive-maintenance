"""Vercel Blob helpers with a local-filesystem fallback for development."""

from __future__ import annotations

import os
from typing import Optional


def _blob_is_configured() -> bool:
    return any(
        os.getenv(name)
        for name in (
            "BLOB_READ_WRITE_TOKEN",
            "VERCEL_BLOB_READ_WRITE_TOKEN",
            "BLOB_STORE_ID",
        )
    )


def get_blob_bytes(pathname: str) -> Optional[bytes]:
    if not _blob_is_configured():
        return None

    from vercel.blob import sync as blob

    try:
        return blob.get_blob(pathname, access="private").body
    except blob.BlobNotFoundError:
        return None


def get_blob_etag(pathname: str) -> Optional[str]:
    if not _blob_is_configured():
        return None

    from vercel.blob import sync as blob

    try:
        return blob.head_blob(pathname).etag
    except blob.BlobNotFoundError:
        return None


def put_blob_bytes(pathname: str, content: bytes, content_type: str) -> Optional[str]:
    if not _blob_is_configured():
        if os.getenv("VERCEL"):
            raise RuntimeError(
                "Connect a private Vercel Blob store before storing datasets or models."
            )
        return None

    from vercel.blob import sync as blob

    result = blob.put_blob(
        pathname,
        content,
        access="private",
        content_type=content_type,
        allow_overwrite=True,
    )
    return result.pathname
