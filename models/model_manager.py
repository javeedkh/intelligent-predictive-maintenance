"""Model artifact loading, version management, and caching."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Dict, Optional

import joblib

from config.settings import MODELS_DIR
from utils.object_storage import get_blob_bytes, get_blob_etag


class ModelManager:
    """Manages loading and switching serialized Joblib model artifacts."""

    def __init__(self, models_dir: Path = MODELS_DIR) -> None:
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self._cached_bundle: Optional[Dict[str, Any]] = None
        self._cached_mtime: Optional[float] = None
        self._cached_blob_etag: Optional[str] = None
        self._last_blob_check = 0.0

    @property
    def active_model_path(self) -> Path:
        return self.models_dir / "active_model.joblib"

    def has_active_model(self) -> bool:
        return self.active_model_path.exists()

    def load_active_model(self, force_reload: bool = False) -> Optional[Dict[str, Any]]:
        """Load the serialized active model bundle without retraining."""
        path = self.active_model_path
        if os.getenv("VERCEL"):
            now = time.monotonic()
            if force_reload or now - self._last_blob_check >= 5:
                etag = get_blob_etag("models/active_model.joblib")
                self._last_blob_check = now
                if etag and etag != self._cached_blob_etag:
                    content = get_blob_bytes("models/active_model.joblib")
                    if content is not None:
                        path.write_bytes(content)
                        self._cached_blob_etag = etag
                        self._cached_mtime = None
        if not path.exists():
            content = get_blob_bytes("models/active_model.joblib")
            if content is None:
                self._cached_bundle = None
                self._cached_mtime = None
                return None
            path.write_bytes(content)

        mtime = path.stat().st_mtime
        if (
            not force_reload
            and self._cached_bundle is not None
            and self._cached_mtime == mtime
        ):
            return self._cached_bundle

        bundle = joblib.load(path)
        self._cached_bundle = bundle
        self._cached_mtime = mtime
        return bundle

    def load_model_version(self, artifact_path: Path | str) -> Dict[str, Any]:
        """Load a specific versioned model file and promote it to active_model.joblib."""
        src = Path(artifact_path)
        if not src.exists():
            content = get_blob_bytes(str(artifact_path))
            if content is None:
                raise FileNotFoundError(f"Model artifact not found: {artifact_path}")
            src = self.models_dir / Path(artifact_path).name
            src.write_bytes(content)
        bundle = joblib.load(src)
        joblib.dump(bundle, self.active_model_path)
        self._cached_bundle = bundle
        self._cached_mtime = self.active_model_path.stat().st_mtime
        return bundle
