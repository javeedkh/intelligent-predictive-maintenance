"""Model artifact loading, version management, and caching."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import joblib

from config.settings import MODELS_DIR


class ModelManager:
    """Manages loading and switching serialized Joblib model artifacts."""

    def __init__(self, models_dir: Path = MODELS_DIR) -> None:
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self._cached_bundle: Optional[Dict[str, Any]] = None
        self._cached_mtime: Optional[float] = None

    @property
    def active_model_path(self) -> Path:
        return self.models_dir / "active_model.joblib"

    def has_active_model(self) -> bool:
        return self.active_model_path.exists()

    def load_active_model(self, force_reload: bool = False) -> Optional[Dict[str, Any]]:
        """Load the serialized active model bundle without retraining."""
        path = self.active_model_path
        if not path.exists():
            self._cached_bundle = None
            self._cached_mtime = None
            return None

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
            raise FileNotFoundError(f"Model artifact not found: {src}")
        bundle = joblib.load(src)
        joblib.dump(bundle, self.active_model_path)
        self._cached_bundle = bundle
        self._cached_mtime = self.active_model_path.stat().st_mtime
        return bundle
