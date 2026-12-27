"""Common user-data location for the headless processor and Qt."""
from __future__ import annotations

from pathlib import Path
import os


def data_directory():
    override=os.environ.get("SILVERLAY_HOME") or os.environ.get("QINGYING_HOME")
    if override:
        return Path(override).expanduser().resolve()
    from PySide6.QtCore import QStandardPaths
    root=Path(QStandardPaths.writableLocation(QStandardPaths.StandardLocation.GenericDataLocation))
    previous=root/"Qingying"/"Studio"
    return previous if previous.is_dir() else root/"Silverlay"/"Studio"
