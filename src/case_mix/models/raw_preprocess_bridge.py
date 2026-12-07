"""Shared implementation for src/case_mix/models."""
from pathlib import Path as _SharedPath
_shared_source = _SharedPath(__file__).resolve().parents[3] / 'src/case_mix/raw_preprocess_bridge.py'
exec(compile(_shared_source.read_bytes(), str(_shared_source), "exec"), globals(), globals())
