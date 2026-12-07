"""Shared implementation for src/case_mix/models."""
from pathlib import Path as _SharedPath
_shared_source = _SharedPath(__file__).resolve().parents[3] / 'src/observed/prepare_raw_ecg_candidates.py'
exec(compile(_shared_source.read_bytes(), str(_shared_source), "exec"), globals(), globals())
