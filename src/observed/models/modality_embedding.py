"""Shared implementation for src/observed/models."""
from pathlib import Path as _SharedPath
_shared_source = _SharedPath(__file__).resolve().parents[3] / 'src/fusion/modality_embedding.py'
exec(compile(_shared_source.read_bytes(), str(_shared_source), "exec"), globals(), globals())
