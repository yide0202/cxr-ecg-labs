"""Shared implementation for src/weighted."""
from pathlib import Path as _SharedPath
_shared_source = _SharedPath(__file__).resolve().parents[2] / 'src/observed/model_bridge.py'
exec(compile(_shared_source.read_bytes(), str(_shared_source), "exec"), globals(), globals())
