"""Shared implementation for src/observed/models/vendor."""
from pathlib import Path as _SharedPath
_shared_source = _SharedPath(__file__).resolve().parents[4] / 'src/fusion/vendor/attention_fusion.py'
exec(compile(_shared_source.read_bytes(), str(_shared_source), "exec"), globals(), globals())
