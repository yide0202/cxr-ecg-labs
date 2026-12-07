"""Shared implementation for src/encoders/models."""
from pathlib import Path as _SharedPath
_shared_source = _SharedPath(__file__).resolve().parents[3] / 'src/fusion/vendor/ribeiro_official.py'
exec(compile(_shared_source.read_bytes(), str(_shared_source), "exec"), globals(), globals())
