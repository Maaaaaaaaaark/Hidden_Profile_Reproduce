"""Recover an interrupted final JSONL write before appending more records."""

import json
import logging
import os
import tempfile
from pathlib import Path


def repair_incomplete_tail(path: Path) -> None:
    if not path.exists() or path.stat().st_size == 0:
        return
    with path.open("r+b") as handle:
        end = handle.seek(0, os.SEEK_END)
        handle.seek(end - 1)
        if handle.read(1) == b"\n":
            return
        # Find the start of the last line without reading the whole experiment.
        start = end
        while start > 0:
            previous = max(0, start - 8192)
            handle.seek(previous)
            block = handle.read(start - previous)
            newline = block.rfind(b"\n")
            if newline >= 0:
                start = previous + newline + 1
                break
            start = previous
        handle.seek(start)
        tail = handle.read()
        try:
            json.loads(tail)
        except (json.JSONDecodeError, UnicodeDecodeError):
            # Preserve the interrupted bytes, including partial UTF-8, before truncating.
            with tempfile.NamedTemporaryFile(
                dir=path.parent, prefix=path.name + ".", suffix=".partial", delete=False
            ) as backup:
                backup.write(tail)
                backup.flush()
                os.fsync(backup.fileno())
            handle.seek(start)
            handle.truncate()
            logging.getLogger(__name__).warning(
                "Recovered interrupted final record in %s; saved tail to %s", path, backup.name
            )
        else:
            # A complete record missing only its newline is already finished.
            handle.seek(end)
            handle.write(b"\n")
        handle.flush()
        os.fsync(handle.fileno())
