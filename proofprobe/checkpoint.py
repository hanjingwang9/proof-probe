"""Crash-safe, resumable output for long GPU jobs (they may be pre-empted or killed at any point).

Two writers, both safe to stop at any moment and rerun with the same arguments:

- JsonlCheckpoint: one JSON row per item, appended and fsynced as soon as it is computed.
  On restart, rows already on disk are skipped. A half-written last line (the job was killed
  mid-write) is dropped and that item is recomputed.
- ShardCheckpoint: arrays saved in small .npz shards, each written to a temporary file and then
  renamed, so a shard on disk is always complete. On restart, ids already in a shard are skipped.
  `merge()` combines the shards into one .npz once every item is done.

At most the item (JSONL) or the shard (arrays) in progress when the job stops is lost.
"""
import json
import os
from pathlib import Path

import numpy as np


def _fsync_dir(d):
    try:
        fd = os.open(d, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass  # not supported on every filesystem; the rename itself is still atomic


class JsonlCheckpoint:
    def __init__(self, path, key="id"):
        self.path = Path(path)
        self.key = key
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.rows = []
        if self.path.exists():
            good, dropped = [], 0
            for line in self.path.read_text().splitlines():
                if not line.strip():
                    continue
                try:
                    good.append(json.loads(line))
                except json.JSONDecodeError:
                    dropped += 1
            if dropped:
                # Rewrite without the broken line(s) so later appends start on a clean line.
                tmp = self.path.with_suffix(self.path.suffix + ".tmp")
                with open(tmp, "w") as f:
                    for r in good:
                        f.write(json.dumps(r) + "\n")
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp, self.path)
                print(f"{self.path.name}: dropped {dropped} incomplete line(s) from an interrupted run")
            self.rows = good
        self.done = {r[self.key] for r in self.rows}
        self._f = open(self.path, "a")

    def add(self, row):
        self._f.write(json.dumps(row) + "\n")
        self._f.flush()
        os.fsync(self._f.fileno())
        self.done.add(row[self.key])
        self.rows.append(row)

    def close(self):
        self._f.close()


class ShardCheckpoint:
    def __init__(self, directory, shard_size=25):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.shard_size = shard_size
        for stale in self.dir.glob("*.tmp.npz"):
            stale.unlink()  # a shard that was being written when the job stopped
        self.done = set()
        for p in self._shards():
            with np.load(p, allow_pickle=False) as z:
                self.done.update(z["ids"].tolist())
        self._ids, self._rows = [], []

    def _shards(self):
        return sorted(self.dir.glob("shard_*.npz"))

    def add(self, item_id, arrays):
        """arrays: {name: 1-D numpy array or scalar} for one item."""
        self._ids.append(item_id)
        self._rows.append(arrays)
        if len(self._ids) >= self.shard_size:
            self.flush()

    def flush(self):
        if not self._ids:
            return
        n = len(self._shards())
        out = {"ids": np.array(self._ids)}
        for name in self._rows[0]:
            out[name] = np.stack([np.asarray(r[name]) for r in self._rows])
        tmp = self.dir / f"shard_{n:05d}.tmp.npz"
        final = self.dir / f"shard_{n:05d}.npz"
        with open(tmp, "wb") as f:
            np.savez(f, **out)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, final)
        _fsync_dir(self.dir)
        self.done.update(self._ids)
        self._ids, self._rows = [], []

    def merge(self, out_path, order):
        """Write all shards to one .npz, rows in the given id order. Fails if any id is missing."""
        self.flush()
        parts = {}
        for p in self._shards():
            with np.load(p, allow_pickle=False) as z:
                ids = z["ids"].tolist()
                for name in z.files:
                    if name != "ids":
                        for i, v in zip(ids, z[name]):
                            parts.setdefault(name, {})[i] = v
        missing = [i for i in order if i not in self.done]
        if missing:
            raise RuntimeError(f"{len(missing)} ids missing from shards, e.g. {missing[:3]}")
        out = {"ids": np.array(order)}
        for name, by_id in parts.items():
            out[name] = np.stack([by_id[i] for i in order])
        tmp = Path(str(out_path) + ".tmp.npz")
        with open(tmp, "wb") as f:
            np.savez(f, **out)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, out_path)
