"""Wire format: one msgpack header frame + one raw frame per numpy array
(zero-copy on send). Shared by server and client; depends on numpy + msgpack only."""
from __future__ import annotations

import msgpack
import numpy as np


def encode(obj):
    bufs = []

    def walk(x):
        if isinstance(x, np.ndarray):
            a = np.ascontiguousarray(x)
            bufs.append(memoryview(a).cast("B") if a.size else b"")
            return {"__nd__": len(bufs) - 1, "dtype": a.dtype.str, "shape": list(a.shape)}
        if isinstance(x, dict):
            return {(k if isinstance(k, (str, int)) else str(k)): walk(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [walk(v) for v in x]
        if isinstance(x, np.generic):
            return x.item()
        return x

    header = msgpack.packb(walk(obj), use_bin_type=True)
    return [header] + bufs


def decode(frames, copy=False):
    """copy=False: arrays are read-only views on the received frames (zero-copy)."""
    head = msgpack.unpackb(frames[0], raw=False, strict_map_key=False)
    bufs = frames[1:]

    def walk(x):
        if isinstance(x, dict):
            if "__nd__" in x and "dtype" in x and len(x) == 3:
                b = bufs[x["__nd__"]]
                b = b.buffer if hasattr(b, "buffer") else b
                a = np.frombuffer(b, dtype=np.dtype(x["dtype"])).reshape(x["shape"])
                return a.copy() if copy else a
            return {k: walk(v) for k, v in x.items()}
        if isinstance(x, list):
            return [walk(v) for v in x]
        return x

    return walk(head)
