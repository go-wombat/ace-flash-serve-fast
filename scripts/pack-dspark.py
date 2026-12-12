"""Pack the pinned ACE music drafter. Only the draft network uses these weights."""
import hashlib
import json
from pathlib import Path
import sys

import gguf
import numpy as np


def pack(source, dest):
    with source.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
        if digest != "7e7eb20cabb49896bba6128b68b96dc05a51d9af68e14969dcb048421e135ed9":
            raise ValueError("unexpected ACE DSpark checkpoint")
        f.seek(0)
        header = json.loads(f.read(int.from_bytes(f.read(8), "little")))
        offset = f.tell()
    writer = gguf.GGUFWriter(dest, "ace-dspark")
    # The music stage embeds and scores only the 32,768 music tokens. Its
    # anchor and mask are music IDs. The target still scores the stop IDs.
    for name, info in header.items():
        if name in ("__metadata__", "lm_head.weight") or name.startswith("confidence_head."):
            continue
        if info["dtype"] != "BF16":
            raise ValueError(name)
        data = np.memmap(source, dtype="<u2", mode="r", offset=offset + info["data_offsets"][0],
                         shape=tuple(info["shape"]))
        if data.shape[0] == 280845:
            data = data[248077:]
        x = (data.astype(np.uint32) << 16).view(np.float32)
        if x.ndim == 1:
            writer.add_tensor(name, x + 1.0)  # zero-centered RMSNorm
        else:
            kind = gguf.GGMLQuantizationType.Q8_0
            writer.add_tensor(name, gguf.quantize(x, kind), raw_dtype=kind)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


if __name__ == "__main__":
    pack(Path(sys.argv[1]), Path(sys.argv[2]))
