"""Rebuild compact table binaries from verified NumPy archives.
Pass the directory containing b16e4.npz through b1024e10.npz. A separate second
argument may specify the directory for b*e10.npz.
The manifest pins each source and result. Julia needs only the binaries.
"""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
import csv, sys, struct
import numpy as np

D = Path(__file__).resolve().parent


def encode(z, count):
    data = bytearray(b"SLR4TAU2")
    data.extend(struct.pack("<BI", len(z["U"]), count))

    def floats(x):
        data.extend(x.astype("<f8", copy=False).tobytes(order="F"))

    # (panel, degree, node) in NumPy becomes (degree, node, panel) in Julia.
    floats(z["U"])
    floats(z["R"].transpose(1, 2, 0))
    for i in range((len(z["U"]) + 1) // 2):
        v, w = f"s{i}v", f"s{i}w"
        levels = len(z[v + "n"])
        data.extend((len(z[v]), len(z[w]), levels))
        floats(z[v])
        floats(z[w])
        for j in range(levels):
            for axis in (v, w):
                key = axis + str(j)
                indices = z[key + "id"]
                data.append(len(indices))
                data.extend((indices + 1).tolist())
                floats(z[key + "C"].transpose(1, 2, 0))
    return data


if __name__ == "__main__":
    for r in csv.DictReader((D / "compact.csv").open()):
        name = r["table"]
        folder = sys.argv[2] if len(sys.argv) > 2 and r["p"] == "10" else sys.argv[1]
        raw = (Path(folder) / (name + ".npz")).read_bytes()
        if sha256(raw).hexdigest() != r["source_sha256"]:
            raise ValueError(name + " source hash")
        with np.load(BytesIO(raw), allow_pickle=False) as z:
            data = encode(z, int(r["samples"]))
        if sha256(data).hexdigest() != r["binary_sha256"]:
            raise ValueError(name + " binary hash")
        (D / (name + ".bin")).write_bytes(data)
        print(name, len(data))
