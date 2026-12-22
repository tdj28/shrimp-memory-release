"""Load the distributed atlas grids or extract them from the original scans."""

import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
INPUTS = HERE.parent / "inputs" / "atlas"
MANIFEST = json.loads((HERE / "manifest.json").read_text())
SURVEY = "bands/bsz1-periods"
SETTINGS = (
    "alpha",
    "log_temperature",
    "resolution",
    "transient",
    "samples",
    "record",
    "max_period",
    "tol",
    "model",
    "layer",
    "concept",
    "dtype",
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require_hash(path, expected):
    if digest(path) != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")


def extract(root, spec):
    """Reduce the archived inputs to display values and exact recurrence labels."""
    folder = root / spec["path"]
    for name, sha in spec["hashes"].items():
        require_hash(folder / name, sha)
    original = json.loads((folder / "scan.json").read_text())
    meta = {"families": original["families"]}
    with np.load(folder / "scan.npz", allow_pickle=False) as scan:
        grid = {k: scan[k] for k in ("alpha", "log10_temperature", "period", "family")}
        # Only the background uses the exponent. Keep its rendered shade.
        shade = np.rint(43 + 62 * (1 - np.clip(scan["lyapunov"], 0, 0.18) / 0.18))
        grid["gray"] = shade.astype(np.uint8)
        grid["gray"][grid["period"] > 0] = 0
        if spec["path"] == SURVEY:
            grid.update({k: scan[k] for k in ("text_period", "text_family")})
            meta.update(
                texts=original["texts"],
                period_counts=original["period_counts"],
                args={k: original["args"][k] for k in SETTINGS},
            )
    return grid, meta


def save(path, grid, meta):
    np.savez_compressed(path, **grid, metadata=json.dumps(meta, separators=(",", ":")))


def load(spec, inputs=INPUTS):
    path = inputs / spec["file"]
    require_hash(path, spec["sha256"])
    with np.load(path, allow_pickle=False) as data:
        grid = {key: data[key] for key in data.files if key != "metadata"}
        meta = json.loads(data["metadata"].item())
    return grid, meta


def compare_originals(root):
    for spec in MANIFEST["layers"]:
        actual, meta = load(spec)
        ref, original = extract(root, spec)
        if (
            meta != original
            or actual.keys() != ref.keys()
            or not all(np.array_equal(ref[k], actual[k]) for k in ref)
        ):
            raise ValueError(f"Grid mismatch for {spec['path']}")
    print("Every distributed grid and token dictionary matches its archived source.")
