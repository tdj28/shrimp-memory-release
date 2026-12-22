"""Build the five-layer Qwen atlas, catalogue and token/state comparison offline."""

import argparse
import base64
import colorsys
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from grids import HERE, MANIFEST, SURVEY, compare_originals, load, require_hash
from survey import checked_survey, plot


def build(grid, meta, spec, data):
    folder = Path(spec["path"])
    title = spec["title"]
    x, y, period, family, gray = (
        grid[k] for k in ("alpha", "log10_temperature", "period", "family", "gray")
    )
    if not (
        period.shape == family.shape == gray.shape == (len(y), len(x))
        and np.all(np.diff(x) > 0)
        and np.all(np.diff(y) > 0)
    ):
        raise ValueError(f"Invalid grid: {folder}")
    rows = {r["family"]: r for r in meta["families"]}
    if len(rows) != len(meta["families"]) or set(rows) != set(
        map(int, np.unique(family[family >= 0]))
    ):
        raise ValueError(f"Family dictionary mismatch: {folder}")
    if not np.array_equal(family >= 0, period > 0):
        raise ValueError("Unbound periodic cells")
    candidates = []
    for p in sorted(set(period.ravel()) - {0}):
        labels, _ = ndimage.label(period == p)
        for obj, box in enumerate(ndimage.find_objects(labels), 1):
            mask = labels[box] == obj
            count = int(mask.sum())
            if count < 4:
                continue
            dist = ndimage.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
            i, j = np.unravel_index(np.argmax(dist), dist.shape)
            i, j = int(i + box[0].start), int(j + box[1].start)
            candidates.append(dict(p=int(p), i=i, j=j, n=count))
    fam = {}
    for k, row in rows.items():
        p = row["period"]
        mask = family == k
        if not (
            np.all(period[mask] == p)
            and int(mask.sum()) == row["cells"]
            and len(row["tokens"]) == p
        ):
            raise ValueError(f"Bad family {k} in {folder}")
        seq = row.get("token_ids", row["tokens"])
        if len(seq) != p:
            raise ValueError("Truncated word")
        short = next(
            n for n in range(1, p + 1) if p % n == 0 and seq == seq[:n] * (p // n)
        )
        fam[k] = dict(
            period=p, word=row["tokens"], ids=row.get("token_ids"), short=short
        )
    # Run lengths preserve exact cell lookup while keeping file:// usable offline.
    flat = family.astype(int).ravel()
    starts = np.r_[0, np.flatnonzero(np.diff(flat)) + 1]
    runs = (
        np.column_stack((flat[starts], np.diff(np.r_[starts, flat.size])))
        .ravel()
        .tolist()
    )
    rgb = np.stack([gray // 2, gray * 0.73, gray], axis=-1).astype("uint8")
    for p in np.unique(period[period > 0]):
        rgb[period == p] = (
            np.array(colorsys.hsv_to_rgb((0.43 + int(p) * 0.077) % 1, 0.55, 0.98)) * 255
        )
    stream = io.BytesIO()
    Image.fromarray(rgb[::-1]).save(stream, format="PNG")
    extra = {}
    if spec["path"] == SURVEY:
        audit, text_family, texts, state = checked_survey(grid, meta, spec["hashes"])
        (data / "survey.json").write_text(json.dumps(audit, indent=2) + "\n")
        plot(grid, data, audit, text_family, state)
        extra["record"] = {
            "families": texts,
            "grid": text_family.ravel().tolist(),
            "steps": audit["settings"]["record"],
            "limit": audit["settings"]["max_period"],
            "word": audit["six_token_word"]["text_family"],
        }
    return dict(
        **extra,
        title=title,
        source=folder.name,
        x=x.tolist(),
        y=y.tolist(),
        families=fam,
        candidates=sorted(candidates, key=lambda r: -r["n"]),
        runs=runs,
        image=base64.b64encode(stream.getvalue()).decode(),
        hashes=spec["hashes"],
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=HERE.parent / "runs/atlas")
    ap.add_argument(
        "--verify",
        action="store_true",
        help="Compare all outputs with the published build.",
    )
    ap.add_argument(
        "--scan-root",
        type=Path,
        help="Also check the original scan pairs if available.",
    )
    args = ap.parse_args()
    if args.scan_root:
        compare_originals(args.scan_root)
    data = args.output / "data"
    data.mkdir(exist_ok=True, parents=True)
    layers, catalogue = [], []
    for spec in MANIFEST["layers"]:
        grid, meta = load(spec)
        layer = build(grid, meta, spec, data)
        layers.append(layer)
        entry = {
            k: v
            for k, v in layer.items()
            if k not in ("image", "runs", "x", "y", "candidates", "record")
        }
        entry["candidates"] = [
            row
            | {
                "alpha": layer["x"][row["j"]],
                "log10_temperature": layer["y"][row["i"]],
                "family": int(grid["family"][row["i"], row["j"]]),
            }
            for row in layer["candidates"]
        ]
        catalogue.append(entry)
    template = (HERE / "template.html").read_text()
    marker = "/*ATLAS_DATA*/null"
    if template.count(marker) != 1:
        raise ValueError("Expected one atlas data placeholder")
    payload = json.dumps(layers, separators=(",", ":"), ensure_ascii=True).replace(
        "<", "\\u003c"
    )
    (args.output / "index.html").write_text(template.replace(marker, payload))
    (data / "catalogue.json").write_text(json.dumps(catalogue, indent=1) + "\n")
    if args.verify:
        for name, sha in MANIFEST["outputs"].items():
            require_hash(args.output / name, sha)
            print("Verified", name)
    print("Open", args.output / "index.html")


if __name__ == "__main__":
    main()
