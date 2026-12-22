# Qwen shrimp atlas

[Explore the five maps in your browser](https://praxagent.ai/blog/interactive/shrimp-atlas/)
or [read the worked example](https://praxagent.ai/blog/posts/2026/10/chaos-bifurcations-language-model-feedback/#token-state-atlas).
Each pixel selects a steering strength and a log temperature. Hover to see the leading tokens, or
click to pin the cell. **Period-18 baby core** shows an orbit that passes through the same six-token
sequence three times before the state returns. The four comparison buttons keep the token sequence
fixed while the measured state return changes.

## Rebuild from a clone

From the repository root, with [uv](https://docs.astral.sh/uv/) installed, run

```sh
uv run --frozen --python 3.12 python atlas/build.py --verify
```

Open `runs/atlas/index.html` directly. The page contains the data and requires no server.
The builder makes no model calls. After the Python dependencies are installed, the build runs offline.

| File under `runs/atlas/` | Contents |
|---|---|
| `index.html` | Interactive maps and all token sequences |
| `data/catalogue.json` | Token families, representative cells and original scan hashes |
| `data/survey.json` | Counts by state return lag for each token outcome |
| `data/token-state.png`, `data/token-state.pdf` | Paired maps for the article and paper |

Every build verifies the five distributed inputs against [manifest.json](manifest.json).
With `--verify`, the builder also compares all five output files byte for byte with the reference
build. Its environment was Linux, Python 3.12, NumPy 2.5.4, SciPy 1.18.1, Pillow 13.0.0 and
Matplotlib 3.11.2. Font and image libraries can affect rendering. To inspect a build from a
different environment, omit `--verify` and compare the two JSON outputs first.

## What the maps measure

[build.py](build.py) groups edge-adjacent cells with the same positive state lag. For each group
of at least four pixels, the menu selects a cell farthest from the edge in pixel units. Smaller
groups remain available on hover. A group can be an arm or a fragment, and layers overlap.
Counting menu items would overcount distinct windows.

The long-period survey (BSP3) has two independently recorded labels. The token test required
all overlapping leading token IDs at a proposed lag to agree over the last 384 steps.
The state test compared the final vector with each earlier vector, using tolerance
`1e-8 * max(1, norm(final_state))`. Both recorded the first passing lag through 192.
Zero means the test was unresolved. A longer cycle or slow settling can also cause this outcome.
[survey.py](survey.py) checks the saved labels against the token dictionaries and counts their
joint outcomes. In the other four layers the chips show the shortest repeating word within
a recorded state cycle. Whitespace counts, and the starting phase is arbitrary.

## Provenance

[Compact inputs](../inputs/atlas/) contain the coordinates, state lag, token-family labels,
token dictionaries and a background shade for each unresolved pixel. BSP3 also includes the
full-record token lag and family grids. The shade retains only the displayed color information.
These inputs support a reanalysis of saved labels. Computing the labels anew would require
the underlying model trajectories or a rerun of the original scans.

The manifest distinguishes the SHA-256 hashes of each original scan pair from the hash of its
compact extract. The [original BSP3 receipt](https://github.com/tdj28/neural-shrimp/blob/1cd298034bac30d0a25fc3d10f3b53e58d5ffadf/docs/baby-shrimp-zoom/period-survey-receipt.json)
records the long-period scan. If you already have all five original scan pairs, add
`--scan-root PATH` to the build command. [grids.py](grids.py) verifies their hashes,
repeats the extraction and compares every distributed array and dictionary with its source.
