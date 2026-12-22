"""Audit the compact BSP3 survey and cross-tabulate its two recurrence tests."""

import numpy as np


def checked_survey(archive, metadata, source_hashes):
    state = archive["period"]
    text = archive["text_period"]
    family = archive["text_family"]
    if state.shape != text.shape or text.shape != family.shape:
        raise ValueError("State and token grids are misaligned")
    texts = {row["text_family"]: row for row in metadata["texts"]}
    if (
        len(texts) != len(metadata["texts"])
        or set(texts) != set(np.unique(family[family >= 0]))
        or not np.array_equal(text > 0, family >= 0)
    ):
        raise ValueError("Unbound token records")
    for key, row in texts.items():
        cells = family == key
        ids = row["token_ids"]
        if (
            cells.sum() != row["cells"]
            or len(ids) != row["period"]
            or len(ids) != len(row["tokens"])
            or not np.all(text[cells] == len(ids))
        ):
            raise ValueError(f"Token-loop mismatch at family {key}")
    # There is exactly one cyclic word of length six in the survey.
    (six,) = [key for key, row in texts.items() if row["period"] == 6]
    settings = metadata["args"]
    audit = {
        "survey": "BSP3",
        "inputs_sha256": {
            name: source_hashes[name] for name in ("scan.npz", "scan.json")
        },
        "settings": settings,
        "unit": "One fixed-start grid point. Zero denotes no return detected through max_period.",
        "tests": {
            "state": "Smallest lag returning the final state within tol * max(1, norm(final state)).",
            "tokens": "Smallest lag matching every overlapping leading token ID in the record.",
        },
        "cells": int(state.size),
        "six_token_word": texts[six],
        "state_lags_for_word": {},
        "state_lags_for_other_word": {},
        "state_lags_for_unresolved_tokens": {},
    }
    for key, mask in (
        ("state_lags_for_word", family == six),
        ("state_lags_for_other_word", (family >= 0) & (family != six)),
        ("state_lags_for_unresolved_tokens", family < 0),
    ):
        lags, counts = np.unique(state[mask], return_counts=True)
        audit[key] = dict(zip(map(str, lags), map(int, counts)))
    for p, count in metadata["period_counts"].items():
        if (
            sum(v.get(p, 0) for k, v in audit.items() if k.startswith("state_lags_"))
            != count
        ):
            raise ValueError(f"Cell count failed at lag {p}")
    return audit, family, texts, state


def plot(archive, destination, audit, family, state):
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    from matplotlib.ticker import FormatStrFormatter

    six = audit["six_token_word"]["text_family"]
    token_map = np.select([family == six, family >= 0], [1, 2], default=0)
    state_map = np.select([state == q for q in (0, 6, 12, 18)], [0, 1, 2, 3], default=4)
    x, y = archive["alpha"], archive["log10_temperature"]
    dx, dy = (x[1] - x[0]) / 2, (y[1] - y[0]) / 2
    bounds = (x[0] - dx, x[-1] + dx, y[0] - dy, y[-1] + dy)
    colors = ["#e8eaee", "#166b86", "#e49434", "#932b60", "#534780"]
    plt.rcParams.update(
        {
            "font.size": 9,
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.65,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(7.05, 3.57), sharey=True)
    fig.subplots_adjust(left=0.115, right=0.99, top=0.88, bottom=0.27, wspace=0.105)
    panels = (
        (token_map, "(a)  Leading tokens over 384 steps", ["unresolved", "6", "other"]),
        (
            state_map,
            "(b)  Return lag of the final state",
            ["unresolved", "6", "12", "18", "other"],
        ),
    )
    for ax, (grid, title, keys) in zip(axes, panels):
        ax.imshow(
            grid,
            interpolation="nearest",
            origin="lower",
            aspect="auto",
            extent=bounds,
            cmap=ListedColormap(colors[: len(keys)]),
            vmin=0,
            vmax=len(keys) - 1,
        )
        ax.set_title(title, loc="left", fontsize=10, fontweight="bold", pad=7)
        ax.set_xlabel(r"Steering strength $\alpha$", labelpad=3)
        ax.set_xticks([0.07292, 0.07300, 0.07308, 0.07316])
        ax.set_yticks([-0.1549, -0.1547, -0.1545, -0.1543])
        ax.xaxis.set_major_formatter(FormatStrFormatter("%.5f"))
        ax.tick_params(axis="both", labelsize=8, length=3)
        ax.legend(
            handles=[Patch(facecolor=c, label=k) for c, k in zip(colors, keys)],
            loc="upper center",
            bbox_to_anchor=(0.5, -0.27),
            ncol=len(keys),
            frameon=False,
            columnspacing=0.85,
            handlelength=1.0,
            handletextpad=0.35,
            fontsize=8,
        )
    axes[0].set_ylabel(r"$\log_{10} T$")
    fig.savefig(destination / "token-state.png", dpi=300)
    fig.savefig(destination / "token-state.pdf", metadata={"CreationDate": None})
    plt.close(fig)
