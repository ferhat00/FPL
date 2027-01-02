#!/usr/bin/env python3
"""Rank from the notebook alone.

Run this file from a folder that holds the notebook and cache/nextgw, and does
not hold the repository. The process does not add the repository to the path.
"""
from __future__ import annotations

import json
from pathlib import Path


def main() -> None:
    notebook = json.loads(Path("fpl-lightgbm.ipynb").read_text())
    namespace = {"__name__": "notebook"}
    for cell in notebook["cells"]:
        source = cell["source"] if isinstance(cell["source"], str) else "".join(cell["source"])
        if cell["cell_type"] != "code" or source.startswith("# Install required packages"):
            continue
        if "6. MAIN EXECUTION" in source:
            break
        exec(source, namespace)
    players = namespace["fetch_fpl_data"](use_cache=False, verify_ssl=False, use_advanced_features=True)
    before = players["proj_per_gw"].to_numpy(dtype=float).copy()
    ranked = namespace["apply_next_gameweek_rank"](players, horizon=namespace["DEFAULT_HORIZON"])
    after = ranked["proj_per_gw"].to_numpy(dtype=float)
    if namespace.get("RANKED_BY") != "next-gameweek model":
        raise SystemExit("The notebook did not print the model ranking.")
    if (after == before).all():
        raise SystemExit("The ranking matches the formula it replaced.")
    print("Notebook ranking differs from the formula.")


if __name__ == "__main__":
    main()
