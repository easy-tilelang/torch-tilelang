"""Search the selected launches across debug runs."""

import argparse
import json
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", nargs="?", default="")
    parser.add_argument("--root", type=Path, default=Path("torch_tilelang_debug"))
    args = parser.parse_args(argv)
    paths = sorted(args.root.glob("graph-*/summary.json"))
    aggregated = args.root / "run.json"
    if aggregated.exists():
        paths = [args.root.parent / g["directory"] / "summary.json" for g in json.loads(aggregated.read_text())["graphs"]]
    for path in paths:
        report = json.loads(path.read_text())
        rows = report.get("rows", [])
        if not rows and args.query.casefold() in path.parent.name.casefold():
            print(path.with_name("index.html"))
        for row in rows:
            if args.query.casefold() in (path.parent.name + str(row)).casefold():
                print(path.with_name("index.html"), row["partition"], row["kernel"], *row["fx"], path.parent / row["tir"])
    return 0


if __name__ == "__main__":
    main()
