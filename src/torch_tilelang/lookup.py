"""Find original FX graphs and selected kernels in offline debug reports."""

import argparse
from pathlib import Path

from .debug import DEFAULT_DEBUG_DIR
from .debug.index import graph_text, reports, row_text


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", nargs="?", default="", help="Graph or kernel hash, kernel name, FX node or module")
    parser.add_argument("--root", type=Path, default=Path(DEFAULT_DEBUG_DIR))
    args = parser.parse_args(argv)
    root = args.root.expanduser().absolute()
    if not root.is_dir():
        parser.error(f"Debug report directory does not exist: {root}")
    query = args.query.strip().lower()
    count = 0
    for item in reports(root):
        all_rows = query in graph_text(item).lower()
        rows = [r for r in item["rows"] if all_rows or query in row_text(r).lower()]
        if not all_rows and not rows:
            continue
        count += 1
        path = root / item["directory"]
        print(f'Graph Hash={item["graph_hash"]}  {item["directory"]}')
        print(f'  FX: {path / "original.fx.py"}\n  Report: {(path / "index.html").as_uri()}')
        if query:
            for row in rows:
                print(f'  {row["anchor"]}  {row["kernel"]}  {row["strategy"]}')
                print(f'    FX: {row["fx"]}  {row["modules"]}')
                print(f'    {(path / "index.html").as_uri()}#{row["anchor"]}')
                if row["tir"]:
                    print(f'    TIR: {path / row["tir"]}')
    if not count:
        print(f"No matching reports for {args.query!r} under {root}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
