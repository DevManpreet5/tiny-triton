"""Prints the timing table of the README from kaggle/results/results.json, so that no number is typed by hand."""

import json
import pathlib

RESULTS = pathlib.Path(__file__).resolve().parent.parent / "kaggle" / "results" / "results.json"
SHAPES = {  # sizes of a case -> how the README writes them
    "vector_add": lambda n, block: (f"{n:,}", block),
    "softmax": lambda rows, cols, r, c: (f"{rows} x {cols}", f"{r} x {c}"),
    "matmul": lambda m, n, k, bm, bn, bk: (f"{m} x {n} x {k}", f"{bm} x {bn} x {bk}"),
    "attention": lambda q, k, d, qt, kt, dt: (f"{q} queries, {k} keys, {d} wide", f"{qt} x {kt} x {dt}"),
}


def main():
    results = json.loads(RESULTS.read_text())
    print("| Kernel | Size | Tile | tiny-triton | Triton | Slower by |\n|---|---|---|---|---|---|")
    ours = [t for t in results["times"] if t["who"] == "tiny"]
    theirs = [t for t in results["times"] if t["who"] == "triton"]
    for a, b in zip(ours, theirs):
        size, tile = SHAPES[a["kernel"]](*a["sizes"])
        times = f"{a['median_ms']:.2f} ms | {b['median_ms']:.2f} ms | {a['median_ms'] / b['median_ms']:.1f}x"
        print(f"| {a['kernel'].replace('_', ' ')} | {size} | {tile} | {times} |")
    print()
    for test in results["tests"]:
        if "wrong_of_50" in test:
            print(f"{test['name'].split('::')[1]}: wrong in {test['wrong_of_50']} of 50 runs")


if __name__ == "__main__":
    main()
