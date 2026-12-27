"""Draws the figures of the README into docs/img. Needs Chrome, ffmpeg and playwright:

    uv run --with playwright python docs/figures/render.py [names]

The numbers in the figures come from kaggle/results/results.json.
"""

import json
import pathlib
import subprocess
import sys
import tempfile

from playwright.sync_api import sync_playwright

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
NAMES = ["banner", "compile", "race", "700-runs", "numbers", "speed"]


def data():
    results = json.loads((ROOT / "kaggle" / "results" / "results.json").read_text())
    times, same = {}, [q.get("same_bits") is True for q in results["random_against_triton"]]
    for t in results["times"]:
        sizes = t["sizes"]
        tile = {"vector_add": sizes[1:], "softmax": sizes[2:]}.get(t["kernel"], sizes[3:])
        entry = times.setdefault((t["kernel"], *sizes), dict(name=t["kernel"].replace("_", " ")))
        entry["tile"] = "tile " + " x ".join(map(str, tile))
        entry[t["who"]] = t["median_ms"]
    dropped = [[t["name"].split("[")[1].rstrip("]"), t["wrong_of_50"]] for t in results["tests"] if "[" in t["name"]
               and "wrong_of_50" in t]  # fmt: skip
    return dict(times=list(times.values()), dropped=dropped, same=sum(same), random=len(same))


def gif(frames, fps, out):
    palette = "split[a][b];[a]palettegen=max_colors=64[p];[b][p]paletteuse=dither=none:diff_mode=rectangle"
    command = ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", f"{frames}/%04d.png"]
    subprocess.run([*command, "-filter_complex", palette, "-loop", "0", str(out)], check=True)


def main():
    out = ROOT / "docs" / "img"
    out.mkdir(exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome")
        for name in sys.argv[1:] or NAMES:
            page = browser.new_page(viewport=dict(width=860, height=700), device_scale_factor=1.5)
            page.goto(f"{(HERE / 'figures.html').as_uri()}?fig={name}", wait_until="networkidle")
            info = page.evaluate("d => window.setup(d)", data())
            canvas = page.locator("#fig")
            if info["still"]:
                canvas.screenshot(path=out / f"{name}.png")
                continue
            with tempfile.TemporaryDirectory() as frames:
                for i in range(round(info["seconds"] * info["fps"])):
                    page.evaluate("t => window.frame(t)", i / info["fps"])
                    canvas.screenshot(path=f"{frames}/{i:04}.png")
                gif(frames, info["fps"], out / f"{name}.gif")
            page.close()
        browser.close()


if __name__ == "__main__":
    main()
