"""Runs on Kaggle. build.py puts the packed project into ARCHIVE and pushes this file as one script.

Writes results.json: versions, every test and every timing. Nothing in the README may come from anywhere else.
"""

import base64
import importlib.util
import io
import json
import os
import platform
import statistics
import subprocess
import sys
import time
import traceback
import zipfile

ARCHIVE = ""
HOME = "/tmp/tiny-triton"
OUT = "/kaggle/working/results.json"
results = {"versions": {}, "tests": [], "same_file": [], "random_against_triton": [], "times": [], "errors": []}


def save():
    with open(OUT, "w") as file:
        json.dump(results, file, indent=1)


def version(name):
    try:
        return __import__(name).__version__
    except Exception as error:  # the reason is what we want to see
        return f"missing: {error!r}"


def load(path, real_triton=False):
    """Import a kernel file, for real Triton with only the import changed."""
    text = open(path).read()
    if real_triton:
        text = text.replace("import tiny_triton as triton", "import triton")
        text = text.replace("import tiny_triton.language as tl", "import triton.language as tl")
        path = path.replace(".py", "_real.py")
        open(path, "w").write(text)
    spec = importlib.util.spec_from_file_location(os.path.basename(path)[:-3], path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def on_gpu(args):
    import numpy as np
    import torch

    return {k: torch.from_numpy(v.copy()).cuda() if isinstance(v, np.ndarray) else v for k, v in args.items()}


class Recorder:
    """A pytest plugin that keeps the result of every test."""

    def pytest_runtest_logreport(self, report):
        if report.when == "call" or report.outcome != "passed":
            entry = dict(name=report.nodeid, outcome=report.outcome, seconds=round(report.duration, 4))
            entry.update(dict(report.user_properties))
            if report.failed:
                entry["message"] = report.longreprtext[-3000:]
            elif report.skipped:
                entry["message"] = str(report.longrepr)[-300:]
            results["tests"].append(entry)


def same_file_in_both():
    import torch

    for name, sizes in (
        ("vector_add", [(1000, 256), (1_000_003, 1024)]),
        ("softmax", [(9, 60, 4, 64), (100, 1001, 8, 1024), (64, 1024, 1, 1024)]),
        ("matmul", [(40, 37, 50, 32, 32, 16), (300, 211, 129, 32, 32, 32)]),
        ("attention", [(20, 50, 40, 16, 64, 32), (300, 100, 64, 16, 128, 32)]),
    ):
        for size in sizes:
            for who in ("tiny", "triton"):
                entry = dict(kernel=name, sizes=size, who=who)
                results["same_file"].append(entry)
                try:
                    case = load(f"{HOME}/examples/{name}.py", who == "triton").case(*size)
                    args = on_gpu(case["args"])
                    case["kernel"][case["grid"]](**args)
                    for output, wanted in case["expected"].items():
                        got = args[output].cpu().double()
                        wanted = torch.from_numpy(wanted).double()
                        entry["largest_error"] = float((got - wanted).abs().max())
                        limit = 1e-5 * wanted.abs() + 1e-6 * wanted.abs().max()
                        entry["right"] = bool(((got - wanted).abs() <= limit).all())
                except Exception:
                    entry["error"] = traceback.format_exc()[-2000:]
    save()


def random_kernels_in_both(seeds, seconds):
    """The same random kernels in real Triton. It says whether our idea of Triton's language is right."""
    import torch
    from kernels import write_kernel
    from test_fuzz import arguments

    start = time.time()
    for seed in seeds:
        if time.time() - start > seconds:
            break
        path, out = f"{HOME}/fuzz_{seed}.py", {}
        open(path, "w").write(write_kernel(seed))
        entry = dict(seed=seed)
        for who in ("tiny", "triton"):
            args = on_gpu(arguments())
            try:
                load(path, who == "triton").fuzz[(2,)](**args, num_warps=[1, 2, 4][seed % 3])
                out[who] = args
            except Exception:
                entry[f"{who}_error"] = traceback.format_exc()[-1500:]
        if len(out) == 2:
            a, b = (torch.cat([o["out_ptr"], o["iout_ptr"].float()]).double() for o in (out["tiny"], out["triton"]))
            entry["same_bits"] = bool((a == b).all())
            entry["largest_difference"] = float((a - b).abs().max())
        results["random_against_triton"].append(entry)
    save()


def warm_up(seconds=2):
    """An idle T4 runs at a low clock. Whoever is measured first would look slow, so keep it busy for a while."""
    import torch

    x, start = torch.randn(2048, 2048, device="cuda"), time.time()
    while time.time() - start < seconds:
        x @ x
        torch.cuda.synchronize()


def timings(rounds=10, launches=10):
    """Both take turns, so that a change of the clock hits both."""
    import torch

    for name, sizes in (
        ("vector_add", (16_777_216, 1024)),
        ("softmax", (4096, 1024, 1, 1024)),
        ("softmax", (4096, 1024, 4, 1024)),
        ("matmul", (1024, 1024, 1024, 32, 32, 32)),
        ("matmul", (1024, 1024, 1024, 64, 64, 16)),
        ("attention", (4096, 128, 64, 8, 128, 32)),
    ):
        ready, seconds = {}, {"tiny": [], "triton": []}
        for who in seconds:
            case = load(f"{HOME}/examples/{name}.py", who == "triton").case(*sizes)
            ready[who] = case["kernel"][case["grid"]], on_gpu(case["args"])
            ready[who][0](**ready[who][1])  # the first call compiles
        warm_up()
        for _ in range(rounds):
            for who, (launch, args) in ready.items():
                launch(**args)
                torch.cuda.synchronize()
                for _ in range(launches):
                    start = time.perf_counter()
                    launch(**args)
                    torch.cuda.synchronize()
                    seconds[who].append(time.perf_counter() - start)
        for who, all_times in seconds.items():
            low, middle, high = (1000 * f(all_times) for f in (min, statistics.median, max))
            entry = dict(kernel=name, sizes=sizes, who=who, median_ms=middle, min_ms=low, max_ms=high)
            results["times"].append(entry | {"launches": len(all_times)})
        save()


def main():
    zipfile.ZipFile(io.BytesIO(base64.b64decode(ARCHIVE))).extractall(HOME)
    os.chdir(HOME)
    sys.path[:0] = [HOME, f"{HOME}/tests"]
    query = ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"]
    gpu = subprocess.run(query, capture_output=True, text=True).stdout.strip().split("\n")
    results["versions"] = dict(
        gpu=gpu, python=platform.python_version(), **{n: version(n) for n in ("numpy", "torch", "triton", "pytest")}
    )
    print(json.dumps(results["versions"], indent=1), flush=True)
    save()
    import torch

    assert torch.cuda.is_available(), "torch does not see a GPU, so there is nothing to test here"
    results["versions"]["cuda_of_torch"] = torch.version.cuda
    steps = [lambda: __import__("pytest").main(["-q", "--maxfail=40", "tests"], plugins=[Recorder()])]
    if not results["versions"]["triton"].startswith("missing"):
        steps += [same_file_in_both, lambda: random_kernels_in_both(range(60), 240), timings]
    else:
        print("Triton can't be imported, so the comparison is skipped.")
    for step in steps:
        try:
            step()
        except Exception:
            results["errors"].append(traceback.format_exc()[-3000:])
        save()
    print("finished", flush=True)


if __name__ == "__main__":
    main()
