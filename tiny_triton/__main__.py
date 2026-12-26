"""python -m tiny_triton check FILE [--drop-barrier N]
python -m tiny_triton explain FILE [--full]

FILE holds a kernel and a function case() that returns the arguments of tiny_triton.check: kernel, grid, args,
and if you like num_warps and expected. See examples/.
"""

import argparse
import importlib.util
import sys

from . import CompileError, check, explain


def main():
    parser = argparse.ArgumentParser(prog="python -m tiny_triton")
    parser.add_argument("command", choices=["check", "explain"], help="look for bugs, or show what a line turns into")
    parser.add_argument("file", help="a Python file with a kernel and a function case()")
    parser.add_argument("--drop-barrier", type=int, metavar="N", help="check: leave out barrier N, counted from 0")
    parser.add_argument("--full", action="store_true", help="explain: show every instruction, not only the first few")
    options = parser.parse_args()
    spec = importlib.util.spec_from_file_location("kernel_file", options.file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    try:
        case = module.case()
        if options.command == "explain":
            print(explain(case["kernel"], case["args"], case.get("num_warps", 4), None if options.full else 4))
            return 0
        report = check(**case, drop=options.drop_barrier)
    except (CompileError, ValueError) as error:
        print(f"ERROR {error}")
        return 2
    print(report)
    return 1 if report.failed else 0


if __name__ == "__main__":
    sys.exit(main())
