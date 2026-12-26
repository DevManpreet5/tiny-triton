"""Count lines of code in the package: no blanks, no comments."""

import io
import pathlib
import sys
import tokenize

LIMIT = 1500
SKIP = {tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT, tokenize.ENDMARKER}


def count(source: str) -> int:
    """Lines that hold at least one token that is not a comment. Docstrings count as code."""
    lines = set()
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type not in SKIP:
            text = token.string.split("\n")
            lines.update(token.start[0] + i for i, line in enumerate(text) if line.strip())
    return len(lines)


def main() -> int:
    package = pathlib.Path(__file__).resolve().parent.parent / "tiny_triton"
    total = 0
    for path in sorted(package.glob("*.py")):
        lines = count(path.read_text())
        total += lines
        print(f"{lines:5}  {path.name}")
    print(f"{total:5}  total, limit {LIMIT}")
    return total >= LIMIT


if __name__ == "__main__":
    sys.exit(main())
