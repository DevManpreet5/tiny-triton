"""Draws docs/barrier.svg for the README: the same four threads with a barrier and without one."""

import pathlib

INK, MUTED, WRITE, READ, BAD, PAPER = "#1f2328", "#656d76", "#2f6f9f", "#4a7c59", "#b3412e", "#ffffff"
STARTS = (0, 26, 8, 52)  # threads never run at exactly the same speed
CELL, LANE, LEFT = 74, 34, 92


def text(x, y, words, color=INK, size=13, anchor="start", weight="normal"):
    style = f'font-size="{size}" fill="{color}" text-anchor="{anchor}" font-weight="{weight}"'
    return f'<text x="{x}" y="{y}" {style}>{words}</text>'


def box(x, y, words, color):
    shape = f'<rect x="{x}" y="{y}" width="{CELL}" height="22" rx="3" fill="{color}"/>'
    return shape + text(x + CELL / 2, y + 15.5, words, PAPER, 12, "middle")


def panel(top, title, barrier):
    out = [text(16, top, title, weight="bold")]
    gate = LEFT + max(STARTS) + CELL + 14
    for t, start in enumerate(STARTS):
        y = top + 16 + t * LANE
        write = LEFT + start
        read = gate + 14 if barrier else write + CELL + 6
        early = not barrier and read < LEFT + STARTS[3] + CELL
        out.append(text(16, y + 15.5, f"thread {t}", MUTED))
        out.append(box(write, y, f"write m[{t}]", WRITE))
        out.append(box(read, y, "read m[3]", BAD if early else READ))
    bottom = top + 16 + 4 * LANE
    if barrier:
        out.append(f'<path d="M{gate} {top + 10}V{bottom}" stroke="{INK}" stroke-width="3"/>')
        out.append(text(gate + 104, top + 16 + 2 * LANE - 2, "Everyone waits here until", MUTED))
        out.append(text(gate + 104, top + 16 + 2 * LANE + 15, "the last write is done.", MUTED))
    else:
        out.append(text(gate + 104, top + 16 + 2 * LANE - 2, "The red reads start before", MUTED))
        out.append(text(gate + 104, top + 16 + 2 * LANE + 15, "thread 3 has finished writing.", MUTED))
    return "".join(out)


def main():
    body = panel(28, "With a barrier", True) + panel(212, "Without it", False)
    head = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 560 372" width="560" font-family="sans-serif">'
    path = pathlib.Path(__file__).resolve().parent.parent / "docs" / "barrier.svg"
    path.write_text(f'{head}<rect width="560" height="372" fill="{PAPER}"/>{body}</svg>\n')


if __name__ == "__main__":
    main()
