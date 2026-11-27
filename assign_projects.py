#!/usr/bin/env python3
"""Randomly assign project proposals (Data Science and AI) to student groups.

Usage:
    python assign_projects.py --ds 1 2 3 4 5 --ai 11 12 13 14 --groups 1 2 3 4 5 6
    python assign_projects.py --ds 1,2,3 --ai 11,12,13 --groups 1,2,3,4,5 --seed 42
    python assign_projects.py --ds "[1:5]" --ai "[11:14]" --groups "[1:6]"

Lists accept single numbers and inclusive ranges "[a:b]" (a..b, both included),
which can be mixed: --ds 1 2 "[10:15]". Quote ranges so the shell leaves them alone.

Rules:
  * each project list must contain at least n/2 projects (n = number of groups);
  * the same number of DS and AI projects is picked; with an odd number of
    groups, one extra AI project is picked;
  * projects are drawn uniformly at random, without replacement.
"""

import argparse
import math
import random
import re
import sys


# --------------------------------------------------------------------------- #
# Input parsing and validation
# --------------------------------------------------------------------------- #
_ITEM = re.compile(r"\[?\s*(-?\d+)\s*:\s*(-?\d+)\s*\]?|(-?\d+)")


def parse_numbers(tokens):
    """Parse a list of numbers; ranges like [3:7] expand to 3..7, both included.

    Examples: ['1', '2,3', '4 5'] -> [1, 2, 3, 4, 5]
              ['[3:7]']           -> [3, 4, 5, 6, 7]
              ['1,2', '[10:12]']  -> [1, 2, 10, 11, 12]
    Raises ValueError on malformed input or on an empty range such as [7:3].
    """
    text = " ".join(str(t) for t in tokens).replace(",", " ")
    numbers, pos = [], 0
    while True:
        while pos < len(text) and text[pos].isspace():
            pos += 1
        if pos >= len(text):
            return numbers
        m = _ITEM.match(text, pos)
        if not m:
            raise ValueError(f"cannot parse {text[pos:].split()[0]!r}")
        if m.group(3) is not None:
            numbers.append(int(m.group(3)))
        else:
            lo, hi = int(m.group(1)), int(m.group(2))
            if lo > hi:
                raise ValueError(f"empty range [{lo}:{hi}] (start is greater than end)")
            numbers.extend(range(lo, hi + 1))
        pos = m.end()


def validate(ds, ai, groups):
    """Return a list of human-readable error messages (empty if all is fine)."""
    errors = []
    for name, values in (("DS projects", ds), ("AI projects", ai), ("groups", groups)):
        if not values:
            errors.append(f"The list of {name} is empty.")
        elif len(set(values)) != len(values):
            errors.append(f"The list of {name} contains duplicate numbers.")

    if groups:
        needed = math.ceil(len(groups) / 2)
        for name, values in (("DS", ds), ("AI", ai)):
            if values and len(values) < needed:
                errors.append(
                    f"Not enough {name} projects: {len(values)} available, but at "
                    f"least {needed} are needed for {len(groups)} groups."
                )
    return errors


def prompt_lists():
    """Ask the user to type the three lists again (used after an error)."""
    result = []
    for label in ("DS projects", "AI projects", "student groups"):
        while True:
            raw = input(f"Enter the {label} (numbers separated by spaces or commas): ")
            try:
                result.append(parse_numbers([raw]))
                break
            except ValueError as e:
                print(f"  Invalid input ({e}). Use integers and/or ranges like [3:7].")
    return result


# --------------------------------------------------------------------------- #
# Assignment
# --------------------------------------------------------------------------- #
def assign(ds, ai, groups, rng):
    """Return a list of (group, area, project), ordered by group number."""
    n = len(groups)
    n_ds = n // 2          # equal split ...
    n_ai = n - n_ds        # ... with one extra AI project if n is odd

    picked = [(p, "DS") for p in rng.sample(ds, n_ds)]
    picked += [(p, "AI") for p in rng.sample(ai, n_ai)]
    rng.shuffle(picked)    # so that area/project <-> group is uniformly random

    return [(g, area, proj) for g, (proj, area) in zip(sorted(groups), picked)]


# --------------------------------------------------------------------------- #
# Output
# --------------------------------------------------------------------------- #
def render_table(rows):
    headers = ("Group", "Area", "Project")
    cells = [headers] + [(f"Group {g}", area, f"Project {p}") for g, area, p in rows]
    widths = [max(len(r[i]) for r in cells) + 2 for i in range(3)]

    def line(left, mid, right):
        return left + mid.join("─" * w for w in widths) + right

    def row(values):
        return "│" + "│".join(f" {v:<{w - 1}}" for v, w in zip(values, widths)) + "│"

    out = [line("┌", "┬", "┐"), row(cells[0]), line("├", "┼", "┤")]
    out += [row(c) for c in cells[1:]]
    out.append(line("└", "┴", "┘"))
    return "\n".join(out)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    parser = argparse.ArgumentParser(
        description="Randomly assign DS and AI project proposals to student groups."
    )
    parser.add_argument("--ds", nargs="*", default=[], help="Data Science project numbers, e.g. 1 2 3 or \"[1:5]\"")
    parser.add_argument("--ai", nargs="*", default=[], help="AI project numbers, e.g. 11 12 or \"[11:14]\"")
    parser.add_argument("--groups", nargs="*", default=[], help="student group numbers, e.g. 1 2 3 or \"[1:6]\"")
    parser.add_argument("--seed", type=int, default=None, help="random seed (reproducible output)")
    args = parser.parse_args()

    try:
        ds, ai, groups = (parse_numbers(a) for a in (args.ds, args.ai, args.groups))
    except ValueError as e:
        print(f"Error: invalid list ({e}). Use integers and/or ranges like [3:7].", file=sys.stderr)
        ds, ai, groups = [], [], []

    while True:
        errors = validate(ds, ai, groups)
        if not errors:
            break
        print("\nInput error:", file=sys.stderr)
        for e in errors:
            print(f"  - {e}", file=sys.stderr)
        print("Let's try again.\n")
        try:
            ds, ai, groups = prompt_lists()
        except EOFError:
            sys.exit(1)

    rng = random.Random(args.seed)
    rows = assign(ds, ai, groups, rng)

    n_ds = sum(1 for _, area, _ in rows if area == "DS")
    print("\nProject assignment\n")
    print(render_table(rows))
    print(f"\n{len(rows)} groups  •  {n_ds} DS projects  •  {len(rows) - n_ds} AI projects")


if __name__ == "__main__":
    main()