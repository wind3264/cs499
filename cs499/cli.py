"""The `cs499` command: start labs in your workspace, and verify labs (for course authors).

    uv run cs499 list                 # every lab, and which ones you have started
    uv run cs499 start 00.02-numpy    # copy a lab's starter code into workspace/labs/
    uv run cs499 verify 00.02-numpy   # authors: tests fail on the skeleton, pass on the solution
    uv run cs499 verify --all
"""

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LABS = ROOT / "labs"
SOLUTIONS = ROOT / "solutions"
WORKSPACE = ROOT / "workspace"

PROFILE_TEMPLATE = """\
# My learner profile

The socratic tutor and Claude read this file to pitch explanations at the right level.
Edit it freely.

## Background

- Math courses taken:
- CS courses taken:
- Programming languages I am comfortable in:
- ML experience so far:

## Goals

- What I want to get out of this course:
"""

IGNORE = shutil.ignore_patterns("__pycache__", ".pytest_cache", "*.pyc")


def all_labs() -> list[str]:
    return sorted(p.name for p in LABS.iterdir() if p.is_dir() and (p / "README.md").exists())


def lab_dir(name: str) -> Path:
    path = LABS / name
    if not path.is_dir():
        matches = [lab for lab in all_labs() if lab.startswith(name)]
        if len(matches) == 1:
            return LABS / matches[0]
        sys.exit(f"No lab named {name!r}. Run `uv run cs499 list` to see them.")
    return path


def init_workspace() -> None:
    for sub in ("labs", "tutor", "problems"):
        (WORKSPACE / sub).mkdir(parents=True, exist_ok=True)
    profile = WORKSPACE / "profile.md"
    if not profile.exists():
        profile.write_text(PROFILE_TEMPLATE, encoding="utf-8")


def cmd_list(_: argparse.Namespace) -> None:
    for name in all_labs():
        started = (WORKSPACE / "labs" / name).exists()
        print(f"{'*' if started else ' '} {name}")
    print("\n* = started (in workspace/labs/)")


def cmd_start(args: argparse.Namespace) -> None:
    init_workspace()
    src = lab_dir(args.lab)
    dest = WORKSPACE / "labs" / src.name
    if dest.exists() and not args.force:
        sys.exit(f"{dest.relative_to(ROOT)} already exists. Use --force to overwrite it (this deletes your work there).")
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(src, dest, ignore=IGNORE)
    rel = dest.relative_to(ROOT).as_posix()
    print(f"Started {src.name} in {rel}/")
    print(f"Read {rel}/README.md, then run: uv run pytest {rel}")


def run_tests(directory: Path) -> tuple[int, str]:
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(directory)],
        cwd=directory,
        capture_output=True,
        text=True,
    )
    return result.returncode, result.stdout + result.stderr


def verify(name: str) -> bool:
    src = lab_dir(name)
    solution = SOLUTIONS / src.name
    if not solution.is_dir():
        print(f"FAIL {src.name}: no solution in solutions/{src.name}")
        return False
    with tempfile.TemporaryDirectory() as tmp:
        skeleton = Path(tmp) / "skeleton" / src.name
        solved = Path(tmp) / "solved" / src.name
        shutil.copytree(src, skeleton, ignore=IGNORE)
        shutil.copytree(src, solved, ignore=IGNORE)
        shutil.copytree(solution, solved, dirs_exist_ok=True, ignore=IGNORE)
        skeleton_code, _ = run_tests(skeleton)
        solved_code, solved_out = run_tests(solved)
    ok = True
    if skeleton_code == 0:
        print(f"FAIL {src.name}: tests pass on the unmodified skeleton")
        ok = False
    if solved_code != 0:
        print(f"FAIL {src.name}: tests fail on the reference solution\n{solved_out}")
        ok = False
    if ok:
        print(f"ok   {src.name}")
    return ok


def cmd_verify(args: argparse.Namespace) -> None:
    names = all_labs() if args.all else [args.lab]
    if not names or names == [None]:
        sys.exit("Give a lab name or --all.")
    results = [verify(n) for n in names]
    sys.exit(0 if all(results) else 1)


def main() -> None:
    parser = argparse.ArgumentParser(prog="cs499", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(required=True)

    p = sub.add_parser("list", help="list all labs")
    p.set_defaults(func=cmd_list)

    p = sub.add_parser("start", help="copy a lab's starter code into workspace/labs/")
    p.add_argument("lab", help="lab folder name, e.g. 00.02-numpy (a unique prefix like 00.02 also works)")
    p.add_argument("--force", action="store_true", help="overwrite an existing copy in the workspace")
    p.set_defaults(func=cmd_start)

    p = sub.add_parser("verify", help="(authors) check tests fail on the skeleton and pass on the solution")
    p.add_argument("lab", nargs="?")
    p.add_argument("--all", action="store_true")
    p.set_defaults(func=cmd_verify)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
