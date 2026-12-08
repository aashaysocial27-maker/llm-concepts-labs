"""Check the line-by-line comments in the notebook sources.

    python tools/check_comments.py lab01 [lab02 ...]

For each lab: (1) the code is unchanged from git HEAD apart from comments (same syntax tree), (2) every statement
has a comment on the line above or at the end of its line, (3) comment lines fit Colab without sideways scrolling.
Statements that need no comment: pass, continue, break, raise NotImplementedError (under a TODO), and the only statement
under an `if` whose own line is commented.
"""
import ast
import re
import importlib
import subprocess
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "nblabs"))
import nbcommon  # noqa: E402

WIDTH = 10_000   # a one-line comment under a long code line may be long
SKIP = (ast.Pass, ast.Continue, ast.Break, ast.Raise)


def cells_of(mod):
    out = []
    for c in mod.CELLS:
        if c[0] == "code":
            out += [s for s in c[1:] if s is not None]
        else:
            out.append(("md", c[1]))
    return out


def head_module(name):
    src = subprocess.run(["git", "show", f"HEAD:tools/nblabs/{name}.py"], cwd=HERE.parent,
                         capture_output=True, text=True, check=True).stdout
    m = types.ModuleType(name + "_head"); exec(compile(src, name, "exec"), m.__dict__); return m


def problems(code):
    lines = code.splitlines(); bad = []
    tree = ast.parse(code)

    def commented(i, end=None):
        """A comment on the line itself, just above it, or just below the statement's last line."""
        prev = next((lines[j].strip() for j in range(i - 1, -1, -1) if lines[j].strip()), "")
        end = i if end is None else end
        after = lines[end + 1].strip() if end + 1 < len(lines) else ""
        return "#" in lines[i] or prev.startswith("#") or after.startswith("# What:")

    def last_line(node):
        """The statement's last line; for a block (for, if, def...) the line with its colon."""
        if hasattr(node, "body") and isinstance(node.body, list) and node.body:
            for k in range(node.lineno - 1, node.body[0].lineno - 1):
                if re.sub(r"\s+#[^'\"]*$", "", lines[k]).rstrip().endswith(":"):
                    return k
            return node.lineno - 1
        return node.end_lineno - 1

    covered = set()                      # the one statement under a commented if covers itself
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and len(node.body) == 1 and commented(node.lineno - 1, last_line(node)):
            covered.add(id(node.body[0]))
    for node in ast.walk(tree):
        if not isinstance(node, ast.stmt) or isinstance(node, SKIP) or id(node) in covered:
            continue
        if not commented(node.lineno - 1, last_line(node)):
            bad.append(f"no comment: {lines[node.lineno - 1].strip()[:80]}")
    for ln in lines:
        if ln.strip().startswith("#") and len(ln) > WIDTH:
            bad.append(f"comment over {WIDTH} chars: {ln.strip()[:60]}…")
    return bad


def main(names):
    fails = 0
    for name in names:
        new, old = cells_of(importlib.import_module(name)), cells_of(head_module(name))
        assert len(new) == len(old), f"{name}: cell count changed"
        n = 0
        for a, b in zip(new, old):
            if isinstance(a, tuple):
                if a != b: print(f"✗ {name}: a text cell changed"); fails += 1
                continue
            n += 1
            if ast.dump(ast.parse(a)) != ast.dump(ast.parse(b)):
                print(f"✗ {name} code cell {n}: code changed, not just comments"); fails += 1
            for p in problems(a):
                print(f"✗ {name} code cell {n}: {p}"); fails += 1
        print(f"{'✓' if not fails else '…'} {name}: {n} code cells checked")
    setup = nbcommon.SETUP
    for p in problems(setup):
        print(f"✗ setup cell: {p}"); fails += 1
    print("ALL GOOD" if not fails else f"{fails} problems"); return fails


if __name__ == "__main__":
    sys.exit(1 if main(sys.argv[1:] or ["lab01"]) else 0)
