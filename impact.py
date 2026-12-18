"""Bounded static change-impact analysis for the workspace tool registry."""
import ast
from collections import defaultdict, deque
from pathlib import PurePosixPath
import posixpath
import re

JS = (".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs")
IMPORTS = re.compile(r"""(?:\bfrom\s*|\bimport\s*(?:\(\s*)?|\brequire\s*\(\s*)["'](\.[^"'\n]+)["']""")


def dependencies(name, text):
    path = PurePosixPath(name)
    if path.suffix == ".py":
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, ast.Import):
                paths = [entry.name.replace(".", "/") for entry in node.names]
            elif isinstance(node, ast.ImportFrom):
                prefix = path.parent.parts
                if node.level > len(prefix)+1:
                    continue
                root = prefix[:len(prefix)-node.level+1] if node.level else ()
                base = "/".join((*root, *(node.module.split(".") if node.module else [])))
                paths = [base] + [posixpath.join(base, alias.name) for alias in node.names]
            else:
                continue
            for value in paths:
                for source in ("", "src/"):
                    yield source+value+".py", node.lineno
                    yield source+value+"/__init__.py", node.lineno
    else:
        for match in IMPORTS.finditer(text):
            stem = posixpath.normpath(posixpath.join(str(path.parent), match[1]))
            line = text.count("\n", 0, match.start())+1
            yield stem, line
            for suffix in JS:
                yield stem+suffix, line
                yield stem+"/index"+suffix, line
            if stem.endswith(".js"):
                yield stem[:-3]+".ts", line
                yield stem[:-3]+".tsx", line


def analyze(ws, path, depth=3):
    depth = max(1, min(5, int(depth)))
    full = ws.path(path)
    if not full.is_file() or full.suffix not in (".py", *JS):
        raise ValueError("Choose a Python or JavaScript/TypeScript source file.")
    target = ws.rel(full)
    imports = defaultdict(dict)
    skipped = scanned = size = 0
    truncated = False
    for file in ws.files():
        if file.suffix not in (".py", *JS):
            continue
        if scanned >= 2000 or size >= 16_000_000:
            truncated = True
            break
        scanned += 1
        try:
            name = ws.rel(file)
            text = ws.text(file)
            size += len(text)
            for module, line in dependencies(name, text):
                imports[module].setdefault(name, line)
        except (OSError, SyntaxError, ValueError, RecursionError):
            skipped += 1
    todo, seen = deque([(target, 0)]), {target}
    hits, tests = [], []
    while todo:
        module, level = todo.popleft()
        if level >= depth:
            continue
        for name, line in sorted(imports[module].items()):
            if name in seen:
                continue
            seen.add(name)
            todo.append((name, level+1))
            hits.append(f"{name}:{line} imports {module} (depth {level+1})")
            if re.search(r"(^|/)(tests?/|test_)|(_test|\.test|\.spec)\.", name):
                tests.append(name)
    return "\n".join([f"Static impact of {target}: {len(hits)} possible dependents.",
                      "Related tests: " + (", ".join(tests[:20]) or "none identified"),
                      f"Scanned {scanned}, skipped {skipped}, scan capped: {truncated}.",
                      *hits[:60]])[:5000]
