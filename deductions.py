"""Exact linear systems and finite propositional entailment without eval."""
import ast
from fractions import Fraction
import re


def parse(text, logical=False):
    text = text.strip()
    if not re.fullmatch(r"[a-zA-Z0-9_ ()&|~]+" if logical else r"[a-zA-Z0-9_ ().+*/-]+", text):
        raise ValueError("Unsupported characters")
    try:
        tree = ast.parse(text, mode="eval")
    except (SyntaxError, RecursionError) as exc:
        raise ValueError("Invalid expression") from exc
    if sum(1 for _ in ast.walk(tree)) > 80:
        raise ValueError("Expression too complex")
    return tree.body, text


def names(trees, maximum):
    result = sorted({n.id for tree, _ in trees for n in ast.walk(tree) if isinstance(n, ast.Name)})
    if not 1 <= len(result) <= maximum or any(len(n)>24 for n in result):
        raise ValueError(f"Use 1 to {maximum} short variable names")
    return result


def solve(text):
    """Convert affine expressions to coefficient vectors and row reduce over rationals."""
    equations = text.split(";")
    if len(text)>600 or len(equations)>8 or any(e.count("=")!=1 for e in equations):
        raise ValueError("Use up to eight equations separated by semicolons")
    trees = [parse(side) for e in equations for side in e.split("=")]
    variables = names(trees, 8)
    n = len(variables)

    def vector(node, source):
        row = [Fraction(0)]*(n+1)
        if isinstance(node, ast.Name):
            row[variables.index(node.id)] = Fraction(1)
        elif isinstance(node, ast.Constant):
            raw = ast.get_source_segment(source, node)
            if not re.fullmatch(r"[0-9]{1,12}(?:\.[0-9]{1,12})?", raw):
                raise ValueError("Use small decimal literals")
            row[-1] = Fraction(raw)
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            sign = -1 if isinstance(node.op, ast.USub) else 1
            row = [sign*v for v in vector(node.operand, source)]
        elif isinstance(node, ast.BinOp):
            a, b = vector(node.left, source), vector(node.right, source)
            if isinstance(node.op, ast.Add):
                return [u+v for u, v in zip(a, b)]
            if isinstance(node.op, ast.Sub):
                return [u-v for u, v in zip(a, b)]
            if isinstance(node.op, ast.Mult):
                if any(b[:-1]):
                    a, b = b, a
                if not any(b[:-1]):
                    return [v*b[-1] for v in a]
            if isinstance(node.op, ast.Div) and not any(b[:-1]) and b[-1]:
                return [v/b[-1] for v in a]
            raise ValueError("Expected linear terms with nonzero constant divisors")
        else:
            raise ValueError("Unsupported term")
        return row

    rows = [[a-b for a,b in zip(vector(*left), vector(*right))]
            for left,right in zip(trees[::2], trees[1::2])]
    original = rows.copy()
    rank = 0
    for col in range(n):
        pivot = next((i for i in range(rank, len(rows)) if rows[i][col]), None)
        if pivot is None:
            continue
        rows[rank], rows[pivot] = rows[pivot], rows[rank]
        rows[rank] = [v/rows[rank][col] for v in rows[rank]]
        for i, row in enumerate(rows):
            if i != rank and row[col]:
                rows[i] = [a-row[col]*b for a,b in zip(row, rows[rank])]
        rank += 1
    if any(not any(row[:-1]) and row[-1] for row in rows):
        return "Inconsistent equations. No solution."
    if rank < n:
        return f"Infinitely many solutions with {n-rank} free variables."
    values = [-rows[i][-1] for i in range(n)]
    if any(sum(a*b for a,b in zip(row, values)) + row[-1] for row in original):
        raise ValueError("Substitution failed")
    return ", ".join(f"{k} = {v}" for k,v in zip(variables,values)) + f". Checked {len(rows)} equations."


def prove(text):
    """Bit-parallel truth table. Return a witness when the conclusion fails."""
    if len(text)>600 or text.count("|-")!=1:
        raise ValueError("Use premises separated by semicolons followed by |- conclusion")
    left, right = text.split("|-")
    trees = [parse(t, True) for t in ((left.split(";") if left.strip() else [])+[right])]
    variables = names(trees, 12)
    count = 1 << len(variables)
    mask = (1 << count)-1
    columns = {name: mask // ((1 << (1 << i))+1) << (1 << i)
               for i,name in enumerate(variables)}

    def visit(node):
        if isinstance(node, ast.Name):
            return columns[node.id]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Invert):
            return mask ^ visit(node.operand)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitAnd):
            return visit(node.left) & visit(node.right)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
            return visit(node.left) | visit(node.right)
        raise ValueError("Use proposition names, ~, & and |")
    valid = mask
    for tree,_ in trees[:-1]:
        valid &= visit(tree)
    failures = valid & ~visit(trees[-1][0])
    if not valid:
        return "Inconsistent premises. No satisfying assignment."
    if not failures:
        return f"Entailed in all {valid.bit_count()} satisfying assignments."
    witness = (failures & -failures).bit_length()-1
    return "Counterexample: " + ", ".join(f"{v}={bool(witness & (1<<i))}" for i,v in enumerate(variables))
