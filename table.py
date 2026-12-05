#!/usr/bin/env python3
"""Bảng biến thiên (variation table) of y = f(x), worked out exactly with sympy.

The app carries this file inside it. On the first table it downloads sympy into its data folder, writes this
file next to it and runs it with the PC's own Python, the request on stdin: {"f": "...", "xmin": -10,
"xmax": 10}. f is sympy text with exact numbers (sliders and functions already put in). The answer goes to
stdout as JSON: the table's columns, f′ factored, asymptotes and inflection points, or {"error": code}. Text
the page shows in English or Vietnamese is left to the page; only math goes out from here. The app kills
this process if sympy takes too long.
Self-check: python table.py --selfcheck (with sympy importable)
"""
import ast
import json
import math
import re
import sys

import sympy as sp
from sympy.calculus.util import continuous_domain

SUPERSCRIPT = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")
NAMES = {
    "sin": sp.sin, "cos": sp.cos, "tan": sp.tan, "sec": sp.sec, "csc": sp.csc, "cot": sp.cot,
    "asin": sp.asin, "acos": sp.acos, "atan": sp.atan, "sinh": sp.sinh, "cosh": sp.cosh, "tanh": sp.tanh,
    "asinh": sp.asinh, "acosh": sp.acosh, "atanh": sp.atanh, "sqrt": sp.sqrt, "cbrt": lambda v: sp.real_root(v, 3),
    "exp": sp.exp, "log": sp.log, "log10": lambda v: sp.log(v, 10), "log2": lambda v: sp.log(v, 2),
    "Abs": sp.Abs, "sign": sp.sign, "floor": sp.floor, "ceiling": sp.ceiling, "Mod": sp.Mod, "Min": sp.Min,
    "Max": sp.Max, "atan2": sp.atan2, "pi": sp.pi, "E": sp.E, "GoldenRatio": sp.GoldenRatio,
    "R": lambda s: sp.Rational(s), "x": sp.Symbol("x", real=True),
}
SAFE = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Call, ast.Name, ast.Load, ast.Constant,
        ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.USub, ast.UAdd)


class Problem(Exception):
    """a reason the page explains in the user's language: const, domain, solve, timeout, bad"""


def formula(text):
    """the engine's text to a sympy expression; anything but plain math is refused, it never reaches eval"""
    tree = ast.parse(text, mode="eval")
    for n in ast.walk(tree):
        ok = isinstance(n, SAFE) and not (isinstance(n, ast.Name) and n.id not in NAMES)
        if isinstance(n, ast.Constant) and not isinstance(n.value, (int, float, str)):
            ok = False
        if isinstance(n, ast.Call) and (not isinstance(n.func, ast.Name) or n.keywords):
            ok = False
        if not ok:
            raise Problem("bad")
    return sp.sympify(eval(compile(tree, "<f>", "eval"), {"__builtins__": {}}, dict(NAMES)))


def math_text(s):
    """sympy's '2*sqrt(3)/3 - x**2' -> '2√3/3 − x²'."""
    s = re.sub(r"(?<![\w*])exp\(-1\)", "1/e", s)
    s = s.replace("**", "^").replace("sqrt", "√").replace("pi", "π").replace("exp(", "e^(").replace("log(", "ln(")
    s = s.replace("Abs(", "|").replace("GoldenRatio", "φ")
    s = re.sub(r"\|([^|()]*)\)", r"|\1|", s)  # Abs(x) -> |x|, when nothing is nested inside
    s = re.sub(r"\bE\b", "e", s)
    s = re.sub(r"\^(\d+)", lambda m: m[1].translate(SUPERSCRIPT), s)
    s = re.sub(r"√\((\w+)\)", r"√\1", s)
    s = re.sub(r"(\d)\*(?=\D)", r"\1", s)
    s = re.sub(r"(?<=[\w)])\*(?=\()", "", s).replace("*", "·")  # 3x(x − 2), (x + 1)(x − 1)
    return s.replace("-", "−")


def variation_table(text, xmin, xmax):
    """y = f(x) -> the columns of its bảng biến thiên: points (x, y′ mark, values) and the segments between
    them (sign of y′, or a gap where f isn't defined)."""
    x = NAMES["x"]
    exact = lambda v: sp.Rational(f"{float(v):.6g}")
    f = formula(text)
    df = sp.simplify(sp.diff(f, x))
    if x not in f.free_symbols or df == 0:
        raise Problem("const")

    num = lambda v: complex(sp.N(v)).real
    finite_set = lambda s: s == sp.S.EmptySet or isinstance(s, sp.FiniteSet)
    dom = continuous_domain(f, x, sp.S.Reals)
    crit, note = sp.solveset(df, x, dom), None
    if not finite_set(crit):  # endless turns (like sin): only the graph's x range
        dom = dom.intersect(sp.Interval(exact(xmin), exact(xmax)))
        crit = sp.solveset(df, x, dom)
        note = {"xmin": float(exact(xmin)), "xmax": float(exact(xmax))}
        if not finite_set(crit):
            raise Problem("solve")
    ivs = list(dom.args) if isinstance(dom, sp.Union) else [dom]
    if not ivs or not all(isinstance(iv, sp.Interval) for iv in ivs):
        raise Problem("domain")
    ivs.sort(key=lambda iv: num(iv.inf))
    kinks = set()  # inside the domain but f′ is undefined there, like |x| at 0
    try:
        missing = dom - continuous_domain(df, x, dom)
        if isinstance(missing, sp.FiniteSet):
            kinks = set(missing)
    except Exception:
        pass

    def label(v):
        if v == sp.oo:
            return "+∞"
        if v == -sp.oo:
            return "−∞"
        try:
            c = complex(sp.N(v))
        except (TypeError, ValueError):
            return "?"  # no limit, like sin(x) as x -> ∞
        if abs(c.imag) > 1e-9 * max(1.0, abs(c.real)) or not math.isfinite(c.real):
            return "?"
        s = math_text(sp.sstr(v))
        exact = len(s) <= 9 and not isinstance(v, sp.Float) and not re.search(r"[A-Za-z]", re.sub(r"ln|e", "", s))
        return s if exact else "≈" + f"{c.real:.4g}".replace("-", "−")  # sin(10) and friends read better as decimals

    def at(v):  # f(v), or the one-sided limit when v is an open end
        return label(sp.simplify(f.subs(x, v)))

    def raw_limit(v, side="+", g=None):
        try:
            return sp.limit(f if g is None else g, x, v, side)
        except Exception:
            return sp.nan

    def limit(v, side):
        return label(raw_limit(v, side))

    def sign(p, q, g=None):  # sign of f′ (or g) between two neighbouring points
        t = (0 if p.is_infinite and q.is_infinite else q - 1 if p.is_infinite
             else p + 1 if q.is_infinite else (p + q) / 2)
        s = num((df if g is None else g).subs(x, t))
        return "+" if s > 0 else "−" if s < 0 else "0"

    def end(v, is_open, side, is_left):
        hole = bool(is_open and v.is_finite)
        value = limit(v, side) if is_open else at(v)
        return {"x": label(v), "dy": "||" if hole or v in kinks else "", "hole": hole,
                "left": None if is_left else value, "right": value if is_left else None}

    cols, prev = [], None
    for iv in ivs:
        a, b = iv.inf, iv.sup
        if prev is not None and prev == a:  # a single missing point, like x = 1 in 1/(x - 1)
            cols[-1]["right"] = limit(a, "+")
        else:
            if prev is not None:
                cols.append({"gap": True})
            cols.append(end(a, iv.left_open, "+", True))
        inside = sorted({c for c in [*crit, *kinks] if num(a) < num(c) < num(b)}, key=num)
        stops = [a, *inside, b]
        for k in range(1, len(stops)):
            cols.append({"sign": sign(stops[k - 1], stops[k])})
            if k < len(stops) - 1:
                v = at(stops[k])
                cols.append({"x": label(stops[k]), "dy": "||" if stops[k] in kinks else "0", "hole": False, "left": v, "right": v})
        cols.append(end(b, iv.right_open, "-", False))
        prev = b

    # asymptotes (tiệm cận): vertical where f shoots off to ±∞ at an open end; horizontal or oblique from the
    # limits at ±∞
    is_inf = lambda v: v == sp.oo or v == -sp.oo
    is_num = lambda v: bool(v.is_real) and bool(v.is_finite)
    lines = []

    def add(line):
        if line["text"] not in (seen["text"] for seen in lines):
            lines.append(line)

    for iv in ivs:
        for v, side, is_open in ((iv.inf, "+", iv.left_open), (iv.sup, "-", iv.right_open)):
            if is_open and v.is_finite and is_inf(raw_limit(v, side)):
                add({"kind": "v", "text": f"x = {label(v)}", "x": num(v)})
    ends = ([-sp.oo] if ivs[0].inf == -sp.oo else []) + ([sp.oo] if ivs[-1].sup == sp.oo else [])
    for v in ends if not note else []:  # only when the table really reaches ±∞
        far = raw_limit(v)
        if is_num(far):
            add({"kind": "h", "text": f"y = {label(far)}", "y": num(far)})
        elif is_inf(far):
            a = raw_limit(v, g=f / x)
            b = raw_limit(v, g=f - a * x) if is_num(a) and a != 0 else sp.nan
            if is_num(b):
                add({"kind": "o", "text": f"y = {math_text(sp.sstr(sp.expand(a * x + b)))}", "a": num(a), "b": num(b)})

    # inflection points (điểm uốn): f″ = 0 *and* f″ changes sign there (x⁴ has f″(0) = 0 but no bend)
    d2, bends = sp.simplify(sp.diff(df, x)), []
    turns = sp.solveset(d2, x, dom) if d2 != 0 else sp.S.EmptySet
    for iv in ivs if finite_set(turns) else []:
        inside = sorted((c for c in turns if num(iv.inf) < num(c) < num(iv.sup)), key=num)
        stops = [iv.inf, *inside, iv.sup]
        signs = [sign(stops[k - 1], stops[k], d2) for k in range(1, len(stops))]
        for k, c in enumerate(inside):
            if {signs[k], signs[k + 1]} == {"+", "−"}:
                yc = sp.simplify(f.subs(x, c))
                bends.append({"x": label(c), "y": label(yc), "xv": num(c), "yv": num(yc)})
    try:
        shown = sp.factor(df)  # the textbook form: (x² − 2x − 1)/(x − 1)², not simplify's mix
    except Exception:
        shown = df
    return {"f": math_text(sp.sstr(f)), "df": math_text(sp.sstr(shown)), "cols": cols, "note": note,
            "lines": lines, "bends": bends}


def answer(req):
    if not (math.isfinite(req["xmin"]) and math.isfinite(req["xmax"]) and req["xmin"] < req["xmax"]):
        return {"error": "bad"}
    try:
        return variation_table(str(req["f"]), float(req["xmin"]), float(req["xmax"]))
    except Problem as p:
        return {"error": str(p)}
    except Exception:
        return {"error": "solve"}


def selfcheck():
    def bbt(text, xmin=-10, xmax=10):  # -> (x row, y′ row, y row) as plain strings
        t = variation_table(text, xmin, xmax)
        row = lambda point, seg: [c[point] if "x" in c else seg(c) for c in t["cols"]]
        values = lambda c: "|".join(v for v in (c["left"], c["right"]) if v) if c["hole"] else c["left"] or c["right"]
        return (row("x", lambda c: ""), row("dy", lambda c: "gap" if c.get("gap") else c["sign"]),
                [values(c) if "x" in c else "" for c in t["cols"]])
    assert bbt("x**3 - 3*x") == (["−∞", "", "−1", "", "1", "", "+∞"], ["", "+", "0", "−", "0", "+", ""],
                                 ["−∞", "", "2", "", "−2", "", "+∞"])
    assert bbt("(x + 1)/(x - 1)") == (["−∞", "", "1", "", "+∞"], ["", "−", "||", "−", ""], ["1", "", "−∞|+∞", "", "1"])
    assert bbt("sqrt(4 - x**2)") == (["−2", "", "0", "", "2"], ["||", "+", "0", "−", "||"], ["0", "", "2", "", "0"])
    assert bbt("log(x)")[1:] == (["||", "+", ""], ["−∞", "", "+∞"])
    assert bbt("sqrt(x**2 - 1)")[1] == ["", "−", "||", "gap", "||", "+", ""]
    assert bbt("x*log(x)")[0][2] == "1/e" and bbt("x*log(x)")[2][2] == "−1/e"
    assert bbt("x**3/3 - (2)*x")[0][2] == "−√2"  # a slider m = 2, put in by the engine
    assert bbt("(R('0.1')*x**2)")[0] == ["−∞", "", "0", "", "+∞"]
    sin_table = bbt("sin(x)", -2, 4)
    assert sin_table[0] == ["−2", "", "−π/2", "", "π/2", "", "4"] and sin_table[2][0] == "≈−0.9093"

    def facts(text, xmin=-10, xmax=10):  # -> (asymptote equations, inflection points)
        t = variation_table(text, xmin, xmax)
        return [f'{a["kind"]}: {a["text"]}' for a in t["lines"]], [(b["x"], b["y"]) for b in t["bends"]]
    assert facts("(2*x - 1)/(x + 1)") == (["v: x = −1", "h: y = 2"], [])
    assert facts("(x**2 + 1)/(x - 1)") == (["v: x = 1", "o: y = x + 1"], [])
    assert facts("x**3 - 3*x**2 + 2") == ([], [("1", "0")])
    assert facts("x**4") == ([], [])  # f″(0) = 0 but no change of concavity
    assert facts("log(x)") == (["v: x = 0"], []) and facts("E**x") == (["h: y = 0"], [])
    assert facts("sin(x)", -2, 4) == ([], [("0", "0"), ("π", "0")])
    derivative = lambda text: variation_table(text, -10, 10)["df"]
    assert derivative("(x**2 + 1)/(x - 1)") == "(x² − 2x − 1)/(x − 1)²" and derivative("x**3 - 3*x**2 + 2") == "3x(x − 2)"
    for bad, why in [("(5)", "const"), ("__import__('os')", "bad"), ("x.real", "bad"), ("open('f')", "bad")]:
        try:
            variation_table(bad, -10, 10)
        except (Problem, SyntaxError) as p:
            assert str(p) == why or isinstance(p, SyntaxError), (bad, p)
            continue
        raise AssertionError(f"table should refuse {bad!r}")
    assert answer({"f": "x**2", "xmin": -1.0, "xmax": 1.0})["cols"][2]["x"] == "0"
    print("ok")


if __name__ == "__main__":
    if sys.argv[1:] == ["--selfcheck"]:
        selfcheck()
    else:
        req = json.loads(sys.stdin.read(1 << 16) or "{}")
        try:
            out = answer({"f": str(req.get("f", "")), "xmin": float(req.get("xmin", -10)), "xmax": float(req.get("xmax", 10))})
        except (TypeError, ValueError):
            out = {"error": "bad"}
        try:
            print(json.dumps(out, allow_nan=False))  # ASCII: a Windows console can't print −∞
        except ValueError:  # a NaN slipped into the numbers
            print(json.dumps({"error": "solve"}))
