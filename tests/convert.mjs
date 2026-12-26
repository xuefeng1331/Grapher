// node tests/convert.mjs — checks the page's converter between the formula editor's LaTeX and the engine's text
import {readFileSync} from 'node:fs';
const page = readFileSync(new URL('../index.html', import.meta.url), 'utf8');
const code = page.slice(page.indexOf('// ---------- formulas: the editor'), page.indexOf('// ---------- the formula editor (MathLive)'));
const {toText, toLatex} = new Function(code + '\nreturn {toText, toLatex};')();

let bad = 0;
const check = (got, want, what) => { if (got !== want) { bad++; console.log(`✗ ${what}\n    got  ${JSON.stringify(got)}\n    want ${JSON.stringify(want)}`); } };

// what the editor's keys and typing make → what the engine reads
for (const [latex, text] of [
  ['y=x^2+1', 'y = x^(2) + 1'], ['\\sin\\left(x\\right)', 'sin(x)'], ['\\sin x', 'sin(x)'], ['\\sin 2x+1', 'sin(2 x) + 1'],
  ['\\sin x\\cos x', 'sin(x) cos(x)'], ['\\sin\\left(x\\right)^2', 'sin(x)^(2)'], ['\\sin^2x', 'sin(x)^(2)'], ['\\sin^{-1}x', 'asin(x)'],
  ['-\\sin x', '-sin(x)'], ['\\left|x\\right|-1', 'abs(x) - 1'], ['2\\left|x\\right|-1', '2 abs(x) - 1'], ['\\sqrt2', 'sqrt(2)'],
  ['\\sqrt[3]{x}', 'cbrt(x)'], ['\\sqrt[5]{x}', 'nroot(x, 5)'], ['\\frac{1}{2x}', '(1/(2 x))'], ['x^{\\left(\\frac13\\right)}', 'x^(((1/3)))'],
  ['\\pi\\cdot r', 'π * r'], ['x\\le3', 'x <= 3'], ['z\\to z^2+c', 'z -> z^(2) + c'], ["f^{\\prime}\\left(x\\right)", "f' (x)"],
  ['\\log_{2}\\left(x\\right)', 'log(2, x)'], ['\\operatorname{\\mathrm{floor}}\\left(x\\right)', 'floor(x)'], ['x\\bmod3', 'x % 3'],
  ['\\left(\\cos\\left(t\\right),\\sin\\left(t\\right)\\right)', '(cos(t), sin(t))'], ['r=6\\cos\\left(4\\theta\\right)', 'r = 6 cos(4 θ)'],
  ['\\sum_{k=1}^{n}k^2', 'sum(k^(2), k, 1, n)'], ['\\sum_{k=1}^{n}\\frac{1}{k}+1', 'sum((1/k), k, 1, n) + 1'], ['\\prod_{k=1}^{5}k', 'prod(k, k, 1, 5)'],
  ['\\sum_{\\left(k=1\\right)}^{n}k', 'sum(k, k, 1, n)'], ['\\int_0^{x}t^2\\,\\differentialD t', 'integral(t^(2), t, 0, x)'], ['\\int_0^{x}t^2dt', 'integral(t^(2), t, 0, x)'],
  ['\\frac{\\differentialD}{\\differentialD x}\\left(x^3\\right)', 'deriv(x^(3), x)'], ['\\frac{d}{dx}x^3+1', 'deriv(x^(3), x) + 1'],
  ['\\placeholder{}+1', '⬚ + 1'], ['a_{1}+b', 'a_1 + b'], ['x²+1', 'x^(2) + 1'], ['x⁻¹', 'x^(-1)'], ['a=-2.5', 'a = -2.5'], ['2xe^{x}', '2 xe^(x)'],
]) check(toText(latex), text, latex);

// saved rows, examples and sliders shown in the editor, read back
for (const [text, back] of [
  ['y = 2x + 1', 'y = 2 x + 1'], ['y = ax² + bx + c', 'y = ax^(2) + bx + c'], ['f(x) = x^3 - 3x', 'f (x) = x^(3) - 3 x'],
  ['y = |x| - 1', 'y = abs(x) - 1'], ['y = √(x) + x⁻¹', 'y = sqrt(x) + x^(-1)'], ['y = sum(k^2, k, 1, n)', 'y = sum(k^(2), k, 1, n)'],
  ['y = log(2, x)', 'y = log(2, x)'], ['a = -2.5', 'a = -2.5'], ['y = 1/(1+e^(-x))', 'y = (1/(1 + e^(-x)))'], ["y = f'(x)", "y = f' (x)"],
  ['y = integral(t^2, t, 0, x)', 'y = integral(t^(2), t, 0, x)'], ['-2x^4 + 3x^2', '-2 x^(4) + 3 x^(2)'], ['y = -x^2', 'y = -x^(2)'], ['y = deriv(x^3, x)', 'y = deriv(x^(3), x)'], ['y = nroot(x, 5)', 'y = nroot(x, 5)'],
]) check(toText(toLatex(text)), back, text);

// text the editor can't show as math still comes through without throwing
for (const text of ['y = sin x', 'y = x.real', '__import__("os")', '2 < x = 3', 'y = x⁻', 'y = ', '', '\\frac{a}{b}', 'y = {x}^%'])
  try { toText(toLatex(text)); } catch (e) { bad++; console.log(`✗ ${text} threw ${e}`); }

console.log(bad ? `${bad} failed` : 'all passed');
process.exit(bad ? 1 : 0);
