# Grapher

A graphing calculator for your own PC. Type equations the way you write them on paper and they are drawn in
your browser, with the math done by a fast Rust engine on every CPU core (and on the graphics card for fractals).

![Grapher drawing y = x³ − 3x with its variation table](docs/screenshot.png)

## Install

**Linux** (any distro from 2018 on, x86-64):

```sh
curl -fsSL https://raw.githubusercontent.com/xuefeng1331/Grapher/main/install.sh | sh
```

This puts the AppImage at `~/.local/bin/grapher` and adds Grapher to your app menu. Run the same command
again to update. You can also download `Grapher-x86_64.AppImage` from
[Releases](https://github.com/xuefeng1331/Grapher/releases), make it executable and double-click it.

**Windows** 10 or 11, in PowerShell:

```powershell
irm https://raw.githubusercontent.com/xuefeng1331/Grapher/main/install.ps1 | iex
```

This installs Grapher for your user and adds it to the Start menu. You can also download `Grapher.exe` from
[Releases](https://github.com/xuefeng1331/Grapher/releases) and run it. The file isn't signed, so Windows may
show "Windows protected your PC": click **More info**, then **Run anyway**.

Grapher opens in your default browser. A second click on the icon brings you back to the same window, and the
app stops by itself a few minutes after you close its page.

## What it does

- **A math editor like GeoGebra's**: fractions stack and powers rise as you type, and the ⌨ keys put in √, |x|,
  fractions, Σ, ∏, ∫, d/dx, f′ and more, with empty boxes to fill in (Tab jumps to the next one).
- **Graphs**: `y = 2x + 1`, any equation in x and y (`x^2 + y^2 = 25`), regions (`y < x^2`), points, polar
  (`r = 2 + cos(3θ)`) and parametric curves (`(cos(t), sin(t))`). You can type `ax²`, `√2 x` and `x⁻¹` as on paper.
- **Sliders**: other letters such as a, b, k become sliders, and ▶ animates them. `f(x) = …` defines a function.
- **Calculus**: sums and products (Σ, ∏), integrals with any bounds, derivatives d/dx and f′(x), nth roots and log base b.
- **Key points**: roots, highs and lows, where curves cross, and the derivative f′(x) drawn dotted.
- **Variation tables** (bảng biến thiên): exact values such as `1 − √2`, f′ factored, asymptotes and inflection points.
- **Fractals**: `z -> z^2 + c` and your own formulas, zoomed as deep as you like, with as many digits as the zoom needs.
- **English and Tiếng Việt**, a phone layout, and PNG export.

Variation tables use [sympy](https://www.sympy.org), so they need **Python 3.9 or newer** on the PC (on
Windows, get it from [python.org](https://www.python.org/downloads/) and tick "Add to PATH"). The first table
downloads sympy (about 7 MB) into `~/.local/share/grapher` or `%LOCALAPPDATA%\Grapher`. Everything else works
without Python.

**On a phone or tablet:** start it with `grapher --lan` (or `Grapher.exe --lan`) and open the address it
prints on a device on the same Wi-Fi. Without `--lan`, Grapher only answers this computer.

## Build from source

You need [Rust](https://rustup.rs).

```sh
cd engine
cargo run --release              # builds, then opens Grapher
cargo test --release             # the engine's tests
```

Release builds work on any x86-64 CPU. For a build that only has to run on your own PC, add
`RUSTFLAGS="-C target-cpu=native"`: deep fractal zooms get faster with the CPU's FMA instruction.

The page is `index.html` and the variation-table code is `table.py`. Both are built into the program, along with
the formula editor ([MathLive](https://mathlive.io) 0.111.4, MIT, in `lib/mathlive`). While you work on the page,
`cargo run --release -- ../index.html` serves the file as it is on disk. `node tests/convert.mjs` checks how the
page turns the editor's formulas into the text the engine reads.

To publish a release, push a tag (`git tag v0.2.0 && git push origin v0.2.0`). GitHub Actions then builds the
AppImage and the .exe and attaches them to the release.

## License

MIT © 雪風
