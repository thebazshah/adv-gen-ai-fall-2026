#!/usr/bin/env python3
"""Pen-and-paper diffusion (DDPM): generates pen-and-paper.md in this folder.

A 2x2 grey-scale "image" (4 pixels) is diffused with T = 5 steps and generated
back from pure noise. Every number in the document is produced by this script.
Each intermediate result is rounded to 4 decimals and the *rounded* value is
used in the next step, so the document can be reproduced with a calculator.
Run

    python3 diffusion_pen_and_paper.py          # regenerate pen-and-paper.md
    python3 diffusion_pen_and_paper.py --check  # also compare to full precision

Only numpy is required.
"""

import argparse
import re
from pathlib import Path

import numpy as np

DECIMALS = 4
T = 5
ALPHA = np.array([0.9, 0.8, 0.6, 0.4, 0.2])  # alpha_t = 1 - beta_t
BETA = np.round(1 - ALPHA, 10)
PIXELS = ["p1", "p2", "p3", "p4"]  # top-left, top-right, bottom-left, bottom-right

# Toy data distribution: a checkerboard plus a little Gaussian noise on every pixel.
TEMPLATE = np.array([1.0, -1.0, -1.0, 1.0])
DATA_STD = 0.1
X0 = np.array([0.9, -1.1, -1.0, 1.0])  # one training image drawn from it

# Fixed "random" numbers (standard normal draws, rounded to 2 decimals).
FWD_EPS = np.array([  # noise of forward steps t = 1..5
    [0.03, 1.36, 1.22, -0.51],
    [-0.30, -0.53, 0.57, -0.06],
    [0.75, -1.85, 1.57, -0.10],
    [0.68, -0.14, -0.38, 0.46],
    [0.82, -0.20, -0.15, 0.69],
])
EPS_BAR = np.array([-0.87, -1.51, 0.39, -0.67])    # one draw for the direct jump to t = 3
TRAIN_T = 4
TRAIN_EPS = np.array([-1.92, -0.81, -0.47, -1.19])  # noise of the training example
X_T = np.array([-1.49, 0.04, 0.90, -0.23])          # starting point of generation, x_5
REV_Z = np.array([  # noise of reverse steps t = 5, 4, 3, 2 (t = 1 adds none)
    [-0.74, 0.38, 0.72, -0.30],
    [0.54, 1.04, -0.21, -0.81],
    [0.35, 0.25, 1.10, -1.28],
    [-0.66, -0.84, -1.73, 0.13],
])


# --------------------------------------------------------------------------
# The computation. `rnd` is applied after every step: rounding for the hand-
# calculation version, identity for the full-precision reference.
# --------------------------------------------------------------------------
def make_rounder(full_precision):
    if full_precision:
        return lambda x: np.asarray(x, dtype=float)
    return lambda x: np.round(np.asarray(x, dtype=float), DECIMALS) + 0.0  # +0.0 drops "-0"


def schedule(rnd):
    abar, a = [], 1.0
    for al in ALPHA:
        a = float(rnd(a * al))
        abar.append(a)
    abar = np.array(abar)
    abar_prev = np.r_[1.0, abar[:-1]]
    S = {"abar": abar, "abar_prev": abar_prev,
         "sqrt_alpha": rnd(np.sqrt(ALPHA)), "sqrt_beta": rnd(np.sqrt(BETA)),
         "inv_sqrt_alpha": rnd(1 / np.sqrt(ALPHA)), "sqrt_abar": rnd(np.sqrt(abar)),
         "sqrt_1m": rnd(np.sqrt(1 - abar)), "snr": rnd(abar / (1 - abar)),
         "beta_tilde": rnd(BETA * (1 - abar_prev) / (1 - abar))}
    S["eps_coef"] = rnd(BETA / S["sqrt_1m"])
    S["sigma"] = rnd(np.sqrt(S["beta_tilde"]))
    sqrt_abar_prev = np.r_[1.0, S["sqrt_abar"][:-1]]
    S["c0"] = rnd(sqrt_abar_prev * BETA / (1 - abar))
    S["ct"] = rnd(S["sqrt_alpha"] * (1 - abar_prev) / (1 - abar))
    S["k"] = rnd(S["sqrt_1m"] / (abar * DATA_STD ** 2 + 1 - abar))  # optimal noise predictor
    return S


def eps_star(S, t, x, rnd):
    """Best possible noise prediction E[eps | x_t] for the toy data distribution."""
    i = t - 1
    return rnd(S["k"][i] * rnd(x - S["sqrt_abar"][i] * TEMPLATE))


def run(rnd):
    S = schedule(rnd)
    R = {"S": S}
    # ---- forward, one step at a time
    xs = [X0]
    for t in range(1, T + 1):
        i = t - 1
        xs.append(rnd(S["sqrt_alpha"][i] * xs[-1] + S["sqrt_beta"][i] * FWD_EPS[i]))
    R["x"] = np.array(xs)
    # ---- forward, direct jump to t = 3, and the noise equivalent to the 3-step path
    R["x3_direct"] = rnd(S["sqrt_abar"][2] * X0 + S["sqrt_1m"][2] * EPS_BAR)
    R["eps_eff"] = rnd((xs[3] - S["sqrt_abar"][2] * X0) / S["sqrt_1m"][2])
    # ---- posterior q(x_2 | x_3, x_0)
    R["mu_tilde"] = rnd(S["c0"][2] * X0 + S["ct"][2] * xs[3])
    R["post_inner"] = rnd(xs[3] - S["eps_coef"][2] * R["eps_eff"])
    R["mu_tilde_eps"] = rnd(S["inv_sqrt_alpha"][2] * R["post_inner"])
    # ---- one training example
    i = TRAIN_T - 1
    R["train_xt"] = rnd(S["sqrt_abar"][i] * X0 + S["sqrt_1m"][i] * TRAIN_EPS)
    R["train_centred"] = rnd(R["train_xt"] - S["sqrt_abar"][i] * TEMPLATE)
    R["train_hat"] = eps_star(S, TRAIN_T, R["train_xt"], rnd)
    R["train_sq"] = rnd((TRAIN_EPS - R["train_hat"]) ** 2)
    R["train_loss"] = rnd(R["train_sq"].mean())
    R["train_sq0"] = rnd(TRAIN_EPS ** 2)
    R["train_loss0"] = rnd(R["train_sq0"].mean())
    # ---- reverse process (generation)
    steps, x = [], X_T
    for t in range(T, 0, -1):
        i = t - 1
        centred = rnd(x - S["sqrt_abar"][i] * TEMPLATE)
        eps_hat = rnd(S["k"][i] * centred)
        x0_hat = rnd((x - S["sqrt_1m"][i] * eps_hat) / S["sqrt_abar"][i])
        inner = rnd(x - S["eps_coef"][i] * eps_hat)
        mu = rnd(S["inv_sqrt_alpha"][i] * inner)
        z = REV_Z[T - t] if t > 1 else np.zeros(4)
        noise = rnd(S["sigma"][i] * z)
        x_new = rnd(mu + noise)
        steps.append({"t": t, "x": x, "centred": centred, "eps_hat": eps_hat, "x0_hat": x0_hat,
                      "inner": inner, "mu": mu, "z": z, "noise": noise, "x_new": x_new})
        x = x_new
    R["rev"] = steps
    return R


def sampler_statistics(alpha, var_name, n=20000, seed=0):
    """Mean and std of pixels generated by the exact-denoiser sampler (full precision)."""
    rng = np.random.default_rng(seed)
    beta = 1 - alpha
    abar = np.cumprod(alpha)
    abar_prev = np.r_[1.0, abar[:-1]]
    var = beta * (1 - abar_prev) / (1 - abar) if var_name == "beta_tilde" else beta
    x = rng.standard_normal((n, 4))
    for i in range(len(alpha) - 1, -1, -1):
        eps_hat = np.sqrt(1 - abar[i]) / (abar[i] * DATA_STD ** 2 + 1 - abar[i]) * (x - np.sqrt(abar[i]) * TEMPLATE)
        x = (x - beta[i] / np.sqrt(1 - abar[i]) * eps_hat) / np.sqrt(alpha[i])
        if i > 0:
            x = x + np.sqrt(var[i]) * rng.standard_normal((n, 4))
    return x.mean(axis=0), x.std(axis=0)


# --------------------------------------------------------------------------
# Markdown helpers
# --------------------------------------------------------------------------
def f(x, d=DECIMALS):
    s = f"{x:.{d}f}"
    return s[1:] if s.startswith("-") and float(s) == 0 else s


def fm(x, d=DECIMALS):
    """Number for LaTeX: negatives in parentheses so products read clearly."""
    s = f(x, d)
    return f"({s})" if s.startswith("-") else s


# --------------------------------------------------------------------------
# Print layout: keep every table and formula within the width of an A4 page.
# Widths are rough estimates in CSS pixels of GitHub's rendering (16 px font).
# --------------------------------------------------------------------------
PAGE_PX = 540   # usable A4 width for formulas, with a safety margin for the estimate
TABLE_PX = 580  # usable A4 width for tables


def tex_px(s):
    """Estimated rendered width of a LaTeX snippet."""
    w = 0.0

    def matrix(m):
        nonlocal w
        w += sum(9.0 * len(c.strip()) + 16 for c in m.group(1).split("&")) + 20
        return ""

    s = re.sub(r"\\begin\{bmatrix\}(.*?)\\end\{bmatrix\}", matrix, s, flags=re.S)
    s = re.sub(r"\\t?frac\{([^{}]*)\}\{([^{}]*)\}", lambda m: max(m.group(1), m.group(2), key=len), s)
    s = re.sub(r"[\^_]\{([^{}]*)\}", lambda m: "~" * round(0.7 * len(m.group(1))), s)
    s = re.sub(r"\\(?:text|texttt|operatorname|mathrm|mathcal)\{([^{}]*)\}", r"\1", s)
    s = s.replace(r"\qquad", "~~~~").replace(r"\quad", "~~")
    s = re.sub(r"\\[a-zA-Z]+", "x", s)
    s = re.sub(r"[{}&\\]|\s", "", s)
    return w + 9.3 * len(s) + 8 * len(re.findall(r"[=+]", s))


def cell_px(text):
    """Estimated minimum width of a table cell: its longest unbreakable word plus padding."""
    text = re.sub(r"\$`([^`]*)`\$", lambda m: "x" * round(tex_px(m.group(1)) / 8.3), text)

    def word_px(word):
        if word.startswith("`"):
            return 8.5 * len(word.strip("`")) + 8
        return sum(9.3 if ch.isdigit() or ch in "-.−" else 8.3 for ch in word.replace("**", ""))

    return 26 + max((word_px(w) for w in text.split()), default=0)


def md_table(header, rows, label_cols=1, group=1):
    """Markdown table from cell strings, split into several narrower tables if too wide.
    Data columns are kept together in blocks of `group` (e.g. the two columns of one head)."""
    widths = [max(cell_px(r[c]) for r in [header, *rows]) for c in range(len(header))]
    fixed, data = sum(widths[:label_cols]), list(range(label_cols, len(header)))
    units = [data[i:i + group] for i in range(0, len(data), group)]
    for k in range(1, len(units) + 1):
        size = -(-len(units) // k)
        groups = [sum(units[i:i + size], []) for i in range(0, len(units), size)]
        if all(fixed + sum(widths[c] for c in g) <= TABLE_PX for g in groups):
            break
    out = []
    for g in groups:
        cols = list(range(label_cols)) + g
        lines = ["| " + " | ".join(header[c] for c in cols) + " |",
                 "|" + ":--|" * label_cols + "--:|" * len(g)]
        lines += ["| " + " | ".join(r[c] for c in cols) + " |" for r in rows]
        out.append("\n".join(lines))
    return "\n\n".join(out)


def table(M, rows, cols, d=DECIMALS, group=1):
    M = np.atleast_2d(M)
    return md_table([""] + list(cols), [[f"**{label}**"] + [f(x, d) for x in row] for label, row in zip(rows, M)],
                    group=group)


def split_top(s, seps):
    """Split a LaTeX string at separators that are not nested in braces, \\left..\\right or
    environments; every piece except the first starts with its separator."""
    pieces, depth, start, i = [], 0, 0, 0
    while i < len(s):
        if s.startswith((r"\begin", r"\left"), i):
            depth += 1
        elif s.startswith((r"\end", r"\right"), i):
            depth -= 1
        elif s[i] == "{":
            depth += 1
        elif s[i] == "}":
            depth -= 1
        elif depth == 0 and i > start:
            sep = next((p for p in seps if s.startswith(p, i)), None)
            if sep:
                pieces.append(s[start:i])
                start, i = i, i + len(sep)
                continue
        i += 1
    return pieces + [s[start:]]


def split_lhs(line):
    """(left-hand side, rest) of an aligned line, split at its first top-level "&"."""
    if line.startswith("&"):
        return "", line[1:]
    head = split_top(line, ["&"])
    return (head[0], "".join(head[1:])[1:]) if len(head) > 1 else (None, line)


def wrap_line(line, base=0.0):
    """Break an aligned line that is too wide: after "+"/"-" terms, before "=" and at list commas.
    `base` is the width of the widest left-hand side in the block (the alignment column)."""
    lhs, rest = split_lhs(line)
    if max(base, tex_px(lhs or "")) + tex_px(rest) <= PAGE_PX:
        return line
    head = split_top(line, ["&"])
    if line.startswith("&"):
        lhs, rest = "", line[1:]
    elif len(head) > 1:
        lhs, rest = head[0], "".join(head[1:])[1:]
    else:
        eq = split_top(line, [" = "])
        lhs, rest = (eq[0], "".join(eq[1:]).lstrip()) if len(eq) > 1 else ("", line)
    pieces = split_top(rest, [r",\qquad ", r",\quad ", " + ", " - ", " = "])
    base = max(base, tex_px(lhs))
    out, cur = [], lhs + "&" + pieces[0]
    for p in pieces[1:]:
        if base + tex_px(cur.split("&", 1)[1] if not out else cur) + tex_px(p) > PAGE_PX:
            if p.startswith(","):
                cur, p = cur + ",", "&" + p[1:].replace(r"\qquad", "", 1).replace(r"\quad", "", 1).lstrip()
            elif p.startswith(" = "):
                p = "&" + p.lstrip()
            else:
                p = r"&\quad " + p.lstrip()
            out.append(cur)
            cur = p
        else:
            cur += p
    return " \\\\\n".join(out + [cur])


def math(*lines):
    body = "\n".join(lines)
    if tex_px(body) > PAGE_PX and r"\begin{aligned}" not in body:
        return aligned([body])
    return "```math\n" + body + "\n```"


def aligned(lines):
    base = max(tex_px(split_lhs(l)[0] or "") for l in lines)
    body = " \\\\\n".join(wrap_line(l, base) for l in lines)
    return "```math\n" + "\n".join([r"\begin{aligned}", body, r"\end{aligned}"]) + "\n```"


def dot(a, b, da=DECIMALS, db=DECIMALS):
    return " + ".join(f"{fm(x, da)}\\cdot {fm(y, db)}" for x, y in zip(a, b))


def vec(v, d=DECIMALS):
    return r"\begin{bmatrix}" + " & ".join(f(x, d) for x in v) + r"\end{bmatrix}"


# --------------------------------------------------------------------------
# The document
# --------------------------------------------------------------------------
def image(v, d=DECIMALS):
    """A 4-pixel vector shown as a 2x2 image."""
    return md_table(["", "left", "right"], [["**top**", f(v[0], d), f(v[1], d)],
                                           ["**bottom**", f(v[2], d), f(v[3], d)]])


SUBSCRIPTS = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")


def subscript_labels(md):
    """Write "x_5" as "x₅" in table text (outside inline math), which reads better on paper."""
    def fix(line):
        if not line.startswith("|"):
            return line
        parts = re.split(r"(\$`[^`]*`\$)", line)
        return "".join(p if p.startswith("$`") else re.sub(r"_(\d)", lambda m: m.group(1).translate(SUBSCRIPTS), p)
                       for p in parts)
    return "\n".join(fix(line) for line in md.split("\n"))


def step_name(t):
    return f"t = {t}"


def build(R, stats):
    S = R["S"]
    md = []
    A = md.append
    x = R["x"]

    A("# Diffusion, pen and paper — the forward and reverse process\n")
    A("*A complete numerical walk-through of a denoising diffusion probabilistic model (DDPM) on a "
      "2×2 grey-scale image: adding noise step by step, jumping straight to any step, the "
      "posterior used for training, one training step, and generating a new image from pure "
      "noise.*\n")
    A("> Every number is produced by [`diffusion_pen_and_paper.py`](diffusion_pen_and_paper.py). "
      "Intermediate results are rounded to 4 decimals and the rounded value is used in the next "
      "step, so every entry can be checked with a calculator. The derivations behind every "
      "formula are in [notes.md](notes.md).\n")
    A("## Contents\n")
    A("0. [Setup](#0-setup) · A. [Forward process](#part-a--forward-process) · "
      "B. [The posterior](#part-b--the-posterior-qx_t-1--x_t-x_0) · "
      "C. [One training step](#part-c--one-training-step) · "
      "D. [Reverse process: generating an image](#part-d--reverse-process-generating-an-image) · "
      "[Summary](#summary) · [Exercises](#exercises)\n")

    # ------------------------------------------------------------------ setup
    A("## 0. Setup\n")
    A("### 0.1 The data\n")
    A("Our “images” have 2×2 pixels with values in $`[-1, 1]`$ (−1 = black, +1 = white). The "
      "dataset consists of **checkerboards**: every pixel is the checkerboard value plus a little "
      f"Gaussian noise with standard deviation $`s = {DATA_STD}`$:\n")
    A(math(r"x_0 \sim \mathcal N\big(m,\ s^2 I\big), \qquad m = (1,\ -1,\ -1,\ 1)"))
    A("\nAn image is flattened into a vector of 4 pixels, read left-to-right, top-to-bottom: "
      "$`x = (p_1, p_2, p_3, p_4)`$. The template $`m`$ and the training image $`x_0`$ used below:\n")
    A("Template $`m`$\n")
    A(image(TEMPLATE, 1))
    A("\nTraining image $`x_0`$\n")
    A(image(X0, 1))
    A("")
    A("### 0.2 The noise schedule\n")
    A(f"Real DDPMs use $`T = 1000`$ tiny steps. To keep the arithmetic short we use **$`T = {T}`$ "
      "large steps**, with a schedule chosen so that the $`\\alpha_t`$ are round numbers:\n")
    A(math(r"\alpha_t = 1 - \beta_t, \qquad \bar\alpha_t = \prod_{s=1}^{t}\alpha_s, \qquad "
           r"\text{SNR}(t) = \frac{\bar\alpha_t}{1 - \bar\alpha_t}"))
    A("")
    sched = np.vstack([BETA, ALPHA, S["abar"], S["sqrt_abar"], S["sqrt_1m"], S["snr"]]).T
    A(table(sched, [step_name(t) for t in range(1, T + 1)],
            ["β_t", "α_t", "ᾱ_t", "√ᾱ_t", "√(1−ᾱ_t)", "SNR"]))
    A(f"\nWorked example: $`\\bar\\alpha_3 = 0.9\\cdot 0.8\\cdot 0.6 = {f(S['abar'][2])}`$, "
      f"$`\\sqrt{{\\bar\\alpha_3}} = {f(S['sqrt_abar'][2])}`$, "
      f"$`\\sqrt{{1-\\bar\\alpha_3}} = \\sqrt{{{f(1 - S['abar'][2])}}} = {f(S['sqrt_1m'][2])}`$.\n")
    A("By $`t = 5`$ only $`\\sqrt{\\bar\\alpha_5} = " + f(S["sqrt_abar"][4]) + "`$ of the image "
      "remains: the signal-to-noise ratio has fallen from 9 to " + f(S["snr"][4]) + ".\n")
    A("Further coefficients used later (all derived in the notes):\n")
    coef = np.vstack([S["sqrt_alpha"], S["sqrt_beta"], S["inv_sqrt_alpha"], S["eps_coef"],
                      S["beta_tilde"], S["sigma"]]).T
    A(table(coef, [step_name(t) for t in range(1, T + 1)],
            ["√α_t", "√β_t", "1/√α_t", "β_t/√(1−ᾱ_t)", "β̃_t", "σ_t = √β̃_t"]))
    A("\nwith the posterior variance $`\\tilde\\beta_t = \\dfrac{1-\\bar\\alpha_{t-1}}{1-\\bar\\alpha_t}\\,\\beta_t`$ "
      "(and $`\\bar\\alpha_0 = 1`$, so $`\\tilde\\beta_1 = 0`$).\n")
    A("### 0.3 The random numbers\n")
    A("Wherever the algorithms draw standard-normal noise we use these fixed values (rounded to 2 "
      "decimals):\n")
    noise_rows = [[f"**ε_{t} (forward step {t})**"] + [f(v, 2) for v in FWD_EPS[t - 1]] for t in range(1, T + 1)]
    noise_rows += [["**ε̄ (direct jump, A.3)**"] + [f(v, 2) for v in EPS_BAR],
                   [f"**ε (training, C.2)**"] + [f(v, 2) for v in TRAIN_EPS],
                   ["**x_5 (start of generation)**"] + [f(v, 2) for v in X_T]]
    noise_rows += [[f"**z_{t} (reverse step {t})**"] + [f(v, 2) for v in REV_Z[T - t]] for t in range(T, 1, -1)]
    A(md_table([""] + PIXELS, noise_rows))
    A("")

    # ---------------------------------------------------------------- forward
    A("---\n\n## Part A — Forward process\n")
    A("### A.1 Adding noise one step at a time\n")
    A("Each step shrinks the previous image a little and adds fresh Gaussian noise:\n")
    A(aligned([r"q(x_t \mid x_{t-1}) &= \mathcal N\big(\sqrt{\alpha_t}\,x_{t-1},\ \beta_t I\big)",
               r"\Longleftrightarrow\quad x_t &= \sqrt{\alpha_t}\,x_{t-1} + \sqrt{\beta_t}\,\epsilon_t, "
               r"\qquad \epsilon_t \sim \mathcal N(0, I)"]))
    A("\nWorked example, pixel $`p_1`$ through all five steps:\n")
    A(aligned([rf"x_{t}[p_1] &= {f(S['sqrt_alpha'][t - 1])}\cdot {fm(x[t - 1][0])} + {f(S['sqrt_beta'][t - 1])}\cdot "
               rf"{fm(FWD_EPS[t - 1][0], 2)} = {f(x[t][0])}" for t in range(1, T + 1)]))
    A("\nAll pixels ($`x_0`$ is the training image):\n")
    A(table(x, [f"x_{t}" for t in range(T + 1)], PIXELS))
    A(f"\nThe image fades. In $`x_5`$ the image contributes only $`{f(S['sqrt_abar'][4])}\\,x_0`$, while the "
      f"accumulated noise has standard deviation $`\\sqrt{{1-\\bar\\alpha_5}} = {f(S['sqrt_1m'][4])}`$, so whatever "
      "pattern is left is mostly chance. (With only 5 steps the image is not destroyed completely; "
      "real DDPMs go much further, e.g. $`\\bar\\alpha_{1000} \\approx 4\\cdot10^{-5}`$ for the standard "
      "linear schedule.) As a 2×2 image:\n")
    A(image(x[T]))
    A("")
    A("### A.2 Why $`\\sqrt{\\alpha_t}`$? Variance is preserved\n")
    A("If the pixels of $`x_{t-1}`$ have variance 1, then, because $`x_{t-1}`$ and $`\\epsilon_t`$ "
      "are independent,\n")
    A(math(r"\operatorname{Var}(x_t) = \alpha_t \operatorname{Var}(x_{t-1}) + \beta_t \operatorname{Var}(\epsilon_t) "
           r"= \alpha_t + \beta_t = 1."))
    A("\nE.g. at $`t = 3`$: $`0.6\\cdot 1 + 0.4\\cdot 1 = 1`$. The process never blows up or "
      "shrinks to zero: it slowly swaps signal for noise. The mean, in contrast, decays: "
      "$`\\mathbb E[x_t] = \\sqrt{\\bar\\alpha_t}\\,\\mathbb E[x_0]`$.\n")
    A("### A.3 Jumping straight to step 3\n")
    A("The notes show that the composition of $`t`$ steps is again a single Gaussian:\n")
    A(aligned([r"q(x_t \mid x_0) &= \mathcal N\big(\sqrt{\bar\alpha_t}\,x_0,\ (1 - \bar\alpha_t) I\big)",
               r"\Longleftrightarrow\quad x_t &= \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1 - \bar\alpha_t}\,\bar\epsilon"]))
    A("\n**Check the coefficients for $`t = 3`$.** Unrolling three steps gives")
    A(math(r"x_3 = \sqrt{\alpha_3\alpha_2\alpha_1}\,x_0 + \sqrt{\alpha_3\alpha_2}\sqrt{\beta_1}\,\epsilon_1 "
           r"+ \sqrt{\alpha_3}\sqrt{\beta_2}\,\epsilon_2 + \sqrt{\beta_3}\,\epsilon_3 ."))
    A("\nThe three noise terms are independent Gaussians, so their variances add:\n")
    a1, a2, a3 = ALPHA[:3]
    b1, b2, b3 = BETA[:3]
    A(aligned([rf"\text{{signal coefficient}} &= \sqrt{{{a3:g}\cdot {a2:g}\cdot {a1:g}}} = \sqrt{{{a1 * a2 * a3:g}}} = {f(S['sqrt_abar'][2])}",
               rf"\text{{noise variance}} &= {a3:g}\cdot {a2:g}\cdot {b1:g} + {a3:g}\cdot {b2:g} + {b3:g} "
               rf"= {a3 * a2 * b1:g} + {a3 * b2:g} + {b3:g} = {a3 * a2 * b1 + a3 * b2 + b3:g}",
               rf"&= 1 - \bar\alpha_3 = 1 - {f(S['abar'][2])} \;\checkmark"]))
    A(f"\nSo instead of three steps we can draw **one** noise vector $`\\bar\\epsilon`$ and jump. "
      f"With $`\\bar\\epsilon`$ from the table in 0.3, pixel $`p_1`$:\n")
    A(aligned([rf"x_3[p_1] &= {f(S['sqrt_abar'][2])}\cdot {fm(X0[0], 2)} + {f(S['sqrt_1m'][2])}\cdot {fm(EPS_BAR[0], 2)} "
               rf"= {f(R['x3_direct'][0])}"]))
    A("\n" + table(np.vstack([R["x3_direct"], x[3]]), ["x_3 (direct jump)", "x_3 (three steps, A.1)"], PIXELS))
    A("\nThe two results differ because they used different random numbers, but both are samples "
      "from the **same** distribution $`\\mathcal N(0.6573\\,x_0,\\ 0.568\\,I)`$. This shortcut is what "
      "makes training cheap: any $`x_t`$ can be produced from $`x_0`$ in one line.\n")
    A("### A.4 The single noise equivalent to the three steps\n")
    A("Conversely, the result of the three-step path can be written in the one-jump form; the "
      "noise that would have produced it is\n")
    A(math(r"\epsilon = \frac{x_3 - \sqrt{\bar\alpha_3}\,x_0}{\sqrt{1 - \bar\alpha_3}}"))
    A(f"\nPixel $`p_1`$: $`({fm(x[3][0])} - {f(S['sqrt_abar'][2])}\\cdot {fm(X0[0], 2)}) / {f(S['sqrt_1m'][2])} "
      f"= {f(R['eps_eff'][0])}`$.\n")
    A(table(R["eps_eff"], ["ε (equivalent noise)"], PIXELS))
    A("\nThis is exactly the quantity the network will learn to predict (Part C).\n")

    # -------------------------------------------------------------- posterior
    A("---\n\n## Part B — The posterior $`q(x_{t-1} \\mid x_t, x_0)`$\n")
    A("Going *backwards* one step is hard in general, but if we also know $`x_0`$ the reverse "
      "step is a Gaussian with closed-form mean and variance (derived in the notes by "
      "completing the square):\n")
    A(aligned([r"q(x_{t-1} \mid x_t, x_0) &= \mathcal N\big(\tilde\mu_t,\ \tilde\beta_t I\big)",
               r"\tilde\mu_t &= \underbrace{\frac{\sqrt{\bar\alpha_{t-1}}\,\beta_t}{1-\bar\alpha_t}}_{c_0}\,x_0 "
               r"+ \underbrace{\frac{\sqrt{\alpha_t}\,(1-\bar\alpha_{t-1})}{1-\bar\alpha_t}}_{c_t}\,x_t"]))
    A("\n### B.1 Coefficients for $`t = 3`$\n")
    A(aligned([rf"c_0 &= \frac{{{f(S['sqrt_abar'][1])}\cdot {BETA[2]:g}}}{{1 - {f(S['abar'][2])}}} = {f(S['c0'][2])}",
               rf"c_3 &= \frac{{{f(S['sqrt_alpha'][2])}\cdot (1 - {f(S['abar'][1])})}}{{1 - {f(S['abar'][2])}}} = {f(S['ct'][2])}",
               rf"\tilde\beta_3 &= \frac{{1 - {f(S['abar'][1])}}}{{1 - {f(S['abar'][2])}}}\cdot {BETA[2]:g} = {f(S['beta_tilde'][2])}"]))
    A("\nAll five steps:\n")
    A(table(np.vstack([S["c0"], S["ct"], S["beta_tilde"]]).T, [step_name(t) for t in range(1, T + 1)],
            ["c_0", "c_t", "β̃_t"]))
    A("\n### B.2 The posterior mean for our image\n")
    A(f"Using $`x_0`$ and the $`x_3`$ from A.1, pixel $`p_1`$:\n")
    A(aligned([rf"\tilde\mu_3[p_1] &= {f(S['c0'][2])}\cdot {fm(X0[0], 2)} + {f(S['ct'][2])}\cdot {fm(x[3][0])} "
               rf"= {f(R['mu_tilde'][0])}"]))
    A("\n" + table(R["mu_tilde"], ["μ̃_3"], PIXELS))
    A(f"\nSo, knowing $`x_0`$, the previous image $`x_2`$ is distributed as "
      f"$`\\mathcal N(\\tilde\\mu_3,\\ {f(S['beta_tilde'][2])}\\,I)`$. Compare with the actual $`x_2`$ "
      f"from A.1: $`({', '.join(f(v) for v in x[2])})`$. Every pixel lies within "
      f"{np.ceil(np.abs(x[2] - R['mu_tilde']).max() / S['sigma'][2] * 2) / 2:g} standard deviations "
      f"($`\\sqrt{{{f(S['beta_tilde'][2])}}} = {f(S['sigma'][2])}`$) of the posterior mean — a perfectly "
      "ordinary draw from it.\n")
    A("### B.3 The same mean written with the noise\n")
    A("Substituting $`x_0 = (x_t - \\sqrt{1-\\bar\\alpha_t}\\,\\epsilon)/\\sqrt{\\bar\\alpha_t}`$ gives the "
      "form used for training and sampling:\n")
    A(math(r"\tilde\mu_t = \frac{1}{\sqrt{\alpha_t}}\left(x_t - \frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\,\epsilon\right)"))
    A(f"\nWith the equivalent noise $`\\epsilon`$ from A.4, pixel $`p_1`$:\n")
    A(aligned([rf"x_3 - {f(S['eps_coef'][2])}\,\epsilon &= {fm(x[3][0])} - {f(S['eps_coef'][2])}\cdot {fm(R['eps_eff'][0])} "
               rf"= {f(R['post_inner'][0])}",
               rf"\tilde\mu_3[p_1] &= {f(S['inv_sqrt_alpha'][2])}\cdot {fm(R['post_inner'][0])} = {f(R['mu_tilde_eps'][0])}"]))
    A("\n" + table(np.vstack([R["mu_tilde"], R["mu_tilde_eps"]]), ["μ̃_3 from (x_0, x_3)", "μ̃_3 from (x_3, ε)"], PIXELS))
    diff = np.abs(R["mu_tilde"] - R["mu_tilde_eps"]).max()
    A(f"\nThe two forms agree (largest difference {f(diff)}, from rounding). The second form "
      "shows the key idea of DDPM: **if a network can predict the noise $`\\epsilon`$ in $`x_t`$, it "
      "can compute the mean of the reverse step.**\n")

    # --------------------------------------------------------------- training
    i = TRAIN_T - 1
    A("---\n\n## Part C — One training step\n")
    A("Training picks an image $`x_0`$, a step $`t`$ and a noise $`\\epsilon`$, builds "
      "$`x_t = \\sqrt{\\bar\\alpha_t}\\,x_0 + \\sqrt{1-\\bar\\alpha_t}\\,\\epsilon`$ in one jump and asks the "
      "network $`\\epsilon_\\theta(x_t, t)`$ to recover $`\\epsilon`$:\n")
    A(math(r"L_{\text{simple}} = \big\lVert \epsilon - \epsilon_\theta(x_t, t)\big\rVert^2 "
           r"\quad(\text{here averaged over the 4 pixels})"))
    A("\n### C.1 The best possible noise predictor\n")
    A("We cannot train a neural network by hand, but for our toy data the **perfectly trained** "
      "network can be written down. Squared error is minimised by the conditional mean, so the "
      "ideal output is $`\\epsilon^*(x_t, t) = \\mathbb E[\\epsilon \\mid x_t]`$. For one pixel, "
      "$`x_t = \\sqrt{\\bar\\alpha_t}\\,x_0 + \\sqrt{1-\\bar\\alpha_t}\\,\\epsilon`$ with "
      "$`x_0 \\sim \\mathcal N(m, s^2)`$ and $`\\epsilon \\sim \\mathcal N(0, 1)`$ independent, so "
      "$`(\\epsilon, x_t)`$ is jointly Gaussian with\n")
    A(aligned([r"\mathbb E[x_t] &= \sqrt{\bar\alpha_t}\,m",
               r"\operatorname{Var}(x_t) &= \bar\alpha_t s^2 + (1 - \bar\alpha_t)",
               r"\operatorname{Cov}(\epsilon, x_t) &= \sqrt{1-\bar\alpha_t}\,\operatorname{Var}(\epsilon) = \sqrt{1-\bar\alpha_t}"]))
    A("\nThe conditional mean of one Gaussian given another is a straight line through the means "
      "with slope Cov/Var:\n")
    A(math(r"\epsilon^*(x_t, t) = k_t\,\big(x_t - \sqrt{\bar\alpha_t}\,m\big), \qquad "
           r"k_t = \frac{\sqrt{1-\bar\alpha_t}}{\bar\alpha_t s^2 + 1 - \bar\alpha_t}"))
    A("")
    A(table(S["k"], ["k_t"], [step_name(t) for t in range(1, T + 1)]))
    A(f"\nWorked example: $`k_4 = {f(S['sqrt_1m'][3])} / ({f(S['abar'][3])}\\cdot 0.01 + 1 - {f(S['abar'][3])}) "
      f"= {f(S['k'][3])}`$. A real network has to *learn* this function from data; everything below "
      "uses $`\\epsilon^*`$ in its place.\n")
    A(f"### C.2 A training example at $`t = {TRAIN_T}`$\n")
    A(f"Pixel $`p_1`$, with the training noise from the table in 0.3:\n")
    A(aligned([rf"x_{TRAIN_T}[p_1] &= {f(S['sqrt_abar'][i])}\cdot {fm(X0[0], 2)} + {f(S['sqrt_1m'][i])}\cdot {fm(TRAIN_EPS[0], 2)} "
               rf"= {f(R['train_xt'][0])}",
               rf"x_{TRAIN_T}[p_1] - \sqrt{{\bar\alpha_{TRAIN_T}}}\,m_1 &= {fm(R['train_xt'][0])} - {f(S['sqrt_abar'][i])}\cdot {fm(TEMPLATE[0], 0)} "
               rf"= {f(R['train_centred'][0])}",
               rf"\epsilon^*[p_1] &= {f(S['k'][i])}\cdot {fm(R['train_centred'][0])} = {f(R['train_hat'][0])}",
               rf"(\epsilon - \epsilon^*)^2[p_1] &= ({fm(TRAIN_EPS[0], 2)} - {fm(R['train_hat'][0])})^2 = {f(R['train_sq'][0])}"]))
    A("\nAll pixels:\n")
    A(table(np.vstack([TRAIN_EPS, R["train_xt"], R["train_hat"], R["train_sq"]]),
            ["ε (true noise)", f"x_{TRAIN_T}", "ε* (ideal prediction)", "(ε − ε*)²"], PIXELS))
    A(f"\nLoss of the ideal model: $`\\tfrac14({' + '.join(f(v) for v in R['train_sq'])}) = {f(R['train_loss'])}`$. "
      f"For comparison, an untrained model that always outputs 0 has loss "
      f"$`\\tfrac14({' + '.join(f(v) for v in R['train_sq0'])}) = {f(R['train_loss0'])}`$.\n")
    A("Notice that even the *ideal* model does not reach zero loss: $`x_t`$ mixes image and noise, "
      "and the part of the noise that looks like plausible image variation cannot be told apart "
      "from it. Gradient descent on many such examples (random $`x_0`$, $`t`$, $`\\epsilon`$) "
      "drives a network towards $`\\epsilon^*`$.\n")

    # ---------------------------------------------------------------- reverse
    A("---\n\n## Part D — Reverse process: generating an image\n")
    A("Generation starts from pure noise $`x_5 \\sim \\mathcal N(0, I)`$ and applies the learned "
      "reverse step five times (DDPM sampling, with $`\\sigma_t^2 = \\tilde\\beta_t`$):\n")
    A(aligned([r"\hat\epsilon &= \epsilon^*(x_t, t) = k_t\,(x_t - \sqrt{\bar\alpha_t}\,m)",
               r"\mu_\theta(x_t, t) &= \frac{1}{\sqrt{\alpha_t}}\left(x_t - \frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\,\hat\epsilon\right)",
               r"x_{t-1} &= \mu_\theta(x_t, t) + \sigma_t z_t, \qquad z_t \sim \mathcal N(0, I)"]))
    A("\nNo noise is added in the last step ($`\\sigma_1 = 0`$). Along the way we also show the "
      "model's current guess of the clean image,")
    A(math(r"\hat x_0 = \frac{x_t - \sqrt{1-\bar\alpha_t}\,\hat\epsilon}{\sqrt{\bar\alpha_t}},"))
    A("\nwhich is not needed for sampling but shows the picture emerging.\n")
    for st in R["rev"]:
        t = st["t"]
        i = t - 1
        A(f"### D.{T - t + 1} Step $`t = {t} \\to {t - 1}`$\n")
        lines = [
            rf"x_{t}[p_1] - {f(S['sqrt_abar'][i])}\cdot {fm(TEMPLATE[0], 0)} &= {f(st['centred'][0])}",
            rf"\hat\epsilon[p_1] &= {f(S['k'][i])}\cdot {fm(st['centred'][0])} = {f(st['eps_hat'][0])}",
            rf"\hat x_0[p_1] &= \frac{{{fm(st['x'][0])} - {f(S['sqrt_1m'][i])}\cdot {fm(st['eps_hat'][0])}}}{{{f(S['sqrt_abar'][i])}}} "
            rf"= {f(st['x0_hat'][0])}",
            rf"x_{t} - {f(S['eps_coef'][i])}\,\hat\epsilon &= {fm(st['x'][0])} - {f(S['eps_coef'][i])}\cdot {fm(st['eps_hat'][0])} "
            rf"= {f(st['inner'][0])}",
            rf"\mu[p_1] &= {f(S['inv_sqrt_alpha'][i])}\cdot {fm(st['inner'][0])} = {f(st['mu'][0])}",
        ]
        if t > 1:
            lines.append(rf"x_{t - 1}[p_1] &= {fm(st['mu'][0])} + {f(S['sigma'][i])}\cdot {fm(st['z'][0], 2)} = {f(st['x_new'][0])}")
        else:
            lines.append(rf"x_0[p_1] &= \mu[p_1] = {f(st['x_new'][0])} \qquad (\sigma_1 = 0)")
        A(f"Pixel $`p_1`$ (starting value $`x_{t}[p_1] = {f(st['x'][0])}`$):\n")
        A(aligned(lines))
        A("\nAll pixels:\n")
        rows = [st["x"], st["eps_hat"], st["x0_hat"], st["mu"]]
        names = [f"x_{t}", "ε̂", "x̂_0 (current guess)", "μ"]
        if t > 1:
            rows += [st["z"], st["noise"]]
            names += [f"z_{t}", f"σ_{t} z_{t}"]
        rows.append(st["x_new"])
        names.append(f"x_{t - 1}")
        A(table(np.vstack(rows), names, PIXELS))
        A("")
    final = R["rev"][-1]["x_new"]
    A(f"### D.{T + 1} The generated image\n")
    A("Trajectory of the sample and of the model's guess $`\\hat x_0`$:\n")
    A(table(np.vstack([st["x"] for st in R["rev"]] + [final]),
            [f"x_{t}" for t in range(T, -1, -1)], PIXELS))
    A("")
    A(table(np.vstack([st["x0_hat"] for st in R["rev"]]), [f"x̂_0 at t = {t}" for t in range(T, 0, -1)], PIXELS))
    A("\nThe generated image $`x_0`$:\n")
    A(image(final))
    A(f"\nStarting from noise with sign pattern $`({', '.join('+' if v > 0 else '−' for v in X_T)})`$, "
      "the reverse process produced a new checkerboard, close to the template "
      "$`(1, -1, -1, 1)`$ but not identical to the training image — a **new sample** from the "
      "data distribution. The guess $`\\hat x_0`$ already shows the checkerboard after the first "
      "reverse step; later steps refine it.\n")
    A(f"### D.{T + 2} How good is a 5-step sampler?\n")
    A("Running the same procedure (in full precision) for 20 000 different noise draws and "
      "measuring the generated pixels:\n")
    rows = [["**data distribution**", "±1", f"{DATA_STD:.3f}"]]
    for label, (mean, std) in stats.items():
        rows.append([f"**{label}**", f"{np.mean(np.abs(mean)):.3f}", f"{np.mean(std):.3f}"])
    A(md_table(["", "mean of |pixel|", "std of pixels"], rows))
    A("\nWith the exact denoiser the 5-step sampler puts the pixels in the right place, but the "
      "samples **vary too little**: the large reverse steps cannot represent the true reverse "
      "distribution, which is only close to Gaussian when each step is small. With 1000 small "
      "steps the generated spread matches the data. This is why DDPMs use many steps — and why "
      "later work (e.g. DDIM) focused on sampling well with fewer.\n")

    # ---------------------------------------------------------------- summary
    A("---\n\n## Summary\n")
    A("| Quantity | Formula | Where |\n|:--|:--|:--|\n"
      "| One forward step | $`x_t = \\sqrt{\\alpha_t}\\,x_{t-1} + \\sqrt{\\beta_t}\\,\\epsilon_t`$ | A.1 |\n"
      "| Jump to step $`t`$ | $`x_t = \\sqrt{\\bar\\alpha_t}\\,x_0 + \\sqrt{1-\\bar\\alpha_t}\\,\\epsilon`$ | A.3 |\n"
      "| Posterior mean | $`\\tilde\\mu_t = c_0 x_0 + c_t x_t`$ | B.2 |\n"
      "| Posterior mean via noise | $`\\frac{1}{\\sqrt{\\alpha_t}}(x_t - \\frac{\\beta_t}{\\sqrt{1-\\bar\\alpha_t}}\\epsilon)`$ | B.3 |\n"
      "| Training loss | $`\\lVert\\epsilon - \\epsilon_\\theta(x_t, t)\\rVert^2`$ | C.2 |\n"
      "| Reverse step | $`x_{t-1} = \\mu_\\theta(x_t, t) + \\sigma_t z`$ | D |\n"
      "| Guess of the clean image | $`\\hat x_0 = (x_t - \\sqrt{1-\\bar\\alpha_t}\\,\\hat\\epsilon)/\\sqrt{\\bar\\alpha_t}`$ | D |\n")
    A("## Exercises\n")
    A("1. Verify pixels $`p_2`$–$`p_4`$ of $`x_3`$ in A.1 by hand.\n"
      "2. Show that $`\\bar\\alpha_5 = " + f(S["abar"][4]) + "`$ and compute $`\\text{SNR}(5)`$. How many "
      "steps of $`\\beta = 0.02`$ would be needed to reach the same $`\\bar\\alpha`$?\n"
      "3. Repeat the coefficient check of A.3 for $`t = 2`$.\n"
      "4. Compute $`\\tilde\\mu_2`$ for pixel $`p_1`$ from $`x_0`$ and $`x_2`$ of A.1, in both forms of "
      "Part B.\n"
      "5. Why does $`k_t`$ (C.1) approach $`1/\\sqrt{1-\\bar\\alpha_t}`$ as $`s \\to 0`$? What does "
      "$`\\epsilon^*`$ become, and what does that say about a dataset with a single image?\n"
      "6. Redo step D.1 with $`\\hat\\epsilon = 0`$ (an untrained model). Where does the sample go?\n"
      "7. Redo the last two reverse steps deterministically ($`z = 0`$). How does the result differ?\n")
    return subscript_labels("\n".join(md)) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true",
                        help="compare the rounded hand calculation with full precision")
    args = parser.parse_args()

    R = run(make_rounder(full_precision=False))
    stats = {
        "T = 5, σ² = β̃ (this document)": sampler_statistics(ALPHA, "beta_tilde"),
        "T = 5, σ² = β": sampler_statistics(ALPHA, "beta"),
        "T = 1000, linear β from 10⁻⁴ to 0.02": sampler_statistics(1 - np.linspace(1e-4, 0.02, 1000), "beta_tilde"),
    }
    out = Path(__file__).with_name("pen-and-paper.md")
    out.write_text(build(R, stats), encoding="utf-8")
    print(f"wrote {out}")

    if args.check:
        F = run(make_rounder(full_precision=True))
        hand, full = R["rev"][-1]["x_new"], F["rev"][-1]["x_new"]
        print("generated x_0, hand:", hand, "\n                full:", full.round(6))
        print("max |difference| =", np.abs(hand - full).max())
        for label, (mean, std) in stats.items():
            print(f"{label}: mean {mean.round(3)}, std {std.round(3)}")


if __name__ == "__main__":
    main()
