#!/usr/bin/env python3
"""Generate hand-checkable autoencoder and VAE numerical examples.

Run `python3 latent_models_pen_and_paper.py` to regenerate the two Markdown
documents, or add `--check` to compare rounded arithmetic with full precision.
Only numpy is required.
"""

import argparse
from pathlib import Path

import numpy as np

DECIMALS = 4
LEARNING_RATE = 0.1


def rounder(full_precision):
    if full_precision:
        return lambda x: np.asarray(x, dtype=float)
    return lambda x: np.round(np.asarray(x, dtype=float), DECIMALS) + 0.0


def fmt(value):
    return f"{float(value):.{DECIMALS}f}"


def vec(values):
    values = np.asarray(values, dtype=float).reshape(-1)
    return r"\begin{bmatrix}" + " & ".join(fmt(x) for x in values) + r"\end{bmatrix}"


def mat(values):
    values = np.atleast_2d(np.asarray(values, dtype=float))
    rows = [ " & ".join(fmt(x) for x in row) for row in values ]
    return r"\begin{bmatrix}" + r" \\ ".join(rows) + r"\end{bmatrix}"


def aligned(*lines):
    return "```math\n\\begin{aligned}\n" + " \\\\\n".join(lines) + "\n\\end{aligned}\n```"


def sigmoid(x, rnd):
    return rnd(1.0 / (1.0 + np.exp(-x)))


def autoencoder_forward(params, rnd):
    x = np.array([1.0, 0.0])
    u_enc = rnd(x @ params["w_enc"] + params["b_enc"])
    z = rnd(np.maximum(0.0, u_enc))
    u_dec = rnd(z @ params["w_dec"] + params["b_dec"])
    x_hat = sigmoid(u_dec, rnd)
    terms = rnd(-x * np.log(x_hat) - (1.0 - x) * np.log(1.0 - x_hat))
    loss = rnd(terms.sum())
    return {
        "x": x,
        "u_enc": u_enc,
        "z": z,
        "u_dec": u_dec,
        "x_hat": x_hat,
        "terms": terms,
        "loss": loss,
    }


def autoencoder_step(full_precision=False):
    rnd = rounder(full_precision)
    params = {
        "w_enc": np.array([[0.5], [-0.5]]),
        "b_enc": np.array([0.0]),
        "w_dec": np.array([[0.4, -0.4]]),
        "b_dec": np.array([0.0, 0.0]),
    }
    forward = autoencoder_forward(params, rnd)
    delta_dec = rnd(forward["x_hat"] - forward["x"])
    grad_w_dec = rnd(np.outer(forward["z"], delta_dec))
    grad_b_dec = delta_dec
    delta_z = rnd(delta_dec @ params["w_dec"].T)
    delta_enc = rnd(delta_z * (forward["u_enc"] > 0.0))
    grad_w_enc = rnd(np.outer(forward["x"], delta_enc))
    grad_b_enc = delta_enc

    updated = {
        "w_enc": rnd(params["w_enc"] - LEARNING_RATE * grad_w_enc),
        "b_enc": rnd(params["b_enc"] - LEARNING_RATE * grad_b_enc),
        "w_dec": rnd(params["w_dec"] - LEARNING_RATE * grad_w_dec),
        "b_dec": rnd(params["b_dec"] - LEARNING_RATE * grad_b_dec),
    }
    after = autoencoder_forward(updated, rnd)
    return {
        "params": params,
        "forward": forward,
        "delta_dec": delta_dec,
        "grad_w_dec": grad_w_dec,
        "grad_b_dec": grad_b_dec,
        "delta_z": delta_z,
        "delta_enc": delta_enc,
        "grad_w_enc": grad_w_enc,
        "grad_b_enc": grad_b_enc,
        "updated": updated,
        "after": after,
    }


def vae_forward(params, rnd, epsilon=0.5):
    x = 1.0
    mu = rnd(params["w_mu"] * x + params["b_mu"])
    logvar = rnd(params["w_logvar"] * x + params["b_logvar"])
    variance = rnd(np.exp(logvar))
    sigma = rnd(np.exp(0.5 * logvar))
    z = rnd(mu + sigma * epsilon)
    logit = rnd(params["w_dec"] * z + params["b_dec"])
    probability = sigmoid(logit, rnd)
    nll = rnd(-x * np.log(probability) - (1.0 - x) * np.log(1.0 - probability))
    kl = rnd(0.5 * (mu**2 + variance - 1.0 - logvar))
    loss = rnd(nll + kl)
    return {
        "x": x,
        "mu": mu,
        "logvar": logvar,
        "variance": variance,
        "sigma": sigma,
        "epsilon": epsilon,
        "z": z,
        "logit": logit,
        "probability": probability,
        "nll": nll,
        "kl": kl,
        "loss": loss,
    }


def vae_step(full_precision=False):
    rnd = rounder(full_precision)
    params = {
        "w_mu": 0.5,
        "b_mu": 0.0,
        "w_logvar": 0.0,
        "b_logvar": 0.0,
        "w_dec": 1.0,
        "b_dec": -0.5,
    }
    forward = vae_forward(params, rnd)

    # Bernoulli NLL has derivative p - x with respect to the decoder logit.
    delta_logit = rnd(forward["probability"] - forward["x"])
    grad_w_dec = rnd(delta_logit * forward["z"])
    grad_b_dec = delta_logit
    delta_z = rnd(delta_logit * params["w_dec"])

    # Reparameterization and analytic standard-normal KL derivatives.
    dkl_dmu = rnd(forward["mu"])
    dkl_dlogvar = rnd(0.5 * (forward["variance"] - 1.0))
    dz_dlogvar = rnd(0.5 * forward["sigma"] * forward["epsilon"])
    grad_mu = rnd(delta_z + dkl_dmu)
    grad_logvar = rnd(delta_z * dz_dlogvar + dkl_dlogvar)

    grads = {
        "w_mu": rnd(grad_mu * forward["x"]),
        "b_mu": grad_mu,
        "w_logvar": rnd(grad_logvar * forward["x"]),
        "b_logvar": grad_logvar,
        "w_dec": grad_w_dec,
        "b_dec": grad_b_dec,
    }
    updated = {
        name: rnd(value - LEARNING_RATE * grads[name])
        for name, value in params.items()
    }
    after = vae_forward(updated, rnd)

    # A separate generation pass: sample z from the prior, then a Bernoulli.
    prior_z = 0.5
    generation_logit = rnd(updated["w_dec"] * prior_z + updated["b_dec"])
    generation_probability = sigmoid(generation_logit, rnd)
    uniform_draw = 0.3
    generated_x = float(uniform_draw < generation_probability)
    return {
        "params": params,
        "forward": forward,
        "delta_logit": delta_logit,
        "grad_w_dec": grad_w_dec,
        "grad_b_dec": grad_b_dec,
        "delta_z": delta_z,
        "dz_dlogvar": dz_dlogvar,
        "dkl_dmu": dkl_dmu,
        "dkl_dlogvar": dkl_dlogvar,
        "grad_mu": grad_mu,
        "grad_logvar": grad_logvar,
        "grads": grads,
        "updated": updated,
        "after": after,
        "prior_z": prior_z,
        "generation_logit": generation_logit,
        "generation_probability": generation_probability,
        "uniform_draw": uniform_draw,
        "generated_x": generated_x,
    }


def build_autoencoder(s):
    p, f, a = s["params"], s["forward"], s["after"]
    md = [
        "# Autoencoder, pen and paper",
        "",
        "*A complete tiny example: encode a two-value input, reconstruct it, "
        "calculate binary cross-entropy, back-propagate one gradient step, and "
        "recompute the reconstruction.*",
        "",
        "> Every numerical result is generated by "
        "[`latent_models_pen_and_paper.py`](latent_models_pen_and_paper.py). "
        "Intermediate values are rounded to four decimals and the rounded "
        "value is used next. Run the script with `--check` to compare against "
        "full precision.",
        "",
        "## 1. Model and data",
        "",
        "We use a single input example $x=[1,0]$, a one-value bottleneck, "
        "ReLU in the encoder, and a sigmoid output for two binary features. "
        "The encoder and decoder weights are deliberately small, hand-chosen "
        "values; they are not trained weights from a paper.",
        "",
        "```math",
        r"\begin{aligned}",
        rf"W_e &= {mat(p['w_enc'])},",
        rf"b_e &= {vec(p['b_enc'])},",
        rf"W_d &= {mat(p['w_dec'])},",
        rf"b_d &= {vec(p['b_dec'])}.",
        r"\end{aligned}",
        "```",
        "",
        "The row-vector convention is $u_e=xW_e+b_e$ and "
        "$u_d=zW_d+b_d$. Reconstruction uses the summed binary "
        "cross-entropy:",
        "",
        "```math",
        r"\mathcal L_{\mathrm{rec}}",
        r"= -\sum_j \left[x_j\log\hat{x}_j",
        r" + (1-x_j)\log(1-\hat{x}_j)\right].",
        "```",
        "",
        "## 2. Encoder forward pass",
        "",
        "First multiply the input by the encoder weights and add the bias:",
        "",
        aligned(
            rf"u_e &= xW_e+b_e",
            rf"&= (1.0000)(0.5000)+(0.0000)(-0.5000)+0.0000",
            rf"&= {vec(f['u_enc'])}.",
        ),
        "",
        "Apply ReLU coordinate by coordinate:",
        "",
        aligned(
            r"z &= \operatorname{ReLU}(u_e)",
            rf"&= \max(0,{vec(f['u_enc'])})",
            rf"&= {vec(f['z'])}.",
        ),
        "",
        "The single latent value is the compressed representation for this "
        "example.",
        "",
        "## 3. Decoder and reconstruction",
        "",
        "Map the latent value back to two logits:",
        "",
        aligned(
            rf"u_{{d,0}} &= z(0.4000)+0.0000",
            rf"&= (0.5000)(0.4000)+0.0000={fmt(f['u_dec'][0])},",
            rf"u_{{d,1}} &= z(-0.4000)+0.0000",
            rf"&= (0.5000)(-0.4000)+0.0000={fmt(f['u_dec'][1])}.",
        ),
        "",
        "Apply the sigmoid independently to each logit:",
        "",
        aligned(
            r"\hat{x}_j &= \sigma(u_{d,j})=\frac{1}{1+e^{-u_{d,j}}}",
            rf"\hat{{x}} &= {vec(f['x_hat'])}.",
        ),
        "",
        "These values are probabilities for input features 1. The target "
        "vector was $x=[1,0]$.",
        "",
        "## 4. Reconstruction loss",
        "",
        "Compute one binary cross-entropy term for each feature. Feature 0 "
        "has target 1; feature 1 has target 0:",
        "",
        aligned(
            rf"\ell_0 &= -\log({fmt(f['x_hat'][0])})"
            rf" = {fmt(f['terms'][0])}",
            rf"\ell_1 &= -\log(1-{fmt(f['x_hat'][1])})"
            rf" = {fmt(f['terms'][1])}",
            rf"\mathcal L_{{\mathrm{{rec}}}} &= \ell_0+\ell_1"
            rf" = {fmt(f['loss'])}.",
        ),
        "",
        "This is a sum over the two features, not their mean.",
        "",
        "## 5. Back-propagate one step",
        "",
        "For sigmoid outputs with binary cross-entropy, the derivative with "
        "respect to each decoder logit simplifies to $\\hat{x}-x$:",
        "",
        aligned(
            r"\delta_d &= \frac{\partial\mathcal L}{\partial u_d}"
            r"=\hat{x}-x",
            rf"&= {vec(f['x_hat'])}-{vec(f['x'])}",
            rf"&= {vec(s['delta_dec'])}.",
        ),
        "",
        "The decoder weight and bias gradients are:",
        "",
        aligned(
            r"\nabla_{W_d}\mathcal L &= z^\top\delta_d",
            rf"&= {mat(s['grad_w_dec'])},",
            r"\nabla_{b_d}\mathcal L &= \delta_d",
            rf"&= {vec(s['grad_b_dec'])}.",
        ),
        "",
        "Pass the gradient back through the decoder and then through ReLU. "
        "Since $u_e=0.5000>0$, the ReLU derivative is 1:",
        "",
        aligned(
            r"\delta_z &= \delta_d W_d^\top",
            rf"&= {vec(s['delta_z'])},",
            r"\delta_e &= \delta_z\odot\mathbf{1}[u_e>0]",
            rf"&= {vec(s['delta_enc'])}.",
        ),
        "",
        "The encoder gradients are:",
        "",
        aligned(
            r"\nabla_{W_e}\mathcal L &= x^\top\delta_e",
            rf"&= {mat(s['grad_w_enc'])},",
            r"\nabla_{b_e}\mathcal L &= \delta_e",
            rf"&= {vec(s['grad_b_enc'])}.",
        ),
        "",
        "With learning rate $\\eta=0.1$, update every parameter using "
        "$W\\leftarrow W-\\eta\\nabla_W\\mathcal L$ and "
        "$b\\leftarrow b-\\eta\\nabla_b\\mathcal L$:",
        "",
        aligned(
            rf"W_e' &= {mat(s['updated']['w_enc'])},",
            rf"b_e' &= {vec(s['updated']['b_enc'])},",
            rf"W_d' &= {mat(s['updated']['w_dec'])},",
            rf"b_d' &= {vec(s['updated']['b_dec'])}.",
        ),
        "",
        "## 6. Recompute after the update",
        "",
        "Use the updated encoder on the same input:",
        "",
        aligned(
            rf"u_e' &= xW_e'+b_e'={vec(a['u_enc'])},",
            rf"z' &= \operatorname{{ReLU}}(u_e')={vec(a['z'])}.",
        ),
        "",
        "Decode again and calculate the new loss:",
        "",
        aligned(
            rf"u_d' &= z'W_d'+b_d'={vec(a['u_dec'])},",
            rf"\hat{{x}}' &= \sigma(u_d')={vec(a['x_hat'])},",
            rf"\mathcal L_{{\mathrm{{rec}}}}' &= {fmt(a['loss'])}.",
        ),
        "",
        f"The loss fell from {fmt(f['loss'])} to {fmt(a['loss'])} for this "
        "single example and this one gradient step. That does not establish "
        "that training will always decrease the loss on every example.",
        "",
        "## 7. What this example does and does not show",
        "",
        "The example follows the full path from input through bottleneck, "
        "reconstruction, loss, gradients, and parameter update. It does not "
        "show a probability model for latent codes: sampling an arbitrary "
        "$z$ from a deterministic autoencoder is not guaranteed to produce a "
        "useful reconstruction. The [VAE example](vae-pen-and-paper.md) adds "
        "a prior and an approximate posterior for principled sampling.",
        "",
        "## Reading",
        "",
        "- Hinton & Salakhutdinov, [*Reducing the Dimensionality of Data with "
        "Neural Networks*](https://doi.org/10.1126/science.1127647) (2006).",
        "- Goodfellow, Bengio & Courville, [*Deep Learning*]"
        "(https://www.deeplearningbook.org/), chapter 14.",
    ]
    return "\n".join(md) + "\n"


def build_vae(s):
    f, a, p, q = s["forward"], s["after"], s["params"], s["updated"]
    md = [
        "# Variational autoencoder, pen and paper",
        "",
        "*A complete scalar VAE example: encode a binary observation as a "
        "Gaussian, reparameterize a latent sample, decode it, calculate the "
        "reconstruction and KL terms, back-propagate one step, and sample "
        "from the prior.*",
        "",
        "> Every numerical result is generated by "
        "[`latent_models_pen_and_paper.py`](latent_models_pen_and_paper.py). "
        "Intermediate values are rounded to four decimals and the rounded "
        "value is used next. Run the script with `--check` to compare against "
        "full precision.",
        "",
        "## 1. Model and data",
        "",
        "The observation is one binary feature, $x=1$. The encoder predicts "
        "$q_\\phi(z\\mid x)=\\mathcal N(\\mu,\\sigma^2)$ using two tiny linear "
        "heads. The prior is $p(z)=\\mathcal N(0,1)$. The decoder predicts "
        "a Bernoulli probability from $z$.",
        "",
        aligned(
            rf"\mu &= w_\mu x+b_\mu"
            rf" = {fmt(p['w_mu'])}(1)+{fmt(p['b_mu'])}"
            rf" = {fmt(f['mu'])},",
            rf"\log\sigma^2 &= w_v x+b_v"
            rf" = {fmt(p['w_logvar'])}(1)+{fmt(p['b_logvar'])}"
            rf" = {fmt(f['logvar'])}.",
        ),
        "",
        "Here $w_v,b_v$ are the encoder's log-variance head parameters.",
        "",
        "## 2. Reparameterize the latent sample",
        "",
        "Convert log-variance to variance and standard deviation:",
        "",
        aligned(
            rf"\sigma^2 &= e^{{\log\sigma^2}}={fmt(f['variance'])},",
            rf"\sigma &= e^{{\frac12\log\sigma^2}}={fmt(f['sigma'])}.",
        ),
        "",
        "Choose a standard-normal noise draw $\\epsilon=0.5000$. The "
        "reparameterization trick gives:",
        "",
        aligned(
            r"z &= \mu+\sigma\epsilon",
            rf"&= {fmt(f['mu'])}+{fmt(f['sigma'])}({fmt(f['epsilon'])})",
            rf"&= {fmt(f['z'])}.",
        ),
        "",
        "The draw is stochastic in training; fixing $\\epsilon$ here makes "
        "the arithmetic reproducible.",
        "",
        "## 3. Decode the sample",
        "",
        "The decoder logit is $a=w_dz+b_d$. Its sigmoid is the probability "
        "that the binary feature equals 1:",
        "",
        aligned(
            rf"a &= {fmt(p['w_dec'])}({fmt(f['z'])})"
            rf"+({fmt(p['b_dec'])})={fmt(f['logit'])},",
            rf"\hat{{x}} &= \sigma(a)"
            rf"=\frac{{1}}{{1+e^{{-{fmt(f['logit'])}}}}}"
            rf"={fmt(f['probability'])}.",
        ),
        "",
        "## 4. Reconstruction term",
        "",
        "For a Bernoulli decoder, the negative log-likelihood of $x=1$ is:",
        "",
        aligned(
            r"\mathcal L_{\mathrm{rec}}"
            r"&= -x\log\hat{x}-(1-x)\log(1-\hat{x})",
            rf"&= -\log({fmt(f['probability'])})",
            rf"&= {fmt(f['nll'])}.",
        ),
        "",
        "This is a Monte Carlo reconstruction estimate using the sampled "
        "$z$; a different $\\epsilon$ would produce a different estimate.",
        "",
        "## 5. KL regularizer and negative ELBO",
        "",
        "For a univariate Gaussian $q=\\mathcal N(\\mu,\\sigma^2)$ and "
        "standard-normal prior,",
        "",
        "```math",
        r"\mathrm{KL}(q\|p)",
        r"= \frac12\left(\mu^2+\sigma^2-1-\log\sigma^2\right).",
        "```",
        "",
        "Substitute the encoder outputs:",
        "",
        aligned(
            rf"\mathrm{{KL}}(q\|p)"
            rf"&=\tfrac12\left(({fmt(f['mu'])})^2"
            rf"+{fmt(f['variance'])}-1-{fmt(f['logvar'])}\right)",
            rf"&={fmt(f['kl'])}.",
        ),
        "",
        "The negative evidence lower bound is reconstruction NLL plus KL:",
        "",
        aligned(
            rf"\mathcal L_{{\mathrm{{-ELBO}}}}"
            rf"&=\mathcal L_{{\mathrm{{rec}}}}"
            rf"+\mathrm{{KL}}(q\|p)",
            rf"&={fmt(f['nll'])}+{fmt(f['kl'])}={fmt(f['loss'])}.",
        ),
        "",
        "The first term fits the observation; the second keeps the encoded "
        "distribution near the prior.",
        "",
        "## 6. Back-propagate one step",
        "",
        "For Bernoulli cross-entropy, the derivative at the decoder logit is "
        "$\\delta_a=\\hat{x}-x$. Then pass it through the decoder:",
        "",
        aligned(
            rf"\delta_a &= {fmt(f['probability'])}-{fmt(f['x'])}"
            rf"={fmt(s['delta_logit'])},",
            rf"\delta_z &= \frac{{\partial\mathcal L}}{{\partial z}}"
            rf"=\delta_a w_d={fmt(s['delta_z'])},",
            rf"\nabla_{{w_d}}\mathcal L"
            rf"&=\delta_a z={fmt(s['grad_w_dec'])},",
            rf"\nabla_{{b_d}}\mathcal L"
            rf"&=\delta_a={fmt(s['grad_b_dec'])}.",
        ),
        "",
        "The KL derivatives are $\\partial\\mathrm{KL}/\\partial\\mu=\\mu$ "
        "and $\\partial\\mathrm{KL}/\\partial\\log\\sigma^2="
        "\\tfrac12(\\sigma^2-1)$. From $z=\\mu+e^{\\frac12\\log\\sigma^2}"
        "\\epsilon$,",
        "",
        aligned(
            rf"\frac{{\partial z}}{{\partial\log\sigma^2}}"
            rf"&=\tfrac12\sigma\epsilon={fmt(s['dz_dlogvar'])},",
            r"\frac{\partial\mathcal L}{\partial\mu}"
            r"&=\frac{\partial\mathcal L}{\partial z}+\mu",
            rf"&={fmt(s['delta_z'])}+{fmt(s['dkl_dmu'])}"
            rf"={fmt(s['grad_mu'])},",
            r"g_v &= \frac{\partial\mathcal L}{\partial\log\sigma^2}",
            r"&=\delta_z\frac{\partial z}{\partial\log\sigma^2}",
            r"&\quad+\tfrac12(\sigma^2-1),",
            rf"&=({fmt(s['delta_z'])})({fmt(s['dz_dlogvar'])})"
            rf"+{fmt(s['dkl_dlogvar'])}",
            rf"&={fmt(s['grad_logvar'])}.",
        ),
        "",
        "Because $x=1$, each linear encoder head's weight and bias gradient "
        "equals its output gradient. With learning rate $\\eta=0.1$, update "
        "the six scalar parameters:",
        "",
        aligned(
            rf"w_\mu' &= {fmt(q['w_mu'])},"
            rf"\quad b_\mu'={fmt(q['b_mu'])},",
            rf"w_v' &= {fmt(q['w_logvar'])},"
            rf"\quad b_v'={fmt(q['b_logvar'])},",
            rf"w_d' &= {fmt(q['w_dec'])},"
            rf"\quad b_d'={fmt(q['b_dec'])}.",
        ),
        "",
        "## 7. Recompute after the update",
        "",
        "Using the same $x=1$ and the same $\\epsilon=0.5000$, the updated "
        "encoder gives:",
        "",
        aligned(
            rf"\mu' &= {fmt(a['mu'])},"
            rf"\qquad \log\sigma'^2={fmt(a['logvar'])},",
            rf"\sigma' &= {fmt(a['sigma'])},"
            rf"\qquad z'={fmt(a['z'])}.",
        ),
        "",
        "The updated decoder and objective give:",
        "",
        aligned(
            rf"a' &= {fmt(a['logit'])},"
            rf"\qquad \hat{{x}}'={fmt(a['probability'])},",
            rf"\mathcal L_{{\mathrm{{rec}}}}' &= {fmt(a['nll'])},"
            rf"\qquad \mathrm{{KL}}'={fmt(a['kl'])},",
            rf"\mathcal L_{{\mathrm{{-ELBO}}}}' &= {fmt(a['loss'])}.",
        ),
        "",
        f"For this fixed noise draw, the negative ELBO changed from "
        f"{fmt(f['loss'])} to {fmt(a['loss'])}.",
        "",
        "## 8. A separate prior-sampling example",
        "",
        "Generation does not encode an input. Draw $z$ from the prior, decode "
        "it to a Bernoulli probability, and sample the feature:",
        "",
        aligned(
            rf"z &\sim\mathcal N(0,1),"
            rf"\quad z={fmt(s['prior_z'])}\text{{ (chosen draw)}},",
            rf"a &= w_dz+b_d={fmt(s['generation_logit'])},",
            rf"p(x=1\mid z)&=\sigma(a)"
            rf"={fmt(s['generation_probability'])}.",
        ),
        "",
        f"Draw $u={fmt(s['uniform_draw'])}$ uniformly from $[0,1)$. Since "
        f"$u < p(x=1\\mid z)$, the generated binary value is "
        f"$x={int(s['generated_x'])}$. This is one random sample, not the "
        "decoder probability itself.",
        "",
        "## 9. What this example simplifies",
        "",
        "The example has one latent dimension, one binary feature, a single "
        "Monte Carlo noise draw, and linear encoder/decoder heads. It shows "
        "the mechanics of the reparameterized ELBO but not the behavior or "
        "quality of a trained image VAE. See the [VAE notes](vaes.md) for the "
        "derivation of the lower bound.",
        "",
        "## Reading",
        "",
        "- Kingma & Welling, [*Auto-Encoding Variational Bayes*]"
        "(https://arxiv.org/abs/1312.6114) (2013).",
        "- Rezende, Mohamed & Wierstra, [*Stochastic Backpropagation and "
        "Approximate Inference in Deep Generative Models*]"
        "(https://arxiv.org/abs/1401.4082) (2014).",
    ]
    return "\n".join(md) + "\n"


def max_diff(a, b):
    return float(np.max(np.abs(np.asarray(a, dtype=float) - np.asarray(b, dtype=float))))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true",
                        help="compare rounded calculations with full precision")
    args = parser.parse_args()

    ae = autoencoder_step()
    vae = vae_step()
    here = Path(__file__).parent
    ae_path = here / "autoencoders-pen-and-paper.md"
    vae_path = here / "vae-pen-and-paper.md"
    ae_path.write_text(build_autoencoder(ae), encoding="utf-8")
    vae_path.write_text(build_vae(vae), encoding="utf-8")
    print(f"wrote {ae_path} and {vae_path}")

    if args.check:
        ae_full = autoencoder_step(full_precision=True)
        vae_full = vae_step(full_precision=True)
        print(
            "Autoencoder: max probability difference "
            f"{max_diff(ae['forward']['x_hat'], ae_full['forward']['x_hat']):.6f}; "
            f"loss hand {ae['forward']['loss']:.4f} "
            f"vs full {ae_full['forward']['loss']:.6f}; "
            f"updated loss hand {ae['after']['loss']:.4f} "
            f"vs full {ae_full['after']['loss']:.6f}"
        )
        print(
            "VAE: probability difference "
            f"{abs(vae['forward']['probability'] - vae_full['forward']['probability']):.6f}; "
            f"loss hand {vae['forward']['loss']:.4f} "
            f"vs full {vae_full['forward']['loss']:.6f}; "
            f"updated loss hand {vae['after']['loss']:.4f} "
            f"vs full {vae_full['after']['loss']:.6f}"
        )


if __name__ == "__main__":
    main()
