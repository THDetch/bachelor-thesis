"""Sanity test for the band-pass / high-pass metrics, on inputs with known answers.

Runs the exact functions the probe and evaluator use. Needs torch, so run it remotely:

    python test_probe_metrics.py
"""

import torch

from arm_probe import _blur, _corr, BP_SIGMA_HI, BP_SIGMA_LO, HF_SIGMA
from report_log import save_output


def bandpass(x):
    return _blur(x, BP_SIGMA_LO) - _blur(x, BP_SIGMA_HI)


def highpass(x):
    return x - _blur(x, HF_SIGMA)


def gain(filt, period):
    """Fraction of a stripe pattern's amplitude the filter keeps, measured away from the borders."""
    w = torch.arange(256, dtype=torch.float32)
    x = torch.cos(2 * torch.pi * w / period).repeat(256, 1).view(1, 256, 256, 1)
    c = slice(64, 192)
    return (filt(x)[:, c, c].std() / x[:, c, c].std()).item()


def metrics(pred, real):
    p, r = bandpass(pred), bandpass(real)
    corr = _corr(p, r).mean().item()
    ratio = (p.std((1, 2)) / (r.std((1, 2)) + 1e-12)).mean().item()
    return corr, ratio


def check(name, got, want, tol):
    ok = abs(got - want) <= tol
    print(f"  {'PASS' if ok else 'FAIL'}  {name:42} got {got:+.4f}  want {want:+.4f} +- {tol}")
    return ok


def main():
    save_output("test_probe_metrics")
    torch.manual_seed(0)
    # Smooth random fields with energy in the band-pass range, NHWC like the data.
    real = _blur(torch.randn(16, 256, 256, 4), 3.0)
    noise = _blur(torch.randn(16, 256, 256, 4), 3.0)
    ok = True

    c, q = metrics(real, real)
    ok &= check("identical: corr", c, 1.0, 1e-4)
    ok &= check("identical: ratio", q, 1.0, 1e-4)

    c, q = metrics(2.0 * real + 0.3, real)
    ok &= check("2x amplitude + offset: corr", c, 1.0, 1e-4)
    ok &= check("2x amplitude + offset: ratio", q, 2.0, 1e-3)

    c, q = metrics(noise, real)
    ok &= check("independent field: corr", c, 0.0, 0.05)

    c, _ = metrics(-real, real)
    ok &= check("sign-flipped: corr", c, -1.0, 1e-4)

    # Same structure, half the energy, plus an equal amount of unrelated structure:
    # corr = 0.5 / sqrt(0.5^2 + 0.5^2) = 0.707
    c, _ = metrics(0.5 * real + 0.5 * noise, real)
    ok &= check("half real + half unrelated: corr", c, 0.707, 0.05)

    # Brightness-only difference must be invisible to a band-pass metric.
    c, q = metrics(real + 5.0, real)
    ok &= check("constant brightness shift: corr", c, 1.0, 1e-4)

    # A blur removes band-pass energy but keeps what is left aligned.
    c, q = metrics(_blur(real, 4.0), real)
    print(f"  INFO  blurred copy: corr {c:+.3f} (stays high), ratio {q:.3f} (drops below 1)")

    # Which scales the filters see: stripes with a repeat distance of P pixels (P x 10 m).
    # Expected gains computed independently in numpy from the same truncated kernels.
    ok &= check("band-pass gain, stripes every 40 m", gain(bandpass, 4), 0.007, 0.005)
    ok &= check("band-pass gain, stripes every 200 m (peak)", gain(bandpass, 20), 0.779, 0.005)
    ok &= check("band-pass gain, stripes every 1000 m", gain(bandpass, 100), 0.109, 0.005)
    ok &= check("high-pass gain, stripes every 30 m", gain(highpass, 3), 0.888, 0.005)
    ok &= check("high-pass gain, stripes every 200 m", gain(highpass, 20), 0.048, 0.005)

    print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")


if __name__ == "__main__":
    main()
