"""Sanity test for the band-pass / high-pass metrics, on inputs with known answers.

Runs the exact functions the probe and evaluator use. Needs torch, so run it remotely:

    python test_probe_metrics.py
"""

import torch

from arm_probe import _blur, _corr, BP_SIGMA_HI, BP_SIGMA_LO


def bandpass(x):
    return _blur(x, BP_SIGMA_LO) - _blur(x, BP_SIGMA_HI)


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
    torch.manual_seed(0)
    # Smooth random fields with real 20-80 m structure, NHWC like the data.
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

    print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")


if __name__ == "__main__":
    main()
