"""YaRN and NTK-aware RoPE scaling for longer context without full retraining.

Apply at inference or during a short continued pretraining run.
Compatible with the existing rope_tables in model.py.
"""
import math
import torch


def yarn_scale(base_theta, original_context, target_context, beta_fast=32, beta_slow=1, dims=None):
    """Compute YaRN-scaled frequencies.

    Returns a function that maps original frequencies to scaled ones.
    See: https://arxiv.org/abs/2309.00071
    """
    scale = target_context / original_context
    if dims is None:
        dims = 128  # typical head dim; override with actual

    def inv_freq(base):
        return base ** (-torch.arange(0, dims, 2, dtype=torch.float64) / dims)

    freq = inv_freq(base_theta)
    low = math.floor(dims * math.log(original_context / (2 * math.pi * beta_fast)) /
                     (2 * math.log(base_theta)))
    high = math.ceil(dims * math.log(original_context / (2 * math.pi * beta_slow)) /
                     (2 * math.log(base_theta)))
    low, high = max(low, 0), min(high, dims // 2 - 1)

    # Ramp: 0 in high-frequency region, 1 in low-frequency
    ramp = torch.ones_like(freq)
    if high > low:
        ramp[low:high] = (torch.arange(low, high) - low) / (high - low)
        ramp[:low] = 0.0

    # NTK-aware interpolation mixed with extrapolation via the ramp
    scaled = freq / scale
    return torch.where(ramp > 0, (1 - ramp) * freq + ramp * scaled, freq)


def ntk_aware_theta(original_theta, original_context, target_context, dims):
    """Simple NTK-aware base adjustment."""
    scale = target_context / original_context
    return original_theta * (scale ** (dims / (dims - 2)))


def apply_yarn_to_config(config, target_context):
    """Return a new Config-like object with YaRN-adjusted rope_theta.

    Usage:
        from model import FULL
        extended = apply_yarn_to_config(FULL, 32768)
    """
    from dataclasses import replace
    new_theta = ntk_aware_theta(config.rope_theta, config.context, target_context, config.width // config.heads)
    return replace(config, context=target_context, rope_theta=float(new_theta))


if __name__ == "__main__":
    # Quick demo
    from model import FULL
    print("Original theta:", FULL.rope_theta, "context:", FULL.context)
    ext = apply_yarn_to_config(FULL, 32768)
    print("Extended theta:", ext.rope_theta, "context:", ext.context)
