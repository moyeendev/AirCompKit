"""Duration of one simulated training round (FEATURES M5).

These are times of the *modelled system*, not of the simulator. A round is split into

* ``train``: local training on the slowest device,
  ``local_steps * batch_size * flops_per_sample / device_flops``. The default
  ``flops_per_sample = 6 d`` counts a forward pass (``2 d``) and a backward pass (``4 d``) of a
  dense model with ``d`` parameters;
* ``uplink``: ``channel_uses * L / symbol_rate`` with ``L = ceil(d / 2)`` complex symbols per
  channel use, because the array path packs two parameters into one symbol;
* ``downlink``: a digital broadcast of the model, ``bits_per_param * d / downlink_rate``.
"""

from __future__ import annotations


def round_time(n_params: int, channel_uses: float, *, symbol_rate: float = 1e7,
               local_steps: int = 1, batch_size: int = 32, device_flops: float = 1e9,
               flops_per_sample: float | None = None, downlink_rate: float = 2e7,
               bits_per_param: int = 32) -> dict[str, float]:
    """Seconds per round: ``train``, ``uplink``, ``downlink``, ``communication`` and ``total``."""
    if min(n_params, symbol_rate, device_flops, downlink_rate) <= 0 or channel_uses < 0:
        raise ValueError("sizes and rates must be positive, channel_uses non-negative")
    fps = 6.0 * n_params if flops_per_sample is None else flops_per_sample
    train = local_steps * batch_size * fps / device_flops
    up = channel_uses * ((n_params + 1) // 2) / symbol_rate
    down = bits_per_param * n_params / downlink_rate
    return {"train": train, "uplink": up, "downlink": down, "communication": up + down,
            "total": train + up + down}
