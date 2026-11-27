"""Steering with the "wrong proof" vector: does pushing activations along it change pass rates?

The vector is the within-problem difference mean(failing) - mean(passing) of mean-pooled
residual activations at one layer, computed on a training half of the problems (see
scripts/make_steer_vector.py). Here we add `strength * unit(vector)` to the residual
stream after that layer, at every position (prompt and generated tokens), while
sampling attempts on the held-out problems. Conditions:

- none:          no steering (the baseline, sampled in the same job)
- toward_pass_s: subtract the direction (strength s)
- toward_fail_s: add the direction
- random_s:      a random direction with the same strength (control: does *any* push of
                 this size change things?)
- file:          a condition's own direction from `vector_file` (e.g. one per failure type)

If the direction is causal, pass rates should go up toward_pass and down toward_fail,
more than for the random direction. Attempts are verified with Dafny afterwards.
"""
import numpy as np


def steering_vectors(vector, conditions, d_model, seed=0, extra=None):
    """Map condition name -> (vector to add, or None).

    A condition with kind "file" uses its own direction, `extra[c["vector_file"]]`
    (e.g. one direction per failure type), scaled to the condition's strength.
    """
    u = np.asarray(vector, dtype=np.float32)
    u = u / np.linalg.norm(u)
    r = np.random.default_rng(seed).standard_normal(d_model).astype(np.float32)
    r /= np.linalg.norm(r)
    out = {}
    for c in conditions:
        kind, s = c["kind"], float(c.get("strength", 0.0))
        if kind == "none":
            out[c["name"]] = None
        elif kind == "toward_pass":
            out[c["name"]] = -s * u
        elif kind == "toward_fail":
            out[c["name"]] = s * u
        elif kind == "random":
            out[c["name"]] = s * r
        elif kind == "file":
            w = np.asarray(extra[c["vector_file"]], dtype=np.float32)
            out[c["name"]] = s * w / np.linalg.norm(w)
        else:
            raise ValueError(f"unknown steering kind {kind}")
    return out


class Steerer:
    """Context manager that adds a fixed vector to one decoder block's output."""

    def __init__(self, model, layer, vec):
        from .activations import decoder_layers

        self.block = decoder_layers(model)[layer]
        self.vec = vec
        self.handle = None
        self.calls = 0

    def __enter__(self):
        import torch

        if self.vec is None:
            return self
        p = next(self.block.parameters())
        v = torch.tensor(self.vec, device=p.device, dtype=p.dtype)

        def hook(module, inputs, output):
            self.calls += 1
            if isinstance(output, tuple):
                return (output[0] + v,) + tuple(output[1:])
            return output + v

        self.handle = self.block.register_forward_hook(hook)
        return self

    def __exit__(self, *exc):
        if self.handle is not None:
            self.handle.remove()
        return False
