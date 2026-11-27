import numpy as np

from proofprobe.steer import steering_vectors


def test_steering_vectors_directions_and_strengths():
    v = np.array([3.0, 4.0, 0.0, 0.0])
    conds = [
        {"name": "none", "kind": "none"},
        {"name": "p", "kind": "toward_pass", "strength": 2.0},
        {"name": "f", "kind": "toward_fail", "strength": 2.0},
        {"name": "r", "kind": "random", "strength": 2.0},
    ]
    out = steering_vectors(v, conds, 4)
    assert out["none"] is None
    assert np.allclose(out["f"], [1.2, 1.6, 0, 0]) and np.allclose(out["p"], -out["f"])
    assert np.isclose(np.linalg.norm(out["r"]), 2.0)
    assert abs(out["r"] @ out["f"]) < 4.0  # not the same direction


def test_steering_vectors_file_kind_uses_own_direction():
    conds = [{"name": "post_3", "kind": "file", "vector_file": "a.npy", "strength": 3.0}]
    out = steering_vectors(np.ones(4), conds, 4, extra={"a.npy": np.array([0.0, 0.0, 2.0, 0.0])})
    assert np.allclose(out["post_3"], [0, 0, 3.0, 0])


def test_steerer_adds_vector_to_block_output():
    import torch

    from proofprobe.steer import Steerer

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))

        def forward(self, x):
            return (x * 1.0,)

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = type("C", (), {"get_text_config": lambda self: type("T", (), {"num_hidden_layers": 2})()})()
            self.layers = torch.nn.ModuleList([Block(), Block()])

    m = Model()
    x = torch.zeros(1, 3, 2)
    with Steerer(m, 1, np.array([1.0, -1.0], dtype=np.float32)) as st:
        y = m.layers[1](x)[0]
    assert torch.allclose(y, torch.tensor([1.0, -1.0]).expand(1, 3, 2)) and st.calls == 1
    assert torch.allclose(m.layers[1](x)[0], x)  # hook removed
