import numpy as np
import pytest

torch = pytest.importorskip("torch")

from proofprobe.report import reason_check, reasons_to_test  # noqa: E402
from proofprobe.sae import LlamaScopeSAE, load_feature_matrix, summarize_tokens  # noqa: E402
from proofprobe.sae_analysis import detokenize, rank_features, top_contexts  # noqa: E402


def tiny_sae(threshold=0.5, avg_norm=2.0, dec_scale=1.0):
    d_model, d_sae = 4, 3
    weights = {
        "encoder.weight": torch.eye(d_sae, d_model),
        "encoder.bias": torch.zeros(d_sae),
        "decoder.weight": torch.eye(d_model, d_sae) * dec_scale,
        "decoder.bias": torch.zeros(d_model),
    }
    hp = {
        "d_model": d_model,
        "jump_relu_threshold": threshold,
        "norm_activation": "dataset-wise",
        "dataset_average_activation_norm": {"in": avg_norm, "out": avg_norm},
        "sparsity_include_decoder_norm": True,
        "apply_decoder_bias_to_pre_encoder": False,
    }
    return LlamaScopeSAE(weights, hp, "cpu", dtype=torch.float32)


def test_encode_scaling_and_threshold():
    sae = tiny_sae()  # scale = sqrt(4) / 2 = 1
    x = torch.tensor([[0.4, 0.6, -1.0, 9.0]])
    acts = sae.encode(x)
    # feature 0 (0.4) is under the 0.5 threshold, feature 1 passes, feature 2 is negative
    assert torch.allclose(acts, torch.tensor([[0.0, 0.6, 0.0]]))


def test_threshold_uses_decoder_norm():
    # With decoder columns of norm 2, a pre-activation of 0.3 counts as 0.6 > 0.5.
    sae = tiny_sae(dec_scale=2.0)
    acts = sae.encode(torch.tensor([[0.3, 0.0, 0.0, 0.0]]))
    assert acts[0, 0] == pytest.approx(0.3)


def test_threshold_scales_with_input_scale():
    # avg_norm 1 -> scale = sqrt(4) = 2: input 0.4 becomes pre 0.8, which is under 0.5 * 2.
    sae = tiny_sae(avg_norm=1.0)
    acts = sae.encode(torch.tensor([[0.4, 0.6, 0.0, 0.0]]))
    assert acts[0, 0] == 0 and acts[0, 1] == pytest.approx(1.2)


def test_decode_undoes_scaling():
    sae = tiny_sae(avg_norm=4.0)  # scale = 0.5
    x = torch.tensor([[2.0, 4.0, 6.0, 0.0]])
    recon = sae.decode(sae.encode(x))
    assert torch.allclose(recon, x)


def test_summarize_tokens():
    acts = torch.tensor([[0.0, 1.0, 0.0], [0.0, 3.0, 2.0]])
    f, mean, mx, arg, frac = summarize_tokens(acts)
    assert list(f) == [1, 2]
    assert np.allclose(mean, [2.0, 1.0]) and np.allclose(mx, [3.0, 2.0])
    assert list(arg) == [1, 1] and np.allclose(frac, [1.0, 0.5])


def test_feature_matrix_roundtrip(tmp_path):
    path = tmp_path / "sae.npz"
    np.savez(
        path,
        attempt_ids=np.array(["a", "b"]),
        indptr=np.array([0, 1, 3]),
        feature=np.array([2, 0, 2], dtype=np.int32),
        mean=np.array([1.0, 2.0, 3.0], dtype=np.float16),
        max=np.array([1.0, 2.0, 3.0], dtype=np.float16),
        argmax=np.array([0, 4, 1], dtype=np.int32),
        frac=np.array([1.0, 1.0, 1.0], dtype=np.float16),
        d_sae=np.array(3),
    )
    m, ids = load_feature_matrix(path, "mean", ["b", "a"])
    assert ids == ["b", "a"]
    assert np.allclose(m.toarray(), [[2, 0, 3], [0, 0, 1]])

    z = np.load(path)
    tokens = {"a": ["x", "y"], "b": ["p", "q", "r", "s", "t"]}
    ctx = top_contexts(2, z, tokens, ["a", "b"], k=2, window=2)
    assert [c["attempt_id"] for c in ctx] == ["b", "a"]
    assert "[[q]]" in ctx[0]["context"]


def test_rank_features_finds_planted_feature():
    from scipy.sparse import csr_matrix

    rng = np.random.default_rng(0)
    n_prob, per = 30, 8
    groups = np.repeat([f"p{i}" for i in range(n_prob)], per)
    y = np.tile([0, 1] * (per // 2), n_prob)
    X = rng.exponential(1.0, size=(len(y), 50)) * (rng.random((len(y), 50)) < 0.3)
    # Problem-level confound on feature 7: depends on the problem, not the outcome
    X[:, 7] = np.repeat(rng.exponential(3.0, n_prob), per)
    X[:, 3] += 2.0 * y  # the real signal
    res = rank_features(csr_matrix(X), y, groups, min_attempts=5)
    assert res["higher_in_positive"][0]["feature"] == 3
    assert all(r["feature"] != 7 for r in res["higher_in_positive"][:3])


def test_reason_check_runs():
    rng = np.random.default_rng(1)
    groups = np.repeat([f"p{i}" for i in range(20)], 6)
    reasons = [["postcondition"] if i % 2 else ["invariant_not_maintained"] for i in range(len(groups))]
    X = rng.normal(size=(len(groups), 8)).astype(np.float32)
    X[:, 0] += np.array([2.0 if rs == ["postcondition"] else 0.0 for rs in reasons])
    assert set(reasons_to_test(reasons, groups)) == {"postcondition", "invariant_not_maintained"}
    out = reason_check(X, reasons, groups)
    assert out["postcondition"]["probe"]["auroc"] > 0.8


def test_detokenize_byte_level():
    # "Ġ" is a space, "Ċ" a newline, and "âĪĴ" the UTF-8 bytes of a minus sign
    assert detokenize(["x", "Ġ<=", "Ċ", "âĪĴ", "4"]) == "x <=\n\u22124"
