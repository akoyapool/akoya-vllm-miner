from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")


def test_akoya_useful_linear_returns_useful_runtime_result(monkeypatch):
    import vllm_miner.graph_ops as graph_ops

    called = {}

    def fake_useful_gemm(*, torch, a, b, scale_a, scale_b, out_dtype, layer):
        del scale_a, scale_b
        called["shape"] = (tuple(a.shape), tuple(b.shape))
        called["dtype"] = out_dtype
        called["layer"] = layer.prefix
        return torch.full((a.shape[0], b.shape[0]), 19, dtype=out_dtype)

    monkeypatch.setattr(graph_ops, "akoya_useful_gemm", fake_useful_gemm)

    a = torch.zeros((2, 3), dtype=torch.int8)
    b = torch.zeros((5, 3), dtype=torch.int8)
    scale_a = torch.ones((2,), dtype=torch.float32)
    scale_b = torch.ones((5,), dtype=torch.float32)

    result = graph_ops.akoya_useful_linear(a, b, scale_a, scale_b, "layer.0", graph_ops.dtype_code(torch.float16))

    assert called == {
        "shape": ((2, 3), (5, 3)),
        "dtype": torch.float16,
        "layer": "layer.0",
    }
    assert tuple(result.shape) == (2, 5)
    assert result.dtype is torch.float16
    assert result[0, 0].item() == 19


def test_akoya_useful_linear_falls_back_to_vanilla(monkeypatch):
    import vllm_miner.graph_ops as graph_ops

    monkeypatch.setattr(graph_ops, "akoya_useful_gemm", lambda **_: None)
    monkeypatch.setattr(
        graph_ops,
        "pearl_gemm_vanilla",
        lambda a, b, scale_a, scale_b, out_dtype: torch.full(
            (a.shape[0], b.shape[0]),
            23,
            dtype=out_dtype,
        ),
    )

    a = torch.zeros((2, 3), dtype=torch.int8)
    b = torch.zeros((5, 3), dtype=torch.int8)
    scale_a = torch.ones((2,), dtype=torch.float32)
    scale_b = torch.ones((5,), dtype=torch.float32)

    result = graph_ops.akoya_useful_linear(a, b, scale_a, scale_b, "layer.0", graph_ops.dtype_code(torch.bfloat16))

    assert tuple(result.shape) == (2, 5)
    assert result.dtype is torch.bfloat16
    assert result[0, 0].item() == 23
