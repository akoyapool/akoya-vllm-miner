from __future__ import annotations

from tools.summarize_probe import summarize_events


def test_probe_summary_counts_shares_layers_and_errors():
    summary = summarize_events(
        [
            {
                "event": "useful_gemm_stats",
                "hashrate": "10.00 GH/s",
                "tmads_s": 0.1,
                "native_hits": 1,
                "shares_submitted": 1,
            },
            {
                "event": "useful_gemm_layer_stats",
                "layers": [
                    {
                        "layer_id": "model.layers.0.mlp.gate_up_proj",
                        "calls": 3,
                        "native_hits": 1,
                        "total_ms": 9.0,
                        "last_shape": (
                            "A=(32, 2048) payable_A=(33, 2048) "
                            "committed_A=(33, 2048) native_A=(64, 2048) "
                            "B_t=(11264, 2048)"
                        ),
                        "last_original_m": 32,
                        "last_payable_m": 33,
                        "last_committed_m": 33,
                        "last_native_m": 64,
                    },
                    {
                        "layer_id": "model.layers.0.self_attn.qkv_proj",
                        "calls": 4,
                        "native_hits": 0,
                        "total_ms": 4.0,
                        "last_shape": "A=(64, 2048) B_t=(2560, 2048)",
                        "last_original_m": 8,
                        "last_payable_m": 9,
                        "last_committed_m": 9,
                        "last_native_m": 64,
                    },
                ],
            },
            {"event": "useful_gemm_candidate"},
            {
                "event": "useful_op_registry_stats",
                "completed_launches": 12,
                "completed_launches_delta": 5,
                "hit_signals": 1,
                "hit_signals_delta": 1,
                "overwritten_signals": 0,
            },
            {
                "event": "useful_op_registry_stats",
                "completed_launches": 16,
                "completed_launches_delta": 4,
                "hit_signals": 1,
                "hit_signals_delta": 0,
                "overwritten_signals": 0,
            },
            {"event": "share_submitted", "computed_hash": "abc"},
            {"event": "share_result", "accepted": True, "message": "accepted"},
            {"event": "worker_candidate_native_hash_mismatch", "job_id": "bad"},
        ]
    )

    assert summary["native_candidates"] == 1
    assert summary["shares_submitted"] == 1
    assert summary["shares_accepted"] == 1
    assert summary["correctness_error_counts"] == {
        "worker_candidate_native_hash_mismatch": 1
    }
    assert summary["latest_useful_gemm_stats"]["hashrate"] == "10.00 GH/s"
    assert summary["latest_useful_op_registry_stats"]["completed_launches_delta"] == 4
    assert summary["useful_op_registry_summary"]["max_completed_launches_delta"] == 5
    assert summary["useful_op_registry_summary"]["max_hit_signals_delta"] == 1
    assert summary["layer_summary"][0]["layer_id"] == "model.layers.0.mlp.gate_up_proj"
    assert summary["layer_summary"][0]["last_original_m"] == 32
    assert summary["layer_summary"][0]["last_native_m"] == 64


def test_probe_summary_groups_reject_reasons():
    summary = summarize_events(
        [
            {"event": "share_result", "accepted": False, "message": "below_target"},
            {"event": "share_result", "accepted": False, "message": "below_target"},
            {"event": "share_result", "accepted": False, "outcome": "Invalid"},
        ]
    )

    assert summary["share_result_reasons"] == {"Invalid": 1, "below_target": 2}


def test_probe_summary_treats_native_signal_overwrite_as_correctness_error():
    summary = summarize_events(
        [
            {
                "event": "useful_gemm_stats",
                "useful_op_overwritten_signals": 3,
            },
            {
                "event": "useful_op_registry_stats",
                "overwritten_signals": 7,
            },
        ]
    )

    assert summary["correctness_error_count"] == 7
    assert summary["correctness_error_counts"] == {"native_signal_overwritten": 7}
    assert summary["useful_op_registry_summary"]["final_overwritten_signals"] == 7
