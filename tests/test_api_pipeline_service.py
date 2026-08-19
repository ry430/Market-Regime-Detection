"""Tests for api/pipeline_service.py -- the framework-free logic behind every
API endpoint. Deliberately does not require fastapi/uvicorn to be installed,
since the module under test has no dependency on them either."""
import json

import pytest

from api.pipeline_service import (
    run_pipeline_for_api,
    get_demo_result,
    PipelineError,
    MIN_N_STEPS,
    MAX_N_STEPS,
)


@pytest.fixture(scope="module")
def small_result():
    # Small n_steps for test speed; correctness of the pipeline itself is
    # covered by tests/test_pipeline.py -- this file tests the API shaping.
    return run_pipeline_for_api(n_steps=1200, seed=3)


def test_result_is_json_serializable(small_result):
    json.dumps(small_result)  # raises if anything non-serializable slipped through


def test_top_level_keys_present(small_result):
    for key in ("config", "signal_quality", "backtest", "imbalance_alpha",
                "prediction_distribution", "lob_snapshot", "meta"):
        assert key in small_result


def test_backtest_has_both_execution_styles(small_result):
    for style in ("aggressive", "passive"):
        assert style in small_result["backtest"]
        stats = small_result["backtest"][style]
        for field in ("n_trades", "win_rate", "profit_factor", "total_pnl", "equity_curve"):
            assert field in stats
        assert stats["n_trades"] >= 0
        assert 0.0 <= stats["win_rate"] <= 1.0
        assert isinstance(stats["equity_curve"], list)


def test_signal_quality_ic_in_valid_range(small_result):
    ic = small_result["signal_quality"]["ic"]
    assert -1.0 <= ic <= 1.0


def test_selected_model_is_one_of_expected(small_result):
    assert small_result["signal_quality"]["selected_model"] in (
        "Ridge baseline", "Deep (MLP fallback)", "Deep (LSTM/Transformer)"
    )


def test_imbalance_alpha_bins_are_consistent_length(small_result):
    ia = small_result["imbalance_alpha"]
    assert len(ia["bin_centers"]) == len(ia["bin_mean_bps"]) == len(ia["bin_sem_bps"])
    assert len(ia["bin_centers"]) > 0


def test_prediction_distribution_edges_one_more_than_counts(small_result):
    pd_ = small_result["prediction_distribution"]
    assert len(pd_["bin_edges_bps"]) == len(pd_["bin_counts"]) + 1
    assert pd_["lo_threshold_bps"] < pd_["hi_threshold_bps"]


def test_lob_snapshot_has_matching_level_counts(small_result):
    snap = small_result["lob_snapshot"]
    n_bid = len(snap["bid_px"])
    assert n_bid == len(snap["bid_sz"]) == len(snap["ask_px"]) == len(snap["ask_sz"])
    assert n_bid == 5
    # book must not be crossed: best bid strictly below best ask
    assert snap["bid_px"][0] < snap["ask_px"][0]


def test_demo_result_matches_readme_headline_numbers():
    result = get_demo_result()
    assert result["config"]["n_steps"] == 20_000
    assert result["config"]["seed"] == 7
    assert abs(result["signal_quality"]["ic"] - 0.2033) < 1e-3
    assert result["signal_quality"]["selected_model"] == "Ridge baseline"
    assert result["backtest"]["aggressive"]["n_trades"] == 33
    assert result["backtest"]["passive"]["n_trades"] == 33


def test_demo_result_is_cached_and_stable():
    r1 = get_demo_result()
    r2 = get_demo_result()
    assert r1 == r2  # same object semantics via lru_cache -- deterministic given fixed seed


@pytest.mark.parametrize("bad_kwargs", [
    {"n_steps": MIN_N_STEPS - 1},
    {"n_steps": MAX_N_STEPS + 1},
    {"seed": -1},
    {"horizon": 1},
    {"seq_len": 1},
    {"signal_quantile": 0.0},
    {"signal_quantile": 0.5},
])
def test_invalid_params_raise_pipeline_error(bad_kwargs):
    with pytest.raises(PipelineError):
        run_pipeline_for_api(**bad_kwargs)


def test_too_few_steps_for_horizon_raises_pipeline_error():
    # Technically within MIN_N_STEPS but too small once horizon+seq_len eat into it.
    with pytest.raises(PipelineError):
        run_pipeline_for_api(n_steps=MIN_N_STEPS, seed=7, horizon=490, seq_len=190)


def test_different_seeds_give_different_results():
    r1 = run_pipeline_for_api(n_steps=1200, seed=1)
    r2 = run_pipeline_for_api(n_steps=1200, seed=2)
    assert r1["lob_snapshot"] != r2["lob_snapshot"]
