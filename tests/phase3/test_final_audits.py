import numpy as np
import pytest

from scripts.phase3.final_audits.portable_checks import (
    associations,
    fio2,
    holm,
    magnitude,
    replay_monitor,
    resolve_canonical,
    schema_summary,
)


def test_duplicate_resolution_is_order_independent_and_fail_closed():
    assert resolve_canonical([80, 80, None]).value == 80.0
    assert resolve_canonical([80, 90]).value is None
    assert resolve_canonical([90, 80]).value is None
    assert resolve_canonical([float("nan")]).value is None


def test_fio2_requires_units_except_explicit_candidate_sensitivity():
    assert fio2(40, "PERCENT") == (0.4, "RETAINED", True)
    assert fio2(0.4, "FRACTION") == (0.4, "RETAINED", False)
    assert fio2(40, None)[0] is None
    assert fio2(0.4, "PERCENT", dict_unit="FRACTION")[0] is None
    assert fio2(
        40,
        None,
        source="CHARTEVENTS:223835",
        magnitude_sensitivity=True,
    )[0] == 0.4


def test_monitor_replay_rejects_changed_selection_history():
    rows = [
        {
            "epoch": epoch,
            "fit_loss": 1.0,
            "monitor_auprc": 0.5,
            "monitor_auroc": 0.6,
            "best_epoch": 1,
            "bad_epochs": epoch - 1,
        }
        for epoch in range(1, 8)
    ]
    assert replay_monitor(rows) == (1, 6, 0.5, 0.6)
    rows[-1]["best_epoch"] = 7
    with pytest.raises(RuntimeError, match="MONITOR_SELECTION"):
        replay_monitor(rows)


def test_proxy_statistics_are_deterministic_on_synthetic_clusters():
    assert magnitude(np.zeros(10), np.zeros(10), np.ones(10)) is None
    assert magnitude(np.arange(10), np.ones(10), np.ones(10)) == 4.5
    assert magnitude(np.ones(10) * 100, np.ones(10), np.ones(10)) == 10.0
    assert np.allclose(holm([0.04, 0.01, 0.03]), [0.06, 0.03, 0.06])
    x = np.arange(30.0)
    gates = np.column_stack([x + offset for offset in range(5)])
    rows, cluster = associations(
        x,
        gates,
        np.arange(30),
        np.repeat([2, 3, 4], 10),
        draws=19,
    )
    assert cluster == "fold_stratified_subject"
    assert rows[0]["estimate"] == pytest.approx(1.0)


def test_schema_summary_records_shape_without_exporting_values():
    summary = schema_summary({"metrics": {"a": [1, 2]}, "approved": False})
    assert summary == {
        "approved": "bool",
        "metrics": {"a": {"type": "list", "count": 2}},
    }
