import numpy as np

from scripts.single_rl_label_diagnostics import (
    LabelDiagnosticConfig,
    summarize_targets,
)


def test_summarize_targets_counts_valid_triclass_labels_from_one_hot():
    targets = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    masks = np.array(
        [
            [1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )

    summary = summarize_targets(targets, masks)

    assert summary["valid"] == 4
    assert summary["class_counts"] == {"down": 1, "neutral": 2, "up": 1}
    assert summary["class_rates"] == {"down": 0.25, "neutral": 0.5, "up": 0.25}
    assert summary["majority_class"] == "neutral"
    assert summary["majority_rate"] == 0.5


def test_label_diagnostic_config_defaults_to_cosco_sweep():
    config = LabelDiagnosticConfig()

    assert config.stock_code == "601919"
    assert config.thresholds == (0.1, 0.15, 0.2)
    assert config.horizon_pairs == ((20, -20), (30, -30), (60, -60))
