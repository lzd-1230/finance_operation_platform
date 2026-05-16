import os
import sys


BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)


from portfolio_train_process import _portfolio_training_hyperparams


def test_portfolio_training_hyperparams_default_values():
    params = _portfolio_training_hyperparams({})

    assert params["update_epochs"] == 10
    assert params["ppo_mini_batch_size"] == 64
    assert params["dirichlet_conc_start"] == 5.0
    assert params["dirichlet_conc_end"] == 20.0


def test_portfolio_training_hyperparams_accept_conservative_overrides():
    params = _portfolio_training_hyperparams(
        {
            "update_epochs": 3,
            "ppo_mini_batch_size": 128,
            "dirichlet_conc_start": 4.0,
            "dirichlet_conc_end": 12.0,
        }
    )

    assert params["update_epochs"] == 3
    assert params["ppo_mini_batch_size"] == 128
    assert params["dirichlet_conc_start"] == 4.0
    assert params["dirichlet_conc_end"] == 12.0
