"""
PortfolioState 再平衡资金守恒回归测试
"""

import sys
from pathlib import Path

backend_dir = Path(__file__).parent.parent.parent.resolve()
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

import pytest

from core.transaction_cost import TransactionCostCalculator
from portfolio.portfolio_state import PortfolioState


def _recomputed_total_value(state: PortfolioState, prices: dict) -> float:
    return state.cash + sum(state.positions.get(code, 0) * prices.get(code, 0.0) for code in state.positions)


def test_first_rebalance_keeps_budget_conserved():
    state = PortfolioState(initial_cash=10000.0)
    prices = {"AAA": 10.0, "BBB": 20.0}
    cost_calc = TransactionCostCalculator(fee_rate=0.001, min_fee=0.0)

    total_cost, shares_traded, new_positions = state.execute_rebalance(
        target_weights={"AAA": 0.5, "BBB": 0.4},
        prices=prices,
        transaction_cost_calc=cost_calc,
    )

    assert new_positions == {"AAA": 500, "BBB": 200}
    assert shares_traded["AAA"] == 500
    assert shares_traded["BBB"] == 200
    assert total_cost == pytest.approx(9.0, abs=1e-8)
    assert state.cash == pytest.approx(991.0, abs=1e-8)
    assert state.total_value == pytest.approx(9991.0, abs=1e-8)
    assert state.total_value <= 10000.0 + 1e-8
    assert state.total_value == pytest.approx(_recomputed_total_value(state, prices), abs=1e-8)


def test_rebalance_scales_down_buys_when_fees_exceed_cash():
    state = PortfolioState(initial_cash=10000.0)
    prices = {"AAA": 10.0}
    cost_calc = TransactionCostCalculator(fee_rate=0.001, min_fee=0.0)

    total_cost, _, new_positions = state.execute_rebalance(
        target_weights={"AAA": 1.0},
        prices=prices,
        transaction_cost_calc=cost_calc,
    )

    bought_shares = new_positions.get("AAA", 0)
    assert bought_shares <= 999
    assert bought_shares > 0
    assert state.cash >= 0.0
    assert total_cost > 0.0
    assert state.total_value <= 10000.0 + 1e-8
    assert state.total_value == pytest.approx(_recomputed_total_value(state, prices), abs=1e-8)


def test_sell_proceeds_can_fund_reallocation_without_negative_cash():
    state = PortfolioState(initial_cash=10000.0)
    prices = {"AAA": 10.0, "BBB": 10.0}
    cost_calc = TransactionCostCalculator(fee_rate=0.001, min_fee=0.0)

    state.cash = 0.0
    state.positions = {"AAA": 1000}
    state.update_prices(prices)

    total_cost, shares_traded, new_positions = state.execute_rebalance(
        target_weights={"AAA": 0.0, "BBB": 0.9},
        prices=prices,
        transaction_cost_calc=cost_calc,
    )

    assert shares_traded["AAA"] > 0
    assert shares_traded["BBB"] > 0
    assert new_positions.get("AAA", 0) == 0
    assert new_positions.get("BBB", 0) > 0
    assert state.cash >= 0.0
    assert total_cost > 0.0
    assert state.total_value < 10000.0
    assert state.total_value == pytest.approx(_recomputed_total_value(state, prices), abs=1e-8)
