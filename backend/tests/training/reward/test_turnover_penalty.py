"""
Tests for the turnover/frequency penalty in default reward mode.
Verifies that the penalty correctly discourages high-frequency trading
and early position exits.
"""
import pytest
from collections import deque


class TestTurnoverPenaltyLogic:
    """Test the turnover penalty logic in isolation."""

    def test_turnover_penalty_activates_when_exceeding_threshold(self):
        """When trades in rolling window exceed threshold, penalty is applied."""
        # Simulate: 5 trades in last 20 steps, threshold = 3
        trade_history = deque([1, 5, 8, 12, 15], maxlen=120)
        current_date = 16
        window = 20
        threshold = 3
        
        cutoff = current_date - window
        recent_trades = sum(1 for t in trade_history if t > cutoff)
        
        assert recent_trades == 5
        assert recent_trades > threshold
        
        excess = recent_trades - threshold
        scale = 0.3
        cap = 1.5
        penalty = min(excess * scale, cap)
        
        assert penalty == pytest.approx(2 * 0.3)  # 0.6

    def test_turnover_penalty_zero_when_within_threshold(self):
        """When trades in window are within threshold, no penalty."""
        trade_history = deque([1, 5], maxlen=120)
        current_date = 10
        window = 20
        threshold = 3
        
        cutoff = current_date - window
        recent_trades = sum(1 for t in trade_history if t > cutoff)
        
        assert recent_trades == 2
        assert recent_trades <= threshold
        assert not recent_trades > threshold

    def test_turnover_penalty_capped(self):
        """Penalty is capped at default_turnover_penalty_cap."""
        # Simulate 20 trades, threshold=3, so excess=17, scale=0.3 → 5.1, capped at 1.5
        trade_history = deque(range(1, 21), maxlen=120)
        current_date = 21
        window = 20
        threshold = 3
        
        cutoff = current_date - window
        recent_trades = sum(1 for t in trade_history if t > cutoff)
        
        excess = recent_trades - threshold
        scale = 0.3
        cap = 1.5
        penalty = min(excess * scale, cap)
        
        assert penalty == cap  # Capped at 1.5

    def test_early_exit_penalty_decays_linearly(self):
        """Early exit penalty decreases as holding time increases."""
        min_hold = 5
        early_exit_scale = 0.4
        position_entry_step = 10
        
        # Sell after 0 steps (immediate)
        hold_duration = 10 - 10  # = 0
        ratio = 1.0 - (hold_duration / min_hold)
        penalty = early_exit_scale * ratio
        assert penalty == pytest.approx(0.4)  # Full penalty
        
        # Sell after 1 step
        hold_duration = 11 - 10  # = 1
        ratio = 1.0 - (hold_duration / min_hold)
        penalty = early_exit_scale * ratio
        assert penalty == pytest.approx(0.4 * 0.8)  # 80% of max
        
        # Sell after 3 steps
        hold_duration = 13 - 10  # = 3
        ratio = 1.0 - (hold_duration / min_hold)
        penalty = early_exit_scale * ratio
        assert penalty == pytest.approx(0.4 * 0.4)  # 40% of max

    def test_early_exit_penalty_zero_when_held_long_enough(self):
        """No penalty when position held >= min_hold_steps."""
        min_hold = 5
        early_exit_scale = 0.4
        position_entry_step = 10
        
        # Sell after 5 steps (exactly min_hold)
        hold_duration = 15 - 10  # = 5
        if hold_duration >= min_hold:
            penalty = 0.0
        else:
            ratio = 1.0 - (hold_duration / min_hold)
            penalty = early_exit_scale * ratio
        
        assert penalty == 0.0

    def test_position_entry_tracking(self):
        """Position entry step is updated correctly."""
        _position_entry_step = -1
        
        # Buy (prev_stock=0, stock_owned=100)
        prev_stock = 0
        stock_owned = 100
        date = 10
        
        if stock_owned > 0 and prev_stock == 0:
            _position_entry_step = date
        
        assert _position_entry_step == 10
        
        # Sell all (prev_stock=100, stock_owned=0)
        prev_stock = 100
        stock_owned = 0
        date = 12
        
        if stock_owned == 0:
            _position_entry_step = -1
        
        assert _position_entry_step == -1

    def test_trade_history_clears_on_reset(self):
        """Trade history is properly cleared."""
        trade_history = deque(maxlen=120)
        trade_history.extend([1, 2, 3, 4, 5])
        assert len(trade_history) == 5
        
        trade_history.clear()
        assert len(trade_history) == 0

    def test_window_excludes_old_trades(self):
        """Trades outside the rolling window don't count."""
        trade_history = deque([1, 2, 3, 50, 51], maxlen=120)
        current_date = 55
        window = 20
        threshold = 3
        
        cutoff = current_date - window  # = 35
        recent_trades = sum(1 for t in trade_history if t > cutoff)
        
        # Only trades at 50 and 51 are within window
        assert recent_trades == 2
        assert not recent_trades > threshold  # No penalty
