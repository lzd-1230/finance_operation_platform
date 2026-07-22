"""
Tests for ColumnCategories multi-timeframe column classification.
Validates that weekly/monthly indicator columns get correct scaling factors.
"""

import sys
import os

backend_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

from core.state_space import StateNormalizer, ColumnCategories


def test_weekly_macd_scale():
    """weekly_macd should use MACD scale (0.25)."""
    normalizer = StateNormalizer()
    scale = normalizer.get_column_scale('weekly_macd')
    assert scale == normalizer.scaling.MACD_SCALE, \
        f"weekly_macd scale {scale} != MACD_SCALE {normalizer.scaling.MACD_SCALE}"


def test_weekly_rsi_scale():
    """weekly_rsi_14 should use PERCENT scale (0.01)."""
    normalizer = StateNormalizer()
    scale = normalizer.get_column_scale('weekly_rsi_14')
    assert scale == normalizer.scaling.PERCENT_SCALE, \
        f"weekly_rsi_14 scale {scale} != PERCENT_SCALE {normalizer.scaling.PERCENT_SCALE}"


def test_monthly_boll_scale():
    """monthly_boll_ub should use PRICE scale."""
    normalizer = StateNormalizer()
    scale = normalizer.get_column_scale('monthly_boll_ub')
    assert scale == normalizer.scaling.PRICE_SCALE, \
        f"monthly_boll_ub scale {scale} != PRICE_SCALE {normalizer.scaling.PRICE_SCALE}"


def test_weekly_kdj_scale():
    """weekly_kdj_k should use PERCENT scale (same as daily KDJ)."""
    normalizer = StateNormalizer()
    scale = normalizer.get_column_scale('weekly_kdj_k')
    assert scale == normalizer.scaling.PERCENT_SCALE, \
        f"weekly_kdj_k scale {scale} != PERCENT_SCALE {normalizer.scaling.PERCENT_SCALE}"


def test_weekly_sma_scale():
    """weekly_ma10 should use PRICE scale."""
    normalizer = StateNormalizer()
    scale = normalizer.get_column_scale('weekly_ma10')
    assert scale == normalizer.scaling.PRICE_SCALE, \
        f"weekly_ma10 scale {scale} != PRICE_SCALE {normalizer.scaling.PRICE_SCALE}"


def test_monthly_macd_hist_scale():
    """monthly_macd_hist should use MACD scale."""
    normalizer = StateNormalizer()
    scale = normalizer.get_column_scale('monthly_macd_hist')
    assert scale == normalizer.scaling.MACD_SCALE, \
        f"monthly_macd_hist scale {scale} != MACD_SCALE {normalizer.scaling.MACD_SCALE}"
