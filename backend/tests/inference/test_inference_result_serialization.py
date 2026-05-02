"""
Test for InferenceResult JSON serialization.

验证 InferenceResult 对象的 action 和 uncertainty 字段为 Python float 类型，
确保可以被 json.dumps() 正确序列化。
"""

import json
import numpy as np
import pytest
from dataclasses import dataclass

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from core.inference_helper import InferenceResult


class TestInferenceResultSerialization:
    """测试 InferenceResult 的 JSON 序列化功能"""

    def test_action_is_python_float(self):
        """验证 InferenceResult.action 是 Python float 类型"""
        # 创建 InferenceResult 时传入 Python float
        result = InferenceResult(
            action=0.5,
            original_action=0.6,
            action_type="buy",
            action_description="买入 50% 仓位",
            action_percentage=50,
            uncertainty=0.1,
            confidence_level="high",
            confidence_note="测试"
        )

        assert isinstance(result.action, float), f"action 应该是 Python float，实际是 {type(result.action)}"
        assert not isinstance(result.action, (np.floating, np.float64, np.float32)), \
            f"action 不应该是 numpy 浮点类型，实际是 {type(result.action)}"

    def test_uncertainty_is_python_float(self):
        """验证 InferenceResult.uncertainty 是 Python float 类型"""
        result = InferenceResult(
            action=0.5,
            original_action=0.6,
            action_type="buy",
            action_description="买入 50% 仓位",
            action_percentage=50,
            uncertainty=0.2,
            confidence_level="high",
            confidence_note="测试"
        )

        assert isinstance(result.uncertainty, float), \
            f"uncertainty 应该是 Python float，实际是 {type(result.uncertainty)}"
        assert not isinstance(result.uncertainty, (np.floating, np.float64, np.float32)), \
            f"uncertainty 不应该是 numpy 浮点类型，实际是 {type(result.uncertainty)}"

    def test_to_dict_json_serializable(self):
        """验证 InferenceResult.to_dict() 返回的值可以被 json.dumps() 序列化"""
        result = InferenceResult(
            action=0.75,
            original_action=0.8,
            action_type="sell",
            action_description="卖出 75% 仓位",
            action_percentage=75,
            uncertainty=0.15,
            confidence_level="high",
            confidence_note="模型对此决策具有高置信度"
        )

        result_dict = result.to_dict()

        # 验证可以 JSON 序列化
        try:
            json_str = json.dumps(result_dict)
            assert isinstance(json_str, str)
        except (TypeError, ValueError) as e:
            pytest.fail(f"InferenceResult.to_dict() 结果无法 JSON 序列化: {e}")

    def test_to_dict_action_type(self):
        """验证 to_dict() 中所有字段类型"""
        result = InferenceResult(
            action=-0.3,
            original_action=-0.5,
            action_type="sell",
            action_description="卖出 30% 仓位",
            action_percentage=30,
            uncertainty=0.0,
            confidence_level="high",
            confidence_note=""
        )

        result_dict = result.to_dict()

        # 验证字段类型
        assert isinstance(result_dict["action"], (int, float)), \
            f"action 应该是数值类型，实际是 {type(result_dict['action'])}"
        assert isinstance(result_dict["original_action"], (int, float)), \
            f"original_action 应该是数值类型，实际是 {type(result_dict['original_action'])}"
        assert isinstance(result_dict["uncertainty"], (int, float)), \
            f"uncertainty 应该是数值类型，实际是 {type(result_dict['uncertainty'])}"

        # 验证 JSON 序列化
        json.dumps(result_dict)

    def test_inference_result_with_numpy_values(self):
        """
        测试当传入 numpy 值时，InferenceResult 仍能正确处理。
        注意：实际使用中应该在 inference_helper.infer() 中将 numpy 转为 Python float。
        """
        # 模拟 numpy float64 值
        numpy_action = np.float64(0.5)
        numpy_uncertainty = np.float64(0.1)

        # 手动转换后创建对象
        action = float(numpy_action)
        uncertainty = float(numpy_uncertainty)

        result = InferenceResult(
            action=action,
            original_action=action,
            action_type="hold",
            action_description="持仓观望",
            action_percentage=0,
            uncertainty=uncertainty,
            confidence_level="high",
            confidence_note="测试"
        )

        # 验证转换成功
        assert isinstance(result.action, float)
        assert isinstance(result.uncertainty, float)
        assert isinstance(result.original_action, float)

        # 验证可序列化
        json.dumps(result.to_dict())


class TestInferenceResultEdgeCases:
    """测试 InferenceResult 边界情况"""

    def test_action_zero(self):
        """测试 action 为 0 的情况"""
        result = InferenceResult(
            action=0.0,
            original_action=0.0,
            action_type="hold",
            action_description="持仓观望",
            action_percentage=0,
            uncertainty=0.0,
            confidence_level="high",
            confidence_note=""
        )

        assert isinstance(result.action, float)
        json.dumps(result.to_dict())

    def test_action_boundary_values(self):
        """测试 action 边界值 -1 和 1"""
        for action_val in [-1.0, 1.0]:
            result = InferenceResult(
                action=action_val,
                original_action=action_val,
                action_type="buy" if action_val > 0 else "sell",
                action_description="测试",
                action_percentage=int(abs(action_val) * 100),
                uncertainty=0.99,
                confidence_level="low",
                confidence_note=""
            )

            assert isinstance(result.action, float)
            assert isinstance(result.uncertainty, float)
            json.dumps(result.to_dict())

    def test_uncertainty_boundary_values(self):
        """测试 uncertainty 边界值 0 和 1"""
        for uncertainty_val in [0.0, 1.0]:
            result = InferenceResult(
                action=0.5,
                original_action=0.5,
                action_type="buy",
                action_description="测试",
                action_percentage=50,
                uncertainty=uncertainty_val,
                confidence_level="high" if uncertainty_val < 0.2 else "low",
                confidence_note=""
            )

            assert isinstance(result.uncertainty, float)
            json.dumps(result.to_dict())
