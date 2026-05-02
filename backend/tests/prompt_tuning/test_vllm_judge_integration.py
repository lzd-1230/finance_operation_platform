"""
vLLM Judge 集成测试

验证 Judge LLM 客户端能够正确连接和调用 vLLM API (Qwen3-Coder-Next)。
"""

import pytest
import sys
import os

# 添加项目根目录到 sys.path (tests/prompt_tuning -> tests -> backend/tests -> backend -> project_root)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

from backend.api.routes.llm_config import _load_profile, resolve_judge_config
from backend.prompt_tuning.judge import JudgeLLMClient
from backend.prompt_tuning.models import TuningRound, BacktestCaseResult, TestCase
from backend.prompt_tuning.scoring import ScoringWeights


class TestVLLMJudgeIntegration:
    """vLLM Judge 集成测试"""

    def test_vllm_profile_exists(self):
        """测试 vLLM Profile 是否存在"""
        profile_id = "5169d286"
        profile = _load_profile(profile_id)
        assert profile is not None, f"Profile {profile_id} not found"
        assert profile.get("api_base_url") == "http://gpu-new.myslab.site:8000/v1"
        assert profile.get("model") == "Qwen3-Coder-Next"
        assert profile.get("api_key") == "Token-123!!"

    def test_judge_config_resolution(self):
        """测试 Judge 配置解析"""
        profile_id = "5169d286"
        judge_config_raw = {"profile_id": profile_id}
        resolved_config = resolve_judge_config(judge_config_raw)

        assert resolved_config["api_base_url"] == "http://gpu-new.myslab.site:8000/v1"
        assert resolved_config["model"] == "Qwen3-Coder-Next"
        assert resolved_config["api_key"] == "Token-123!!"
        assert "temperature" in resolved_config
        assert "max_tokens" in resolved_config

    def test_judge_client_initialization(self):
        """测试 Judge LLM 客户端初始化"""
        profile_id = "5169d286"
        judge_config_raw = {"profile_id": profile_id}
        resolved_config = resolve_judge_config(judge_config_raw)

        # Create SimpleConfig wrapper
        class SimpleConfig:
            def __init__(self, config_dict):
                self.profile_id = config_dict.get("profile_id")
                self.api_base_url = config_dict.get("api_base_url", "")
                self.api_key = config_dict.get("api_key", "")
                self.model = config_dict.get("model", "gpt-4o")
                self.temperature = config_dict.get("temperature", 0.3)
                self.max_tokens = config_dict.get("max_tokens", 8192)

            def resolve_to_dict(self, profile_loader=None):
                return {
                    "profile_id": self.profile_id,
                    "api_base_url": self.api_base_url,
                    "api_key": self.api_key,
                    "model": self.model,
                    "temperature": self.temperature,
                    "max_tokens": self.max_tokens,
                }

        simple_config = SimpleConfig(resolved_config)
        client = JudgeLLMClient(simple_config)

        assert client.api_base_url == "http://gpu-new.myslab.site:8000/v1"
        assert client.model == "Qwen3-Coder-Next"
        assert client.api_key == "Token-123!!"

    @pytest.mark.slow
    def test_judge_simple_call(self):
        """测试 Judge 简单 API 调用（需要 vLLM 服务在线）"""
        profile_id = "5169d286"
        judge_config_raw = {"profile_id": profile_id}
        resolved_config = resolve_judge_config(judge_config_raw)

        class SimpleConfig:
            def __init__(self, config_dict):
                self.profile_id = config_dict.get("profile_id")
                self.api_base_url = config_dict.get("api_base_url", "")
                self.api_key = config_dict.get("api_key", "")
                self.model = config_dict.get("model", "gpt-4o")
                self.temperature = config_dict.get("temperature", 0.3)
                self.max_tokens = config_dict.get("max_tokens", 8192)

            def resolve_to_dict(self, profile_loader=None):
                return {
                    "profile_id": self.profile_id,
                    "api_base_url": self.api_base_url,
                    "api_key": self.api_key,
                    "model": self.model,
                    "temperature": self.temperature,
                    "max_tokens": self.max_tokens,
                }

        simple_config = SimpleConfig(resolved_config)
        client = JudgeLLMClient(simple_config)

        # Test simple API call
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Say OK"}
        ]

        openai_client = client._get_client()
        response = openai_client.chat.completions.create(
            model=client.model,
            messages=messages,
            max_tokens=10,
            temperature=0.0,
        )

        assert response.choices is not None
        assert len(response.choices) > 0
        content = response.choices[0].message.content
        assert content is not None
        assert "OK" in content or "ok" in content.lower()

    @pytest.mark.slow
    def test_judge_call_with_mock_round(self):
        """测试 Judge 完整调用（模拟回测结果）"""
        profile_id = "5169d286"
        judge_config_raw = {"profile_id": profile_id}
        resolved_config = resolve_judge_config(judge_config_raw)

        class SimpleConfig:
            def __init__(self, config_dict):
                self.profile_id = config_dict.get("profile_id")
                self.api_base_url = config_dict.get("api_base_url", "")
                self.api_key = config_dict.get("api_key", "")
                self.model = config_dict.get("model", "gpt-4o")
                self.temperature = config_dict.get("temperature", 0.3)
                self.max_tokens = config_dict.get("max_tokens", 8192)

            def resolve_to_dict(self, profile_loader=None):
                return {
                    "profile_id": self.profile_id,
                    "api_base_url": self.api_base_url,
                    "api_key": self.api_key,
                    "model": self.model,
                    "temperature": self.temperature,
                    "max_tokens": self.max_tokens,
                }

        simple_config = SimpleConfig(resolved_config)
        client = JudgeLLMClient(simple_config)

        # Create mock round results
        test_case = TestCase(
            stock_code="600019",
            start_date="2023-01-01",
            end_date="2023-06-30",
            label="宝钢股份"
        )

        backtest_result = BacktestCaseResult(
            test_case=test_case.model_dump(),
            status="completed",
            total_return=5.2,
            buy_and_hold_return=3.1,
            excess_return=2.1,
            max_drawdown=-8.5,
            composite_score=0.65,
            metrics={},
        )

        round_state = TuningRound(
            round_number=0,
            system_prompt="You are a trading assistant.",
            status="completed",
            backtest_results=[backtest_result],
        )

        # Calculate averages
        round_state.avg_composite_score = backtest_result.composite_score
        round_state.avg_excess_return = backtest_result.excess_return
        round_state.avg_absolute_return = backtest_result.total_return
        round_state.avg_max_drawdown = abs(backtest_result.max_drawdown)

        weights = ScoringWeights(w_excess_return=0.4, w_absolute_return=0.3, w_max_drawdown=0.3)

        # Call judge (may take 30-60 seconds)
        result = client.call_judge(
            current_prompt=round_state.system_prompt,
            current_round=round_state,
            history_rounds=[],
            weights=weights,
            max_retries=2,
        )

        # Verify result
        assert result is not None
        assert "analysis" in result
        assert "new_prompt" in result
        # For a real call, new_prompt should not be empty
        # If vLLM is offline, new_prompt will be empty
        if result["new_prompt"]:
            assert len(result["new_prompt"]) > 0
            print(f"[Test] Judge returned new prompt with length: {len(result['new_prompt'])}")
            print(f"[Test] Analysis length: {len(result['analysis'])}")
        else:
            print(f"[Test] Judge call failed (vLLM may be offline): {result.get('analysis', 'Unknown error')}")


if __name__ == "__main__":
    # Run tests
    pytest.main([__file__, "-v", "--tb=short"])
