"""
LLM Action解析功能单元测试

测试场景：
1. 标准JSON格式（action在前）
2. 字段顺序相反（reasoning在前）
3. 包含</think>标签的深度思考模型输出
4. JSON不完整但包含action数字
5. 完全无法解析的异常输出
"""

import pytest
from agents.llm.client import LLMClient
from core.config import LLMConfig


class TestActionParsing:
    """测试LLM响应解析的各种场景"""

    @pytest.fixture
    def client(self):
        """创建LLM客户端实例"""
        config = LLMConfig(api_key="test_key")
        return LLMClient(config)

    def test_standard_json_action_first(self, client):
        """测试标准JSON格式（action在前）"""
        content = '''
{
  "action": 0.4,
  "reasoning": "技术指标显示买入信号，建议买入0.4仓位"
}
'''
        action, reasoning = client._parse_action_response(content)

        assert action == 0.4, "应正确解析action=0.4"
        assert "买入" in reasoning, "应保存reasoning文本"
        assert "0.4" not in str(action) or action == 0.4, "action应为数值类型"

    def test_reversed_field_order(self, client):
        """测试字段顺序相反（reasoning在前）"""
        content = '''
{
  "reasoning": "技术指标显示买入信号，建议买入0.4仓位",
  "action": 0.4
}
'''
        action, reasoning = client._parse_action_response(content)

        assert action == 0.4, "应正确解析action=0.4（即使reasoning在前）"
        assert "买入" in reasoning, "应保存reasoning文本"

    def test_think_tag_format(self, client):
        """测试包含</think>标签的深度思考模型输出"""
        content = '''
<think>
这是内部思考过程，市场分析...
MACD金叉，RSI超卖，建议买入
</think>
{
  "action": 0.6,
  "reasoning": "综合分析建议买入0.6仓位"
}
'''
        action, reasoning = client._parse_action_response(content)

        assert action == 0.6, "应从</think>后提取action=0.6"
        assert "买入" in reasoning, "应保存reasoning文本"

    def test_incomplete_json_with_action(self, client):
        """测试JSON不完整但包含action数字"""
        content = '''
根据技术分析，我的决策如下：
{
  "action": 0.8,
  "reasoning": "强烈买入信号
'''  # 注意：JSON不完整（缺少闭合括号）

        action, reasoning = client._parse_action_response(content)

        # 策略5应该能提取到action=0.8
        assert action == 0.8, "应通过策略5提取到action=0.8"
        # 当JSON不完整时，reasoning应保存完整content
        assert "技术分析" in reasoning, "应保存完整content作为reasoning"

    def test_completely_invalid_output(self, client):
        """测试完全无法解析的异常输出"""
        content = "这是一个完全不包含JSON的文本回复"

        action, reasoning = client._parse_action_response(content)

        assert action == 0.0, "解析失败应返回默认值0.0"
        assert reasoning == content, "应保存完整content而非截断"
        assert client.get_last_output_meta()["parse_status"] == "fallback_default"

    def test_action_clamping(self, client):
        """测试action值裁剪到[-1, 1]范围"""
        # 测试超出上界
        content = '{"action": 1.5, "reasoning": "测试"}'
        action, _ = client._parse_action_response(content)
        assert action == 1.0, "action应裁剪到1.0"

        # 测试超出下界
        content = '{"action": -2.0, "reasoning": "测试"}'
        action, _ = client._parse_action_response(content)
        assert action == -1.0, "action应裁剪到-1.0"

    def test_nested_reasoning_json(self, client):
        """测试reasoning字段包含嵌套JSON"""
        content = '''
{
  "action": 0.5,
  "reasoning": "市场状态分析: {\"trend\": \"上涨\", \"risk\": \"低\"}, 建议买入"
}
'''
        action, reasoning = client._parse_action_response(content)

        assert action == 0.5, "应正确解析action=0.5"
        assert "trend" in reasoning, "应保存包含嵌套JSON的reasoning"

    def test_real_world_failure_case(self, client):
        """测试用户报告的真实失败案例"""
        # 模拟用户遇到的问题：LLM返回了完整JSON，但被错误解析为0
        content = '''
{
  "reasoning": "当前市场处于主升浪突破状态，技术指标显示：\n- MACD金叉\n- RSI=65\n- 成交量放大\n建议满仓买入",
  "action": 0.4
}
'''
        action, reasoning = client._parse_action_response(content)

        assert action == 0.4, "应正确解析action=0.4（真实失败案例修复）"
        assert "满仓买入" in reasoning, "应保存完整reasoning"
        assert action != 0.0, "不应返回默认值0.0"

    def test_parse_success_detection(self, client):
        """测试解析成功/失败的检测"""
        # 成功案例
        valid_content = '{"action": 0.3, "reasoning": "测试"}'
        action, reasoning = client._parse_action_response(valid_content)

        # 如果action!=0.0或reasoning包含有效内容，则认为解析成功
        parse_success = (action != 0.0 or "测试" in reasoning)
        assert parse_success, "有效JSON应标记为解析成功"

        # 失败案例
        invalid_content = "完全无效的文本"
        action, reasoning = client._parse_action_response(invalid_content)

        # action=0且reasoning=原始content，表示解析失败
        parse_success = not (action == 0.0 and reasoning == invalid_content)
        assert not parse_success, "无效文本应标记为解析失败"

    def test_action_only_parse_status_is_marked(self, client):
        """测试非完整JSON的action提取会被标记为降级解析"""
        content = '模型输出不完整，但包含 "action": 0.8'

        action, reasoning = client._parse_action_response(content)

        assert action == 0.8
        assert reasoning == content
        assert client.get_last_output_meta()["parse_status"] == "action_only_regex"


class TestReasoningPreservation:
    """测试reasoning完整保存（不截断）"""

    @pytest.fixture
    def client(self):
        config = LLMConfig(api_key="test_key")
        return LLMClient(config)

    def test_long_reasoning_not_truncated(self, client):
        """测试长reasoning不被截断"""
        # 生成一个超过200字符的reasoning
        long_reasoning = "这是一个很长的推理文本，" * 50  # ~500字符
        content = f'{{"action": 0.5, "reasoning": "{long_reasoning}"}}'

        action, reasoning = client._parse_action_response(content)

        assert len(reasoning) > 200, "reasoning应保存完整，不截断至200字符"
        assert "很长的推理文本" in reasoning, "应保存完整reasoning内容"

    def test_failed_parse_saves_full_content(self, client):
        """测试解析失败时保存完整content"""
        # 创建一个长文本（超过200字符）
        long_content = "LLM返回了一个非常长的文本响应，" * 20  # ~300字符

        action, reasoning = client._parse_action_response(long_content)

        assert action == 0.0, "解析失败应返回0.0"
        assert reasoning == long_content, "应保存完整content而非截断"
        assert len(reasoning) > 200, "不应截断至200字符"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
