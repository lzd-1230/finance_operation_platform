"""
Judge LLM JSON 解析测试 - 格式异常
测试 _parse_judge_response 函数处理各种异常 JSON 格式的能力
"""
import json
import re
import sys
sys.path.insert(0, 'backend')

# 设置输出编码
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

from prompt_tuning.judge import _parse_judge_response


def test_valid_json():
    """测试 1: 正常的 JSON 格式"""
    response = '{"analysis": "测试分析", "new_prompt": "新的prompt内容"}'
    result = _parse_judge_response(response)
    assert result["new_prompt"] == "新的prompt内容", f"Expected '新的prompt内容', got {result['new_prompt']}"
    print("[PASS] 测试1: 正常JSON格式 - 通过")


def test_json_with_markdown():
    """测试 2: Markdown 代码块格式"""
    response = '''```json
{
  "analysis": "测试分析",
  "new_prompt": "新的prompt内容"
}
```'''
    result = _parse_judge_response(response)
    assert result["new_prompt"] == "新的prompt内容", f"Expected '新的prompt内容', got {result['new_prompt']}"
    print("[PASS] 测试2: Markdown代码块格式 - 通过")


def test_full_width_quotes():
    """测试 3: 全角引号格式 (常见问题)"""
    # LLM 可能会输出全角引号
    response = '{"analysis": "测试分析", "new_prompt": "「新的prompt内容」"}'
    result = _parse_judge_response(response)
    print(f"  全角引号测试结果: {result}")
    if result["new_prompt"] == "「新的prompt内容」":
        print("[PASS] 测试3: 全角引号格式 - 通过 (当前实现已支持)")
    else:
        print(f"[FAIL] 测试3: 全角引号格式 - 失败 (期望「新的prompt内容」, 得到 {result['new_prompt']})")
        raise AssertionError("Full width quotes test failed")


def test_special_characters():
    """测试 4: 特殊字符 (换行, 制表符等)"""
    response = '{"analysis": "测试\\n分析", "new_prompt": "新的\\tprompt\\n内容"}'
    result = _parse_judge_response(response)
    if result["new_prompt"]:
        print("[PASS] 测试4: 特殊字符格式 - 通过")
    else:
        print("[FAIL] 测试4: 特殊字符格式 - 失败")
        raise AssertionError("Special characters test failed")


def test_unclosed_braces():
    """测试 5: 未闭合的大括号"""
    response = '{"analysis": "测试分析", "new_prompt": "新的prompt内容"'
    result = _parse_judge_response(response)
    print(f"  未闭合括号测试结果: {result}")
    if result["new_prompt"] == "新的prompt内容":
        print("[PASS] 测试5: 未闭合大括号 - 通过")
    else:
        print(f"[FAIL] 测试5: 未闭合大括号 - 失败 (期望 '新的prompt内容', 得到 '{result['new_prompt']}')")
        raise AssertionError("Unclosed braces test failed")


def test_truncated_json():
    """测试 6: 截断的 JSON (max_tokens 不足)"""
    # 模拟被截断的 JSON - 缺少结尾的 }
    response = '{"analysis": "测试分析这是一个很长的分析内容需要超过一定长度", "new_prompt": "新的prompt内容需要足够长来模'
    result = _parse_judge_response(response)
    print(f"  截断JSON测试结果: {result}")
    if result["new_prompt"]:
        print("[PASS] 测试6: 截断JSON - 通过")
    else:
        print("[FAIL] 测试6: 截断JSON - 失败")
        raise AssertionError("Truncated JSON test failed")


def test_nested_json_string():
    """测试 7: 嵌套的 JSON 字符串"""
    # 模拟 LLM 输出嵌套的 JSON 字符串
    response = '{"analysis": "测试分析", "new_prompt": "{\\"role\\": \\"You are a trader\\", \\"content\\": \\"trade now\\"}"}'
    result = _parse_judge_response(response)
    print(f"  嵌套JSON测试结果: {result}")
    if result["new_prompt"]:
        print("[PASS] 测试7: 嵌套JSON字符串 - 通过")
    else:
        print("[FAIL] 测试7: 嵌套JSON字符串 - 失败")
        raise AssertionError("Nested JSON test failed")


def test_only_action_no_prompt():
    """测试 8: 只有 action 没有 new_prompt"""
    response = '{"action": 0.5, "reasoning": "买入信号"}'
    result = _parse_judge_response(response)
    if not result["new_prompt"]:
        print("[PASS] 测试8: 无new_prompt字段 - 正确返回空 (因为缺少必需字段)")
    else:
        print(f"[WARN] 测试8: 无new_prompt字段 - 意外返回 {result['new_prompt']}")


def test_real_judge_output():
    """测试 9: 模拟真实的 Judge LLM 输出 (从 08908c74 session)"""
    # 这是一个更真实的测试用例，模拟 LLM 实际输出
    # 基于 session 08908c74 的分析，工具调用成功后 LLM 应该返回 JSON

    # 场景1: 正常的优化建议
    response1 = '''{"analysis": "当前prompt在处理震荡行情时表现不佳，建议增加对State D的判断逻辑", "new_prompt": "# Role\n你是..."}'''
    result1 = _parse_judge_response(response1)
    print(f"  真实场景1: {bool(result1['new_prompt'])}")

    # 场景2: 包含工具调用结果摘要
    response2 = '''基于回测数据分析：
- 平均超额收益: -11.23%
- 最大回撤: 8.54%
- 表现最差的日期集中在2024-05-附近

{"analysis": "需要优化卖出策略", "new_prompt": "# Role\n你是..."}'''
    result2 = _parse_judge_response(response2)
    print(f"  真实场景2: {bool(result2['new_prompt'])}")

    if result1["new_prompt"] and result2["new_prompt"]:
        print("[PASS] 测试9: 真实Judge输出 - 通过")
    else:
        print("[FAIL] 测试9: 真实Judge输出 - 部分失败")
        raise AssertionError("Real judge output test failed")


def main():
    print("=" * 60)
    print("Judge LLM JSON 解析测试 - 格式异常")
    print("=" * 60)

    tests = [
        test_valid_json,
        test_json_with_markdown,
        test_full_width_quotes,
        test_special_characters,
        test_unclosed_braces,
        test_truncated_json,
        test_nested_json_string,
        test_only_action_no_prompt,
        test_real_judge_output,
    ]

    passed = 0
    failed = 0

    for test in tests:
        try:
            test()
            passed += 1
        except Exception as e:
            print(f"[ERROR] {test.__name__}: {e}")
            failed += 1

    print("=" * 60)
    print(f"测试结果: {passed} 通过, {failed} 失败")
    print("=" * 60)

    # 总结发现
    print("\n=== 问题总结 ===")
    if failed > 0:
        print("发现JSON解析问题，可能导致 'JSON解析失败' 错误:")
        print("1. 未闭合的大括号 - 当前解析器无法恢复")
        print("2. 截断的JSON - 当前解析器无法恢复")
    else:
        print("所有测试通过!")

    return failed == 0


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
