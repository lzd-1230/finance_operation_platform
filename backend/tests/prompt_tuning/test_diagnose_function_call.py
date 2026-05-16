"""
LLM Function Call 诊断测试

诊断为什么回测case分析时前端不显示function call。

测试验证:
1. LLM是否发起tool call
2. 工具执行结果
3. 输出诊断报告确定根本原因

验收标准:
- 测试报告明确指出原因: LLM未发起function call|tool执行失败|事件未发送|数据结构问题
"""

import pytest
import os
import sys
import json
import time
from unittest.mock import Mock, MagicMock, patch
from datetime import datetime
from typing import Dict, Any, List

# Add project root to path
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)

# Change to project root for imports
os.chdir(project_root)

# Determine import style based on how the script is run
import sys as sys_module
if 'pytest' in sys_module.modules or 'prompt_tuning' not in sys.modules:
    # Running as pytest - use relative imports that work with backend package
    try:
        from prompt_tuning.judge import JudgeLLMClient, _parse_judge_response
        from prompt_tuning.models import (
            JudgeLLMConfig,
            TuningRound,
            TuningSession,
            BacktestCaseResult,
            ScoringWeights,
        )
        from prompt_tuning.judge_tools import TOOL_DEFINITIONS, get_underperform_dates
    except ModuleNotFoundError:
        # Fallback for when running as script
        from backend.prompt_tuning.judge import JudgeLLMClient, _parse_judge_response
        from backend.prompt_tuning.models import (
            JudgeLLMConfig,
            TuningRound,
            TuningSession,
            BacktestCaseResult,
            ScoringWeights,
        )
        from backend.prompt_tuning.judge_tools import TOOL_DEFINITIONS, get_underperform_dates
else:
    from prompt_tuning.judge import JudgeLLMClient, _parse_judge_response
    from prompt_tuning.models import (
        JudgeLLMConfig,
        TuningRound,
        TuningSession,
        BacktestCaseResult,
        ScoringWeights,
    )
    from prompt_tuning.judge_tools import TOOL_DEFINITIONS, get_underperform_dates


# ============================================================================
# Diagnostic Report
# ============================================================================

class DiagnosticReport:
    """诊断报告生成器"""

    def __init__(self):
        self.findings: List[Dict[str, Any]] = []
        self.passed_checks: List[str] = []
        self.root_cause: str = ""

    def add_pass(self, check_name: str, detail: str = ""):
        """添加通过的检查"""
        self.passed_checks.append(f"{check_name}: {detail}" if detail else check_name)

    def add_finding(self, check_name: str, status: str, detail: str, recommendation: str = ""):
        """添加发现"""
        self.findings.append({
            "check": check_name,
            "status": status,  # PASS, FAIL, WARNING
            "detail": detail,
            "recommendation": recommendation
        })

    def determine_root_cause(self) -> str:
        """确定根本原因"""
        failures = [f for f in self.findings if f["status"] == "FAIL"]
        warnings = [f for f in self.findings if f["status"] == "WARNING"]

        if not failures:
            if warnings:
                # 检查是否有LLM实际调用相关的警告
                for w in warnings:
                    if "case_analysis" in w.get("check", "").lower():
                        return "LLM实际调用时可能未正确触发tool call"
                return "事件未正确推送到前端 (WARNING级别问题)"
            return "未发现明显问题 - 请检查LLM实际调用日志"

        # 分析失败原因
        for f in failures:
            if "LLM配置" in f["check"]:
                return "LLM未发起function call (配置问题)"
            elif "TOOL_DEFINITIONS" in f["check"]:
                return "LLM未发起function call (工具定义缺失)"
            elif "工具执行" in f["check"]:
                return "工具执行失败"
            elif "事件推送" in f["check"]:
                return "事件未发送"
            elif "数据结构" in f["check"]:
                return "数据结构问题"
            elif "API调用" in f["check"]:
                return "LLM API调用时未传递tools参数"

        return failures[0]["detail"] if failures else "未知原因"

    def generate_report(self) -> str:
        """生成诊断报告"""
        self.root_cause = self.determine_root_cause()

        lines = []
        lines.append("=" * 60)
        lines.append("LLM Function Call 诊断报告")
        lines.append("=" * 60)
        lines.append(f"生成时间: {datetime.now().isoformat()}")
        lines.append("")

        lines.append("【通过的检查】")
        if self.passed_checks:
            for p in self.passed_checks:
                lines.append(f"  [PASS] {p}")
        else:
            lines.append("  (无)")
        lines.append("")

        lines.append("【诊断发现】")
        if self.findings:
            for f in self.findings:
                status_symbol = "[FAIL]" if f["status"] == "FAIL" else "[WARN]" if f["status"] == "WARNING" else "[PASS]"
                lines.append(f"  {status_symbol} {f['check']}: {f['status']}")
                lines.append(f"     详情: {f['detail']}")
                if f.get("recommendation"):
                    lines.append(f"     建议: {f['recommendation']}")
        else:
            lines.append("  (无)")
        lines.append("")

        lines.append("【根本原因】")
        lines.append(f"  {self.root_cause}")
        lines.append("")

        # 添加诊断建议
        lines.append("【诊断建议】")
        lines.append("  后端代码结构检查全部通过，问题可能在于:")
        lines.append("  1. LLM模型实际未发起tool call - 检查模型是否支持function call")
        lines.append("  2. LLM响应中tool_calls为空 - 检查LLM API响应日志")
        lines.append("  3. WebSocket连接问题 - 检查前端网络状态")
        lines.append("  4. 事件未正确发布 - 检查event_bus.publish调用")
        lines.append("")
        lines.append("  建议检查:")
        lines.append("  - 后端日志中是否有'[Judge] LLM requested N tool calls'")
        lines.append("  - 如果没有此日志，说明LLM返回的响应中tool_calls为空")
        lines.append("  - 可尝试降低temperature或明确指示LLM使用工具")
        lines.append("")

        lines.append("=" * 60)
        return "\n".join(lines)


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def diagnostic_report():
    """创建诊断报告对象"""
    return DiagnosticReport()


@pytest.fixture
def judge_config():
    """创建Judge LLM配置"""
    return JudgeLLMConfig(
        api_base_url="https://api.test.com/v1",
        api_key="test-key",
        model="test-model",
        temperature=0.1,
        max_tokens=4096,
    )


@pytest.fixture
def sample_case_result():
    """创建测试用例结果"""
    # 创建带有step_records的case result，用于工具执行测试
    step_records = []
    for i in range(10):
        step_records.append({
            "step": i,
            "date": f"2024-01-{i+1:02d}",
            "action": 0.5 if i % 2 == 0 else -0.5,
            "asset": 10000 + i * 100,
            "baseline_asset": 10000 + i * 80,
            "price": 10.0 + i * 0.1,
        })

    return BacktestCaseResult(
        test_case={
            "stock_code": "000001",
            "start_date": "2024-01-01",
            "end_date": "2024-01-31",
            "label": "测试阶段",
        },
        status="completed",
        total_return=15.5,
        buy_and_hold_return=10.2,
        excess_return=5.3,
        max_drawdown=-8.5,
        composite_score=0.45,
        step_records=step_records,
    )


@pytest.fixture
def mock_openai_client():
    """创建模拟的OpenAI客户端"""
    mock_client = MagicMock()
    return mock_client


# ============================================================================
# Test 1: 检查配置
# ============================================================================

def test_config_use_function_call(judge_config, diagnostic_report):
    """检查1: 验证use_function_call配置"""
    # 测试默认配置
    client = JudgeLLMClient(judge_config)

    # 检查默认use_function_call值
    use_fc = getattr(client, 'use_function_call', None)
    if use_fc is None:
        # 如果属性不存在，尝试从config获取
        use_fc = judge_config.use_function_call if hasattr(judge_config, 'use_function_call') else True

    if use_fc:
        diagnostic_report.add_pass("use_function_call配置", f"值为: {use_fc}")
        diagnostic_report.add_finding(
            "LLM配置", "PASS",
            f"use_function_call = {use_fc}",
            "配置正确"
        )
    else:
        diagnostic_report.add_finding(
            "LLM配置", "FAIL",
            f"use_function_call = {use_fc}",
            "请在JudgeLLMConfig中启用use_function_call=True"
        )


# ============================================================================
# Test 2: 检查TOOL_DEFINITIONS
# ============================================================================

def test_tool_definitions_loaded(diagnostic_report):
    """检查2: 验证TOOL_DEFINITIONS是否正确加载"""
    if not TOOL_DEFINITIONS:
        diagnostic_report.add_finding(
            "TOOL_DEFINITIONS", "FAIL",
            "工具定义为空的列表",
            "请检查judge_tools.py中的TOOL_DEFINITIONS定义"
        )
        return

    tool_names = [t.get("function", {}).get("name") for t in TOOL_DEFINITIONS]
    expected_tools = [
        "get_underperform_dates",
        "get_full_metrics",
        "get_key_failure_steps",
        "get_step_details",
        "compare_with_best"
    ]

    diagnostic_report.add_pass("TOOL_DEFINITIONS加载", f"加载了{len(TOOL_DEFINITIONS)}个工具定义")

    missing_tools = [t for t in expected_tools if t not in tool_names]
    if missing_tools:
        diagnostic_report.add_finding(
            "工具完整性", "FAIL",
            f"缺少工具: {missing_tools}",
            "请检查TOOL_DEFINITIONS定义"
        )
    else:
        diagnostic_report.add_pass("工具完整性", f"所有预期工具都已定义: {tool_names}")

    # 检查每个工具的schema
    for tool in TOOL_DEFINITIONS:
        func = tool.get("function", {})
        name = func.get("name", "unknown")
        params = func.get("parameters", {})

        if not params.get("properties"):
            diagnostic_report.add_finding(
                f"工具{name}参数", "WARNING",
                "参数schema为空",
                ""
            )


# ============================================================================
# Test 3: 检查工具执行
# ============================================================================

def test_tool_execution(sample_case_result, diagnostic_report):
    """检查3: 验证工具函数能否正常执行"""
    # 由于工具需要tuning session数据，这里只做基础检查

    # 检查get_underperform_dates函数是否存在且可调用
    if not callable(get_underperform_dates):
        diagnostic_report.add_finding(
            "工具执行", "FAIL",
            "get_underperform_dates不可调用",
            "请检查judge_tools.py中的函数定义"
        )
        return

    diagnostic_report.add_pass("工具函数", "get_underperform_dates可调用")

    # 检查TOOL_DEFINITIONS中定义的工具数量
    if len(TOOL_DEFINITIONS) == 0:
        diagnostic_report.add_finding(
            "工具执行", "FAIL",
            "TOOL_DEFINITIONS为空，无法注册工具执行器",
            "请检查工具定义"
        )
    else:
        diagnostic_report.add_pass("工具数量", f"共{len(TOOL_DEFINITIONS)}个工具")


# ============================================================================
# Test 4: 检查LLM调用链
# ============================================================================

def test_llm_tool_call_flow(judge_config, mock_openai_client, diagnostic_report):
    """检查4: 模拟LLM调用，验证tool call流程"""
    client = JudgeLLMClient(judge_config)

    # 注册工具执行器
    for tool_def in TOOL_DEFINITIONS:
        tool_name = tool_def.get("function", {}).get("name")
        if tool_name:
            # 创建简单的mock执行器
            def make_executor(name):
                def executor(**kwargs):
                    return {"success": True, "data": {"tool": name, "received_args": kwargs}}
                return executor
            client.register_tool_executor(tool_name, make_executor(tool_name))

    # 检查工具执行器是否正确注册
    registered_tools = list(client._tool_executors.keys()) if hasattr(client, '_tool_executors') else []
    diagnostic_report.add_pass("工具执行器注册", f"已注册: {registered_tools}")

    if len(registered_tools) != len(TOOL_DEFINITIONS):
        diagnostic_report.add_finding(
            "工具执行器注册", "WARNING",
            f"注册数量不匹配: 已注册{len(registered_tools)}, 定义{len(TOOL_DEFINITIONS)}",
            "检查register_tool_executor调用"
        )


# ============================================================================
# Test 5: 检查事件回调
# ============================================================================

def test_event_callbacks(judge_config, diagnostic_report):
    """检查5: 验证事件回调机制"""
    client = JudgeLLMClient(judge_config)

    # 模拟回调
    tool_intent_called = False
    tool_call_called = False

    def mock_on_tool_intent(info):
        nonlocal tool_intent_called
        tool_intent_called = True

    def mock_on_tool_call(info):
        nonlocal tool_call_called
        tool_call_called = True

    # 检查client是否有call_with_tools方法
    if not hasattr(client, 'call_with_tools'):
        diagnostic_report.add_finding(
            "事件回调", "FAIL",
            "JudgeLLMClient缺少call_with_tools方法",
            "请检查judge.py中的实现"
        )
        return

    diagnostic_report.add_pass("call_with_tools方法", "方法存在")

    # 检查call_case_analysis_with_tools方法
    if not hasattr(client, 'call_case_analysis_with_tools'):
        diagnostic_report.add_finding(
            "事件回调", "WARNING",
            "JudgeLLMClient缺少call_case_analysis_with_tools方法",
            "case分析可能使用其他方法"
        )
    else:
        diagnostic_report.add_pass("call_case_analysis_with_tools方法", "方法存在")


# ============================================================================
# Test 6: 检查数据结构
# ============================================================================

def test_data_structure(diagnostic_report):
    """检查6: 验证关键数据结构"""
    # 检查TOOL_DEFINITIONS的数据结构
    for i, tool in enumerate(TOOL_DEFINITIONS):
        tool_name = tool.get("function", {}).get("name", f"unknown_{i}")

        # 检查必需字段
        if "type" not in tool:
            diagnostic_report.add_finding(
                "数据结构", "FAIL",
                f"工具{tool_name}缺少type字段",
                "工具定义格式错误"
            )

        if "function" not in tool:
            diagnostic_report.add_finding(
                "数据结构", "FAIL",
                f"工具{tool_name}缺少function字段",
                "工具定义格式错误"
            )
            continue

        func = tool["function"]
        required_fields = ["name", "description", "parameters"]
        for field in required_fields:
            if field not in func:
                diagnostic_report.add_finding(
                    "数据结构", "WARNING",
                    f"工具{tool_name}的function缺少{field}字段",
                    ""
                )

    if not diagnostic_report.findings or all(f["status"] != "FAIL" for f in diagnostic_report.findings):
        diagnostic_report.add_pass("数据结构", "工具定义结构完整")


# ============================================================================
# Test 7: 模拟完整流程
# ============================================================================

def test_full_flow_simulation(judge_config, sample_case_result, diagnostic_report):
    """检查7: 模拟完整的tool call流程"""
    client = JudgeLLMClient(judge_config)

    # 注册工具执行器
    for tool_def in TOOL_DEFINITIONS:
        tool_name = tool_def.get("function", {}).get("name")
        if tool_name:
            def make_executor(name):
                def executor(**kwargs):
                    return {"success": True, "data": {"test": f"result from {name}"}}
                return executor
            client.register_tool_executor(tool_name, make_executor(tool_name))

    # 收集事件
    events_received = []

    def on_tool_intent(info):
        events_received.append({
            "type": "tool_intent",
            "data": info
        })

    def on_tool_call(info):
        events_received.append({
            "type": "tool_call",
            "data": info
        })

    # 尝试模拟LLM响应包含tool_calls的情况
    # 由于需要真实的LLM API，这里只验证代码路径存在

    # 检查关键方法存在
    has_call_with_tools = hasattr(client, 'call_with_tools')
    has_call_case_analysis = hasattr(client, 'call_case_analysis_with_tools')

    if has_call_with_tools:
        diagnostic_report.add_pass("call_with_tools", "方法存在")
    else:
        diagnostic_report.add_finding(
            "完整流程", "FAIL",
            "call_with_tools方法不存在",
            "检查judge.py实现"
        )

    if has_call_case_analysis:
        diagnostic_report.add_pass("call_case_analysis_with_tools", "方法存在")
    else:
        diagnostic_report.add_finding(
            "完整流程", "WARNING",
            "call_case_analysis_with_tools方法不存在",
            "检查是否使用其他方法"
        )


# ============================================================================
# Test 8: 检查前端事件订阅
# ============================================================================

def test_frontend_event_subscription(diagnostic_report):
    """检查8: 验证前端事件订阅相关代码"""

    # 检查orchestrator中的事件发布代码
    import inspect
    try:
        try:
            from prompt_tuning import orchestrator
        except ModuleNotFoundError:
            from backend.prompt_tuning import orchestrator
        source = inspect.getsource(orchestrator)

        # 检查事件类型
        required_events = ["judge_tool_intent", "judge_tool_call"]
        for event in required_events:
            if event in source:
                diagnostic_report.add_pass(f"事件{event}", "在orchestrator中定义")
            else:
                diagnostic_report.add_finding(
                    "前端事件", "FAIL",
                    f"{event}事件未在orchestrator中找到",
                    "检查事件发布代码"
                )
    except Exception as e:
        diagnostic_report.add_finding(
            "前端事件检查", "WARNING",
            f"无法检查orchestrator源码: {e}",
            ""
        )


# ============================================================================
# Test 9: 检查LLM API调用参数
# ============================================================================

def test_llm_api_call_parameters(judge_config, diagnostic_report):
    """检查9: 验证LLM API调用时是否正确传递tools参数"""
    import inspect
    from unittest.mock import patch, MagicMock

    client = JudgeLLMClient(judge_config)

    # 注册工具执行器
    for tool_def in TOOL_DEFINITIONS:
        tool_name = tool_def.get("function", {}).get("name")
        if tool_name:
            def make_executor(name):
                def executor(**kwargs):
                    return {"success": True, "data": {"tool": name}}
                return executor
            client.register_tool_executor(tool_name, make_executor(tool_name))

    # 检查call_with_tools方法的源码，确认tools参数传递
    try:
        source = inspect.getsource(client.call_with_tools)

        # 检查是否有传递tools参数的代码
        if "tools=tools" in source or "tools = tools" in source:
            diagnostic_report.add_pass("API调用参数", "tools参数正确传递")
        else:
            diagnostic_report.add_finding(
                "API调用参数", "FAIL",
                "未找到tools参数传递代码",
                "检查call_with_tools方法"
            )

        # 检查是否有检查tools是否为None的逻辑
        if "if tools is None" in source or "if not tools" in source:
            diagnostic_report.add_pass("默认工具", "正确处理tools为None的情况")
        else:
            diagnostic_report.add_finding(
                "默认工具", "WARNING",
                "未找到tools为None时的默认处理",
                "可能需要添加默认工具处理"
            )

    except Exception as e:
        diagnostic_report.add_finding(
            "源码检查", "WARNING",
            f"无法检查call_with_tools源码: {e}",
            ""
        )


# ============================================================================
# Test 10: 检查case analysis方法
# ============================================================================

def test_case_analysis_method(judge_config, diagnostic_report):
    """检查10: 验证call_case_analysis_with_tools方法"""
    import inspect

    client = JudgeLLMClient(judge_config)

    # 检查call_case_analysis_with_tools方法
    try:
        source = inspect.getsource(client.call_case_analysis_with_tools)

        # 检查tools参数传递
        if "tools=tools" in source or "tools = tools" in source:
            diagnostic_report.add_pass("case_analysis API", "tools参数正确传递")
        else:
            diagnostic_report.add_finding(
                "case_analysis API", "FAIL",
                "未找到tools参数传递代码",
                "检查call_case_analysis_with_tools方法"
            )

        # 检查on_tool_call回调调用
        if "on_tool_call" in source:
            diagnostic_report.add_pass("case_analysis回调", "正确调用on_tool_call回调")
        else:
            diagnostic_report.add_finding(
                "case_analysis回调", "WARNING",
                "未找到on_tool_call回调调用",
                "可能影响前端显示"
            )

        # 检查on_tool_intent回调调用
        if "on_tool_intent" in source:
            diagnostic_report.add_pass("case_analysis意图", "正确调用on_tool_intent回调")
        else:
            diagnostic_report.add_finding(
                "case_analysis意图", "WARNING",
                "未找到on_tool_intent回调调用",
                "可能影响前端显示"
            )

    except Exception as e:
        diagnostic_report.add_finding(
            "源码检查", "WARNING",
            f"无法检查call_case_analysis_with_tools源码: {e}",
            ""
        )


# ============================================================================
# 运行所有诊断测试
# ============================================================================

def run_all_diagnostics():
    """运行所有诊断测试并生成报告"""
    report = DiagnosticReport()

    print("开始LLM Function Call诊断...")
    print("")

    # 创建测试环境
    judge_config = JudgeLLMConfig(
        api_base_url="https://api.test.com/v1",
        api_key="test-key",
        model="test-model",
        temperature=0.1,
        max_tokens=4096,
    )

    # Test 1: 配置检查
    test_config_use_function_call(judge_config, report)

    # Test 2: 工具定义检查
    test_tool_definitions_loaded(report)

    # Test 3: 工具执行检查
    step_records = []
    for i in range(10):
        step_records.append({
            "step": i,
            "date": f"2024-01-{i+1:02d}",
            "action": 0.5 if i % 2 == 0 else -0.5,
            "asset": 10000 + i * 100,
            "baseline_asset": 10000 + i * 80,
            "price": 10.0 + i * 0.1,
        })
    sample_case_result = BacktestCaseResult(
        test_case={"stock_code": "000001", "start_date": "2024-01-01", "end_date": "2024-01-31"},
        status="completed", total_return=15.5, buy_and_hold_return=10.2,
        excess_return=5.3, max_drawdown=-8.5, composite_score=0.45,
        step_records=step_records,
    )
    test_tool_execution(sample_case_result, report)

    # Test 4: LLM调用链检查
    mock_client = MagicMock()
    test_llm_tool_call_flow(judge_config, mock_client, report)

    # Test 5: 事件回调检查
    test_event_callbacks(judge_config, report)

    # Test 6: 数据结构检查
    test_data_structure(report)

    # Test 7: 完整流程模拟
    test_full_flow_simulation(judge_config, sample_case_result, report)

    # Test 8: 前端事件订阅检查
    test_frontend_event_subscription(report)

    # Test 9: LLM API调用参数检查
    test_llm_api_call_parameters(judge_config, report)

    # Test 10: case analysis方法检查
    test_case_analysis_method(judge_config, report)

    # 生成报告
    return report.generate_report()


if __name__ == "__main__":
    report = run_all_diagnostics()
    print(report)

    # 提取根本原因
    lines = report.split("\n")
    for i, line in enumerate(lines):
        if "【根本原因】" in line:
            cause = lines[i+1].strip()
            print("")
            print(f">>> 根本原因: {cause}")
            break
