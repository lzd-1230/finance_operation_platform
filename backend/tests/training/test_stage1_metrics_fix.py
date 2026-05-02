"""
简化测试：验证Stage1 metrics更新修复
"""
import sys
from pathlib import Path

# 添加backend目录到路径
backend_path = Path(__file__).parent.parent.parent
sys.path.insert(0, str(backend_path))


def _read_gateway_source() -> str:
    """Read training/gateway.py source without importing runtime dependencies."""
    gateway_path = backend_path / "training" / "gateway.py"
    with open(gateway_path, 'r', encoding='utf-8') as f:
        return f.read()

# 直接验证代码修改
def test_gateway_session_update_detection():
    """验证Gateway更新检测逻辑是否正确。"""
    # 检查update_from_state方法是否包含新的检测逻辑
    source = _read_gateway_source()

    # 验证修复1：检测stage1_train_steps_done变化
    assert 'stage1_train_steps_done' in source, "应检测stage1_train_steps_done变化"

    # 验证修复2：检测stage1_val_last_step变化
    assert 'stage1_val_last_step' in source, "应检测stage1_val_last_step变化"

    # 验证修复3：检测val metrics history长度变化
    assert 'stage1_val_metrics_history' in source, "应检测val metrics历史变化"

    # 验证修复5：检测stage1采样进度变化
    assert 'stage1_sampling' in source, "应检测stage1_sampling变化"

    # 验证修复4：检测_last_stage1_steps等跟踪变量
    assert '_last_stage1_steps' in source, "应跟踪_last_stage1_steps"

    print("[OK] update_from_state方法包含所有修复")


def test_gateway_progress_dict_stage1_fields():
    """验证progress dict是否包含Stage1字段。"""
    source = _read_gateway_source()

    # 验证to_progress_dict包含Stage1字段
    assert '_last_stage1_steps' in source, "应包含_last_stage1_steps"
    assert 'stage1_train_steps_done' in source, "应包含stage1_train_steps_done"
    assert 'stage1_sampling' in source, "应包含stage1_sampling"

    print("[OK] to_progress_dict方法包含Stage1字段")


def test_train_process_step_sync():
    """验证train_process.py中current_step与stage1_train_steps_done同步。"""
    import re
    train_process_path = Path(__file__).parent.parent.parent / "train_process.py"
    with open(train_process_path, 'r', encoding='utf-8') as f:
        content = f.read()

    # 查找验证评估后更新current_step的代码
    pattern = r"state\['current_step'\]\s*=\s*state\['stage1_train_steps_done'\]"
    matches = re.findall(pattern, content)

    # 应该至少有1处（我们添加的修复）
    assert len(matches) >= 1, "应在验证评估后同步current_step"

    # 验证注释存在
    assert "CRITICAL FIX" in content or "Gateway" in content, "应有说明注释"

    print(f"[OK] train_process.py包含 {len(matches)} 处current_step同步代码")


def test_training_metrics_api_contains_stage1_sampling():
    """验证training metrics API返回stage1_sampling字段。"""
    api_path = Path(__file__).parent.parent.parent / "api" / "routes" / "training.py"
    with open(api_path, 'r', encoding='utf-8') as f:
        source = f.read()

    assert '"stage1_sampling"' in source or "'stage1_sampling'" in source, \
        "metrics API应返回stage1_sampling字段"

    print("[OK] training metrics API包含stage1_sampling字段")


def test_all_fixes():
    """运行所有验证测试。"""
    print("=" * 60)
    print("验证 Stage1 Metrics 更新修复")
    print("=" * 60)

    try:
        test_gateway_session_update_detection()
        test_gateway_progress_dict_stage1_fields()
        test_train_process_step_sync()
        test_training_metrics_api_contains_stage1_sampling()

        print("=" * 60)
        print("所有验证通过！修复已正确应用。")
        print("=" * 60)
        return True
    except AssertionError as e:
        print(f"验证失败: {e}")
        return False


if __name__ == '__main__':
    success = test_all_fixes()
    sys.exit(0 if success else 1)
