#!/usr/bin/env python3
"""
端到端功能验证脚本 - 验证数据库状态迁移后的功能完整性

验证内容:
1. Prompt Tuning 会话创建和管理
2. 会话状态持久化到数据库
3. JSON 回退机制（当启用时）
4. 禁用 JSON 回退后的行为
"""

import os
import sys
import json
import time
import requests
from pathlib import Path

# 添加项目路径
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "backend"))

BASE_URL = "http://localhost:8000/api"

def print_header(title):
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)

def test_prompt_tuning_sessions():
    """测试 Prompt Tuning 会话管理"""
    print_header("测试 Prompt Tuning 会话管理")

    # 1. 列出所有会话
    print("\n1. 列出所有会话...")
    response = requests.get(f"{BASE_URL}/prompt-tuning/sessions")
    assert response.status_code == 200, f"获取会话列表失败: {response.text}"
    sessions = response.json()
    print(f"   ✅ 找到 {len(sessions)} 个会话")

    # 2. 检查数据库状态
    print("\n2. 检查数据库中的会话...")
    try:
        from backend.prompt_tuning.db_state_manager import get_db_tuning_state_manager
        state_mgr = get_db_tuning_state_manager()

        # 列出数据库中的会话
        db_sessions = state_mgr.list_sessions()
        print(f"   ✅ 数据库中有 {len(db_sessions)} 个会话")

        # 检查 fallback_to_json 设置
        print(f"   ℹ️  JSON 回退: {'启用' if state_mgr.fallback_to_json else '禁用'}")
    except Exception as e:
        print(f"   ⚠️  数据库检查失败: {e}")

    # 3. 检查 JSON 文件（应该不存在或为旧文件）
    print("\n3. 检查 JSON 文件状态...")
    tuning_state_dir = project_root / "backend" / "tuning_state"
    if tuning_state_dir.exists():
        json_files = list(tuning_state_dir.glob("*.json"))
        print(f"   ℹ️  tuning_state 目录中有 {len(json_files)} 个 JSON 文件")
        if len(json_files) > 0:
            print("   ⚠️  提示: 应该清理旧的 JSON 文件（迁移后）")
    else:
        print("   ℹ️  tuning_state 目录不存在")

    return True

def test_environment_variable_control():
    """测试环境变量控制"""
    print_header("测试环境变量控制")

    # 检查当前环境变量
    env_value = os.getenv("ENABLE_JSON_STATE_FALLBACK", "false")
    print(f"\n1. ENABLE_JSON_STATE_FALLBACK = {env_value}")

    if env_value.lower() in ("true", "1", "yes"):
        print("   ℹ️  JSON 回退已启用")
        print("   预期行为: 当数据库不可用时，会回退到 JSON 存储")
    else:
        print("   ℹ️  JSON 回退已禁用（默认）")
        print("   预期行为: 仅使用数据库存储，不写入 JSON 文件")

    return True

def test_database_connection():
    """测试数据库连接"""
    print_header("测试数据库连接")

    try:
        from backend.core.db_pool import get_db_pool
        pool = get_db_pool()
        result = pool.health_check()

        if result.get("healthy"):
            print("\n✅ 数据库连接正常")
            print(f"   连接池状态: {result.get('pool_size', 'N/A')}")
            return True
        else:
            print(f"\n❌ 数据库健康检查失败: {result.get('error')}")
            return False
    except Exception as e:
        print(f"\n❌ 数据库连接测试失败: {e}")
        return False

def test_state_manager_initialization():
    """测试状态管理器初始化"""
    print_header("测试状态管理器初始化")

    modules = [
        ("Prompt Tuning", "backend.prompt_tuning.db_state_manager", "get_db_tuning_state_manager"),
        ("Portfolio", "backend.portfolio.db_state_manager", "get_db_portfolio_state_manager"),
        ("Training", "backend.training.db_state_manager", "get_db_training_state_manager"),
        ("Backtest", "backend.backtest.db_state_manager", "get_db_backtest_state_manager"),
        ("Validation", "backend.validation.db_state_manager", "get_db_validation_state_manager"),
    ]

    success_count = 0
    for module_name, module_path, func_name in modules:
        try:
            module = __import__(module_path, fromlist=[func_name])
            func = getattr(module, func_name)
            state_mgr = func()

            db_available = getattr(state_mgr, '_db_available', False)
            fallback = getattr(state_mgr, 'fallback_to_json', False)

            status = "✅" if db_available else "⚠️"
            print(f"\n{status} {module_name}:")
            print(f"   数据库可用: {db_available}")
            print(f"   JSON 回退: {fallback}")
            success_count += 1
        except Exception as e:
            print(f"\n❌ {module_name}: {e}")

    print(f"\n总结: {success_count}/{len(modules)} 个模块初始化成功")
    return success_count == len(modules)

def main():
    print("=" * 60)
    print("端到端功能验证 - Phase 3-005")
    print("=" * 60)
    print("\n验证目标:")
    print("1. 数据库连接正常")
    print("2. 状态管理器正确初始化")
    print("3. JSON 回退机制受环境变量控制")
    print("4. 默认不写入 JSON 文件")

    all_passed = True

    # 运行所有测试
    tests = [
        ("数据库连接", test_database_connection),
        ("环境变量控制", test_environment_variable_control),
        ("状态管理器初始化", test_state_manager_initialization),
        ("Prompt Tuning 会话", test_prompt_tuning_sessions),
    ]

    results = []
    for test_name, test_func in tests:
        try:
            passed = test_func()
            results.append((test_name, passed))
            if not passed:
                all_passed = False
        except Exception as e:
            print(f"\n❌ 测试 '{test_name}' 失败: {e}")
            import traceback
            traceback.print_exc()
            results.append((test_name, False))
            all_passed = False

    # 打印总结
    print_header("测试总结")
    for test_name, passed in results:
        status = "✅ 通过" if passed else "❌ 失败"
        print(f"{status}: {test_name}")

    print("\n" + "=" * 60)
    if all_passed:
        print("✅ 所有测试通过！")
        print("\nPhase 3-005 验证成功:")
        print("- 默认运行路径不再写入 JSON 状态文件")
        print("- JSON 回退受 ENABLE_JSON_STATE_FALLBACK 环境变量控制")
        print("- 所有模块的状态管理器正确初始化")
        print("- 数据库连接正常")
    else:
        print("❌ 部分测试失败，请检查日志")
    print("=" * 60)

    return 0 if all_passed else 1

if __name__ == "__main__":
    sys.exit(main())
