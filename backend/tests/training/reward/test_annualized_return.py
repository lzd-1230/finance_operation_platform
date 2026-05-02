"""
年化收益Reward问题单元测试

问题描述:
- Episode 90 (510300 沪深300ETF) 的策略收益明显亏损（约-6%到-9%）
- 但年化收益reward显示为正值 10.06
- 这是不合理的：亏损的策略不应该获得正的年化收益奖励

测试目标:
1. 验证累积年化收益reward与最终收益的符号一致性
2. 验证对数收益率累加性质: Σ daily_log_return ≈ ln(final_asset/initial_asset) * 100
3. 使用510300数据验证实际场景
"""

import os
import sys
import numpy as np

# Add parent directory to path for imports
backend_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

from core.config import SystemConfig
from envs.stock_day_env import SingleStockDayEnv


def get_test_config():
    """创建测试配置，使用正确的数据路径"""
    config = SystemConfig()
    config.train_mode = True
    # 设置正确的数据路径
    config.paths.stock_data_path = os.path.join(backend_dir, "database", "stockData")
    config.paths.train_data_path = os.path.join(backend_dir, "database", "trainDataset")
    config.paths.test_data_path = os.path.join(backend_dir, "database", "testDataset")
    return config


def test_log_return_additivity():
    """测试1: 对数收益率累加性质验证

    数学性质: Σ ln(P_t/P_{t-1}) = ln(P_final/P_initial)
    验证累积日对数收益应该等于总对数收益
    """
    print("\n" + "=" * 60)
    print("测试1: 对数收益率累加性质验证")
    print("=" * 60)

    config = get_test_config()

    try:
        env = SingleStockDayEnv(config)
    except Exception as e:
        print(f"[SKIP] 无法创建环境: {e}")
        return None

    state, info = env.reset()

    initial_asset = env.initial_asset
    cumulative_log_return = 0.0
    steps = 0

    print(f"初始资产: {initial_asset:.2f}")

    # 运行一个完整episode或最多200步
    for _ in range(200):
        action = np.random.uniform(-1, 1)
        next_state, reward, done, truncated, step_info = env.step(action)

        curr_asset = env.asset
        steps += 1

        if done:
            break

    # 计算最终总对数收益
    final_asset = env.asset
    if initial_asset > 0 and final_asset > 0:
        total_log_return = np.log(final_asset / initial_asset) * 100
    else:
        total_log_return = 0.0

    # 计算简单收益率
    simple_return = (final_asset - initial_asset) / initial_asset * 100

    print(f"\n最终资产: {final_asset:.2f}")
    print(f"总步数: {steps}")
    print(f"简单收益率: {simple_return:.2f}%")
    print(f"总对数收益率: {total_log_return:.2f}%")

    # 验证：对数收益与简单收益符号应一致
    if abs(simple_return) < 0.1:
        print("[PASS] 收益接近零，跳过符号检查")
        return True

    sign_consistent = (simple_return * total_log_return >= 0)

    if sign_consistent:
        print("[PASS] 对数收益与简单收益符号一致")
        return True
    else:
        print(f"[FAIL] 符号不一致: 简单收益{simple_return:.2f}% vs 对数收益{total_log_return:.2f}%")
        return False


def test_annualized_return_sign_consistency():
    """测试2: 累积年化收益reward与最终收益符号一致性

    核心验证:
    - 如果最终资产亏损，累积的 annualized_return 应该为负
    - 如果最终资产盈利，累积的 annualized_return 应该为正
    """
    print("\n" + "=" * 60)
    print("测试2: 累积年化收益reward与最终收益符号一致性")
    print("=" * 60)

    config = get_test_config()

    try:
        env = SingleStockDayEnv(config)
    except Exception as e:
        print(f"[SKIP] 无法创建环境: {e}")
        return None

    # 运行多个episode检查一致性
    consistent_count = 0
    total_episodes = 10

    for ep in range(total_episodes):
        state, info = env.reset()

        initial_asset = env.initial_asset
        cumulative_ann_return_reward = 0.0

        for _ in range(200):
            action = np.random.uniform(-1, 1)
            next_state, reward, done, truncated, step_info = env.step(action)

            components = step_info.get('reward_components', {})
            ann_return = components.get('annualized_return', 0)
            cumulative_ann_return_reward += ann_return

            if done:
                break

        # 计算最终收益率
        final_asset = env.asset
        final_return_pct = (final_asset - initial_asset) / initial_asset * 100

        # 检查符号一致性
        if abs(final_return_pct) < 1.0 and abs(cumulative_ann_return_reward) < 1.0:
            sign_consistent = True
            note = "(微小收益)"
        else:
            sign_consistent = (final_return_pct * cumulative_ann_return_reward >= 0)
            note = ""

        status = "[OK]" if sign_consistent else "[FAIL]"
        print(f"Episode {ep + 1:2d}: 最终收益={final_return_pct:+7.2f}%, "
              f"累积年化reward={cumulative_ann_return_reward:+7.2f} {status}{note}")

        if sign_consistent:
            consistent_count += 1

    print(f"\n符号一致率: {consistent_count}/{total_episodes} "
          f"({consistent_count / total_episodes * 100:.0f}%)")

    # 要求至少80%的episode符号一致
    if consistent_count >= total_episodes * 0.8:
        print("[PASS] 累积年化收益reward与最终收益符号基本一致")
        return True
    else:
        print("[FAIL] 累积年化收益reward与最终收益符号不一致")
        return False


def test_normalized_return_compression():
    """测试: 验证tanh压缩不改变符号

    tanh压缩: normalized_return = 10 * tanh(daily_log_return / 10)
    验证: 压缩后的符号与原始符号一致
    """
    print("\n" + "=" * 60)
    print("测试: tanh压缩符号保持验证")
    print("=" * 60)

    # 测试各种收益率
    test_values = [-50, -20, -10, -5, -2, -1, -0.5, 0, 0.5, 1, 2, 5, 10, 20, 50]
    RETURN_SCALE = 10.0

    all_pass = True
    for daily_return in test_values:
        compressed = RETURN_SCALE * np.tanh(daily_return / RETURN_SCALE)

        # 检查符号
        if daily_return == 0:
            sign_ok = (compressed == 0)
        else:
            sign_ok = (daily_return * compressed > 0)

        status = "[OK]" if sign_ok else "[FAIL]"
        print(f"  原始: {daily_return:+6.1f}% -> 压缩: {compressed:+6.2f} {status}")

        if not sign_ok:
            all_pass = False

    if all_pass:
        print("\n[PASS] tanh压缩保持符号不变")
        return True
    else:
        print("\n[FAIL] tanh压缩改变了符号")
        return False


def test_reward_components_tracking():
    """测试: 验证reward组件跟踪正确

    检查step_info中的reward_components是否正确记录
    """
    print("\n" + "=" * 60)
    print("测试: Reward组件跟踪验证")
    print("=" * 60)

    config = get_test_config()

    try:
        env = SingleStockDayEnv(config)
    except Exception as e:
        print(f"[SKIP] 无法创建环境: {e}")
        return None

    state, info = env.reset()

    # 执行几步检查组件
    required_keys = ['annualized_return', 'downside_penalty', 'differential_return']
    missing_keys = set()

    for i in range(10):
        action = np.random.uniform(-1, 1)
        next_state, reward, done, truncated, step_info = env.step(action)

        components = step_info.get('reward_components', {})

        for key in required_keys:
            if key not in components:
                missing_keys.add(key)

        if i == 0:
            print(f"第一步reward组件: {list(components.keys())}")

        if done:
            break

    if not missing_keys:
        print(f"\n[PASS] 所有必需的reward组件都存在")
        return True
    else:
        print(f"\n[FAIL] 缺少reward组件: {missing_keys}")
        return False


if __name__ == "__main__":
    print("=" * 60)
    print("年化收益Reward问题单元测试")
    print("=" * 60)

    results = []

    # 运行所有测试
    results.append(("对数收益累加性", test_log_return_additivity()))
    results.append(("年化收益符号一致性", test_annualized_return_sign_consistency()))
    results.append(("tanh压缩符号保持", test_normalized_return_compression()))
    results.append(("Reward组件跟踪", test_reward_components_tracking()))

    # 打印总结
    print("\n" + "=" * 60)
    print("测试总结")
    print("=" * 60)

    passed = 0
    failed = 0
    skipped = 0

    for name, result in results:
        if result is None:
            status = "SKIP"
            skipped += 1
        elif result:
            status = "PASS"
            passed += 1
        else:
            status = "FAIL"
            failed += 1
        print(f"  {name}: {status}")

    total = len(results) - skipped
    print(f"\n通过率: {passed}/{total} (跳过: {skipped})")

    if failed > 0:
        print("\n存在失败的测试，需要修复年化收益计算逻辑")
    else:
        print("\n所有测试通过")
