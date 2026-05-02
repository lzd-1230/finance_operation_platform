"""
Portfolio 测试批量运行脚本

运行所有 Portfolio 模块的测试，并生成覆盖率报告。
"""

import sys
import subprocess
from pathlib import Path

# 添加 backend 到路径
backend_dir = Path(__file__).parent.parent.parent.resolve()
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))


def run_test_file(test_file, verbose=True):
    """运行单个测试文件"""
    cmd = [sys.executable, "-m", "pytest", str(test_file)]
    if verbose:
        cmd.extend(["-v", "--tb=short"])

    print(f"\n{'='*60}")
    print(f"Running: {test_file.name}")
    print(f"{'='*60}")

    result = subprocess.run(cmd, cwd=backend_dir)
    return result.returncode == 0


def run_all_tests(test_dir, coverage=False):
    """运行所有测试"""
    test_dir = Path(test_dir)

    # 测试文件列表（按执行顺序）
    test_files = [
        "test_reward.py",           # 1. 奖励函数测试
        "test_networks.py",         # 2. 网络测试
        "test_env_complete.py",     # 3. 环境测试
        "test_api_integration.py",  # 4. API 集成测试
        "test_e2e.py",              # 5. 端到端测试
    ]

    # 构建命令
    cmd = [sys.executable, "-m", "pytest", "-v", "--tb=short"]

    if coverage:
        cmd.extend([
            "--cov=portfolio",
            "--cov-report=term-missing",
            "--cov-report=html:htmlcov"
        ])

    # 添加测试文件
    for test_file in test_files:
        file_path = test_dir / test_file
        if file_path.exists():
            cmd.append(str(file_path))
        else:
            print(f"Warning: Test file not found: {file_path}")

    print(f"\n{'='*60}")
    print("Running all Portfolio tests")
    print(f"{'='*60}\n")

    result = subprocess.run(cmd, cwd=backend_dir)

    if coverage:
        print(f"\nCoverage report generated: {backend_dir / 'htmlcov' / 'index.html'}")

    return result.returncode == 0


def run_specific_test(test_pattern, test_dir):
    """运行特定模式的测试"""
    cmd = [
        sys.executable, "-m", "pytest",
        "-v", "--tb=short",
        "-k", test_pattern
    ]

    print(f"\n{'='*60}")
    print(f"Running tests matching pattern: {test_pattern}")
    print(f"{'='*60}\n")

    result = subprocess.run(cmd, cwd=backend_dir)
    return result.returncode == 0


def print_summary():
    """打印测试摘要"""
    print(f"\n{'='*60}")
    print("Portfolio Test Suite")
    print(f"{'='*60}")
    print("\nAvailable test files:")
    print("  1. test_reward.py           - Reward function tests")
    print("  2. test_networks.py         - Network architecture tests")
    print("  3. test_env_complete.py     - Environment tests")
    print("  4. test_api_integration.py  - API integration tests")
    print("  5. test_e2e.py              - End-to-end tests")
    print("\nUsage:")
    print("  python run_all_tests.py               - Run all tests")
    print("  python run_all_tests.py --coverage    - Run with coverage report")
    print("  python run_all_tests.py reward        - Run tests matching 'reward'")
    print("  python run_all_tests.py api           - Run tests matching 'api'")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Portfolio Test Runner")
    parser.add_argument("pattern", nargs="?", help="Test pattern to match")
    parser.add_argument("--coverage", "-c", action="store_true", help="Generate coverage report")
    parser.add_argument("--list", "-l", action="store_true", help="List available tests")

    args = parser.parse_args()

    test_dir = Path(__file__).parent

    if args.list:
        print_summary()
    elif args.pattern:
        success = run_specific_test(args.pattern, test_dir)
        sys.exit(0 if success else 1)
    else:
        success = run_all_tests(test_dir, coverage=args.coverage)
        sys.exit(0 if success else 1)
