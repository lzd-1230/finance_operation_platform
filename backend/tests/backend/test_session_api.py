"""
测试 /api/backtest/history 端点的异常处理修复

验证 list_all_sessions 函数在遇到损坏的 session 数据时不会崩溃
"""

import sys
import os
import tempfile
from pathlib import Path

# 添加backend目录到Python路径
backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

from backtest.llm_data_saver import LLMDataSaver, list_all_sessions
import backtest.llm_data_saver as llm_data_saver_module


def test_list_all_sessions_with_corrupted_data():
    """测试list_all_sessions处理损坏数据的能力"""

    # 使用临时目录作为测试基础目录
    with tempfile.TemporaryDirectory() as tmpdir:
        # 创建临时基础目录结构
        test_base_dir = Path(tmpdir) / 'test_backtest_data'
        test_base_dir.mkdir()

        # 保存原始目录路径
        original_base_dir = llm_data_saver_module._DEFAULT_BASE_DIR

        try:
            # 临时替换基础目录
            llm_data_saver_module._DEFAULT_BASE_DIR = str(test_base_dir)

            # 创建正常的session
            session1_id = 'test_session_normal'
            saver1 = LLMDataSaver(session1_id)
            saver1.save_backtest_result({
                'status': 'completed',
                'agent_type': 'llm',
                'stock_code': '600019',
                'start_time': '2024-01-01T10:00:00',
                'end_time': '2024-01-01T11:00:00',
                'metrics': {'total_return': 0.05}
            })

            # 创建损坏的session（写入无效JSON）
            corrupted_session_id = 'test_session_corrupted'
            corrupted_dir = test_base_dir / corrupted_session_id
            corrupted_dir.mkdir()
            # 写入损坏的JSON文件
            (corrupted_dir / 'backtest_result.json').write_text('{ invalid json }}}')

            # 创建空的session（没有结果文件）
            empty_session_id = 'test_session_empty'
            empty_dir = test_base_dir / empty_session_id
            empty_dir.mkdir()

            # 创建第二个正常session
            session2_id = 'test_session_normal_2'
            saver2 = LLMDataSaver(session2_id)
            saver2.save_backtest_result({
                'status': 'completed',
                'agent_type': 'ppo',
                'stock_code': '000001',
                'start_time': '2024-01-02T10:00:00',
                'end_time': '2024-01-02T11:00:00',
                'metrics': {'total_return': 0.03}
            })

            # 测试list_all_sessions
            print("测试 list_all_sessions 函数...")

            # 测试1: 获取所有session
            all_sessions = list_all_sessions(agent_type=None, limit=10)
            print(f"  获取到 {len(all_sessions)} 个session (预期2个)")

            # 验证没有因异常而崩溃
            assert len(all_sessions) == 2, f"预期2个session，实际获取{len(all_sessions)}个"

            # 验证正常session的数据正确
            session_ids = [s['session_id'] for s in all_sessions]
            assert session1_id in session_ids, f"正常session1不在结果中: {session_ids}"
            assert session2_id in session_ids, f"正常session2不在结果中: {session_ids}"

            # 测试2: 按agent_type过滤
            llm_sessions = list_all_sessions(agent_type='llm', limit=10)
            print(f"  LLM类型session: {len(llm_sessions)} 个 (预期1个)")
            assert len(llm_sessions) == 1, f"预期1个LLM session，实际获取{len(llm_sessions)}个"
            assert llm_sessions[0]['session_id'] == session1_id

            ppo_sessions = list_all_sessions(agent_type='ppo', limit=10)
            print(f"  PPO类型session: {len(ppo_sessions)} 个 (预期1个)")
            assert len(ppo_sessions) == 1, f"预期1个PPO session，实际获取{len(ppo_sessions)}个"

            print("\n所有测试通过！")

        finally:
            # 恢复原始目录路径
            llm_data_saver_module._DEFAULT_BASE_DIR = original_base_dir


def test_corrupted_json_file():
    """测试单个损坏的JSON文件是否会导致异常"""
    with tempfile.TemporaryDirectory() as tmpdir:
        test_base_dir = Path(tmpdir) / 'test_corrupted'
        test_base_dir.mkdir()

        original_base_dir = llm_data_saver_module._DEFAULT_BASE_DIR
        llm_data_saver_module._DEFAULT_BASE_DIR = str(test_base_dir)

        try:
            # 创建并尝试加载损坏的session
            session_id = 'corrupted_session'
            corrupted_dir = test_base_dir / session_id
            corrupted_dir.mkdir()
            (corrupted_dir / 'backtest_result.json').write_text('{ invalid json }}}')

            # 这应该不会抛出异常，而是静默返回None
            saver = LLMDataSaver(session_id)
            summary = saver.get_summary()

            # 验证函数正常处理损坏数据
            assert summary is None, "损坏的session应该返回None"
            print("  损坏的session正确返回None")

        finally:
            llm_data_saver_module._DEFAULT_BASE_DIR = original_base_dir


def test_api_call_simulation():
    """模拟API调用，验证不会抛出异常"""
    import io
    import sys

    # 捕获标准输出
    old_stdout = sys.stdout
    sys.stdout = io.StringIO()

    try:
        # 模拟有损坏数据的真实环境
        with tempfile.TemporaryDirectory() as tmpdir:
            test_base_dir = Path(tmpdir) / 'test_data'
            test_base_dir.mkdir()
            original = llm_data_saver_module._DEFAULT_BASE_DIR
            llm_data_saver_module._DEFAULT_BASE_DIR = str(test_base_dir)

            try:
                # 创建正常session
                saver = LLMDataSaver('normal_session')
                saver.save_backtest_result({'status': 'completed', 'agent_type': 'llm'})

                # 创建损坏session
                bad_dir = test_base_dir / 'bad_session'
                bad_dir.mkdir()
                (bad_dir / 'backtest_result.json').write_text('{ broken }')

                # 调用list_all_sessions - 应该静默处理，不打印错误
                sessions = list_all_sessions()

                # 验证结果
                assert len(sessions) == 1, f"预期1个session，实际{len(sessions)}个"
                print("  静默处理验证通过")

            finally:
                llm_data_saver_module._DEFAULT_BASE_DIR = original

        # 检查是否有错误输出
        output = sys.stdout.getvalue()
        assert 'Error' not in output, f"不应有错误输出: {output}"
        print("  无错误日志输出验证通过")

    finally:
        sys.stdout = old_stdout


if __name__ == '__main__':
    print("=" * 60)
    print("测试 list_all_sessions 异常处理修复")
    print("=" * 60)

    print("\n--- 测试1: 处理损坏和空session ---")
    test_list_all_sessions_with_corrupted_data()

    print("\n--- 测试2: 单个损坏JSON文件 ---")
    test_corrupted_json_file()

    print("\n--- 测试3: API调用模拟（静默处理）---")
    test_api_call_simulation()

    print("\n" + "=" * 60)
    print("所有测试通过！修复验证成功。")
    print("=" * 60)
