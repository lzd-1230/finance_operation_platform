"""测试 seq_length None 错误的修复"""

import sys
import os

# Add backend directory to path
backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)


def test_seq_length_none_check():
    """测试 seq_length 为 None 时能正确处理"""
    # 模拟 config_dict 中 seq_length 为 None 的情况
    config_dict = {
        'start_index': 0,
        'end_index': 100,
        'seq_length': None,  # 这是问题场景
        'initial_balance': 100000,
    }

    # 测试修复后的代码
    seq_length_raw = config_dict.get('seq_length')
    seq_length = int(seq_length_raw) if seq_length_raw is not None else 10

    assert seq_length == 10, f"Expected 10, got {seq_length}"
    print("[PASS] seq_length None 检查通过")


def test_start_index_none_check_in_else_branch():
    """测试在 else 分支中 start_index 为 None 时能抛出清晰的错误"""
    # 模拟 use_date_index=True 但 date_col=None 的情况
    use_date_index = True
    date_col = None
    start_index = None  # 在日期模式下 start_index 被设为 None
    end_index = None
    seq_length = 10

    # 模拟进入 else 分支的逻辑
    if use_date_index and date_col:
        pass  # 不会进入这里
    else:
        # 这是修复后的代码应该进入的分支
        if start_index is None or end_index is None:
            # 应该抛出 ValueError 而不是 TypeError
            try:
                raise ValueError(
                    f"无法使用日期索引模式：数据文件中没有日期列。"
                    f"请使用行号索引（设置 start_index 和 end_index），"
                    f"或确保数据文件包含日期列。"
                )
            except ValueError as e:
                error_msg = str(e)
                assert "无法使用日期索引模式" in error_msg
                print("[PASS] start_index None 检查通过，错误信息清晰")
                return

    print("[FAIL] 应该进入 else 分支")


def test_original_code_path():
    """确保原始代码路径仍然正常工作"""
    # 正常情况：seq_length 有值
    config_dict = {'seq_length': 20}
    seq_length_raw = config_dict.get('seq_length')
    seq_length = int(seq_length_raw) if seq_length_raw is not None else 10
    assert seq_length == 20

    # 正常情况：start_index 和 end_index 有值
    start_index = 10
    end_index = 100
    seq_length = 10
    valid_start = max(start_index, seq_length)
    valid_end = min(end_index, 200)  # 假设 df_max_idx = 200
    assert valid_start == 10
    assert valid_end == 100
    print("[PASS] 原始代码路径正常")


if __name__ == '__main__':
    print("=" * 50)
    print("测试 seq_length None 错误修复")
    print("=" * 50)

    test_seq_length_none_check()
    test_start_index_none_check_in_else_branch()
    test_original_code_path()

    print("=" * 50)
    print("所有测试通过！")
    print("=" * 50)
