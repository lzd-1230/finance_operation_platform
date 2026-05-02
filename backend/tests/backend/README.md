# Backend 测试

测试后端API和核心功能的正确性。

## 测试文件

### test_seq_length.py

**功能**: 测试 `seq_length` 参数的边界情况处理

**测试函数**:
- `test_seq_length_none_check()` - 测试 seq_length 为 None 时使用默认值
- `test_start_index_none_check_in_else_branch()` - 测试 else 分支中 start_index 为 None 时的错误处理
- `test_original_code_path()` - 确保原始代码路径正常工作

**运行方式**:
```bash
python tests/backend/test_seq_length.py
python -m pytest tests/backend/test_seq_length.py -v
```

---

### test_session_api.py

**功能**: 测试 `/api/backtest/history` 端点的异常处理

**测试函数**:
- `test_list_all_sessions_with_corrupted_data()` - 测试处理损坏和空session的能力
- `test_corrupted_json_file()` - 测试单个损坏JSON文件的处理
- `test_api_call_simulation()` - 模拟API调用验证静默处理

**运行方式**:
```bash
python tests/backend/test_session_api.py
```

**依赖**:
- `backtest.llm_data_saver` 模块
- `LLMDataSaver` 类
- `list_all_sessions` 函数
