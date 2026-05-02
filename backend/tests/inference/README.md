# Inference 测试

测试模型推理和权重加载的正确性。

## 测试文件

### test_weight_loading.py

**功能**: 测试ContinuousActorCritic权重加载

**测试函数**:
- `test_weight_loading()` - 测试权重加载的完整性

**测试内容**:
1. **模型创建与保存**: 创建模型并保存检查点
2. **权重加载验证**: 验证权重是否正确加载
3. **属性检查**: 验证模型没有多余的actor/critic属性

**测试步骤**:
1. 创建原始模型并保存检查点
2. 创建新模型并加载检查点
3. 验证权重数值是否匹配
4. 检查模型结构正确性

**运行方式**:
```bash
python tests/inference/test_weight_loading.py
python -m pytest tests/inference/test_weight_loading.py -v
```

## 测试覆盖场景

| 场景 | 描述 |
|------|------|
| 完整权重加载 | 加载完整的检查点 |
| 部分权重加载 | 使用strict=False加载 |
| 跨模型加载 | 不同配置的模型间加载 |

## 依赖模块

- `models.networks.ContinuousActorCritic`
- `torch`
- `tempfile`
