# 共享开发规范

## 开发前检查清单

- 确认当前 dirty worktree，不回滚无关改动。
- 判断改动范围：后端、前端、训练运行时，还是纯文档。
- 选择能证明行为的最小验证命令。
- 长期流程状态放在 `.trellis/`；本地 agent scratch 文件不要进入仓库。
- 新增或更新开发流程文档时使用中文。

## 专题指南

- 单股 RL 训练语义与方向头经验：`.trellis/spec/guides/single-stock-rl-training.md`

## 后端

- 优先沿用现有 FastAPI 路由和服务模式。
- API 边界使用结构化错误。
- 生产路径优先使用 `logging`，避免新增 `print()`。
- 不新增 `sys.path.insert`；本地验证优先使用包导入和 `PYTHONPATH`。
- 谨慎处理长时间运行的训练、回测子进程状态。

## 前端

- 沿用现有 Vue 3、Element Plus 和 ECharts 模式。
- 多个视图复用的 API 调用放在 `frontend/src/api/`。
- 用户可见改动至少用聚焦测试或 build 验证。

## 测试

- 行为变更需要添加聚焦测试。
- 纯 Python 语法或小型重构可先用 compile check。
- 改动共享训练逻辑、API 契约或前端路由时扩大验证范围。
