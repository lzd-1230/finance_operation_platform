# 项目上下文

## 产品定位

这是一个面向 A 股研究和演示的强化学习金融交易系统。后端使用 FastAPI +
PyTorch，前端使用 Vue 3 + ECharts。核心价值是通过 Web UI 运行 PPO 类训练
和回测，并可视化展示指标与进度。

## 当前优先级

- 保持训练、回测、数据管理、组合交易、验证和 prompt tuning 流程可运行。
- 稳定 PPO 收敛相关改动，同时不破坏现有会话恢复能力。
- 在触及相关区域时，逐步降低路由和模块体积。
- 触及重复 manager 或临时运行状态时，优先沉淀共享工具。
- 改善 API key、`.env` 和不安全模型加载相关的安全卫生。

## 约束

- 保留现有 FastAPI、PyTorch、Vue 3、Element Plus 和 ECharts 技术栈。
- 优先支持本地单用户开发，不引入生产级多用户系统复杂度。
- 除非任务明确要求，不中断正在运行的训练会话。
- 模型 checkpoint、日志、训练状态和 agent scratch 文件视为运行产物。
- 后续新增或更新的开发流程文档必须使用中文。

## 当前交接

单股票 PPO 和组合 PPO 的 return normalization 已经加入。后续仍需处理
observation normalization、linear learning-rate annealing，以及归一化后的
指标复查。
