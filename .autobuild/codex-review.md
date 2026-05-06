# Codex Spec 审查报告

## 结论: CHANGES_REQUIRED

## 发现
### [P0] 严重问题
- Phase 3 把奖励权重字段放进 `TrainingConfig`，但现有实现的奖励权重位于 `RewardConfig`，`stock_day_env.py` 读取的是 `config.reward.default_weight_return/default_weight_differential/...`，不是 `config.training.*`。按 spec 实现会产生两套权重来源，Phase 3 的验收条件也无法真正改变环境奖励。→ 建议把 P0-3 字段明确放入 `RewardConfig`，或明确同步策略；训练入口 `train_process.py` 也必须从 `config_dict` 构造这些 `RewardConfig` 字段。
- Phase 1 的 entropy 退火接口没有说明调用链。`PPOAgent.perform_update()` 当前没有 episode 参数，三处 entropy loss 在 agent 内部更新时计算；spec 新增 `_get_current_entropy_coef(episode)` 但又要求 “PPOAgent 方法签名不变”，导致 agent 无法知道当前 episode。→ 建议明确采用一种接口：`perform_update(current_episode=episode)`、`agent.set_training_episode(episode)`，或基于 `total_updates/total_steps` 退火；同时覆盖 normal PPO、large buffer、PER 三条更新路径和 portfolio 训练路径。
- Phase 1/2 的并行设计自相矛盾。依赖矩阵写 Phase 1 `parallel_with [Phase 2]`、Phase 2 `parallel_with [Phase 1]`，下方又写“需要顺序执行：Phase 1 → Phase 2 → Phase 3”。两者都修改 `backend/core/config.py`，不能在无合并协议下并行。→ 建议矩阵改为不可并行，或把 config 字段集中为独立 Phase 0 后再允许 ppo/env 并行。
- P0-4 验证集定义不足。项目已有 `EnvConfig.stock_list` 的 `train/test/raw` 划分和 test history buffer，但 spec 只说 `eval_window=100` “最近 N 步数据”，没有说明是从 test split、train tail、当前 episode tail，还是多股票每股各自窗口取样；这会直接影响是否能检测过拟合。→ 建议明确验证集来源：默认使用同股票 `dataset="test"` 的后 20%，保留 `seq_length` history buffer，禁止从训练 episode 当前随机窗口抽样；多股票时逐股评估并聚合。
- P0-4 的验证实现有潜在训练状态污染。若复用训练 env 做 `run_evaluation(agent, env)`，`reset/step` 会改变 env 的 date、持仓、benchmark、reward histories、随机股票选择等状态，破坏训练 episode。→ 建议验证必须创建独立 eval env，`train_mode=False` 或 `stock_list=[(code,"test")]`，关闭随机初始化或固定 eval range，并在 `torch.no_grad()` 下使用 deterministic/mean action。
- `eval_window > 数据长度` 没有可执行规则。现有 test split 可能小于 `seq_length + eval_window`；如果直接循环会得到空评估、越界、或只有 history buffer 状态无有效交易步。→ 建议定义 `effective_window = min(eval_window, len(eval_df))`，且若 `effective_window < min_eval_steps` 则跳过并记录 `eval_skipped_reason`，不要写误导性 0 指标。
- Inaction penalty 的行为定义不足，可能奖励错误动作。当前连续动作会先经 uncertainty shrink 和 `_filter_continuous_action()` 转成 hold；spec 用 `abs(action) < HOLD_THRESHOLD`，但没有说明用原始动作、调整后动作、还是实际成交后的动作。无效买/卖、动作超过阈值但未成交、以及被过滤成 hold 的动作是否重置计数器都不清楚。→ 建议用“实际成交/持仓变化”作为重置依据，并在 `info` 中记录 `inaction_steps` 和 `inaction_penalty`；未成交动作不应重置。

### [P1] 重要问题
- 新增 config 字段的反序列化兼容性只考虑 dataclass 默认值是不够的。`SystemConfig.from_dict()` 对 `training=TrainingConfig(**data.get('training', {}))` 没有过滤未知字段，老 JSON 遇到新增字段不会失败，但新 JSON 被旧代码读取会失败；更关键的是 `train_process.py` 并不走 `SystemConfig.from_dict()`，而是手工列字段构造 `TrainingConfig`，新增字段默认值会被静默使用，用户传入配置不生效。→ 建议同步更新 `train_process.py`、`portfolio_train_process.py` 和所有 API 配置映射，并考虑像 `RewardConfig` 一样过滤 allowed training keys。
- Checkpoint 兼容性描述不完整。当前 checkpoint 只保存 `model_config`、optimizer、`total_steps/total_updates`，不保存 `training_config`。动态 entropy 如果只由当前启动 config 决定，旧 checkpoint 可加载；但 resume 后退火进度应基于历史 episode、`total_updates` 还是新 session 的 episode 没定义，可能恢复后 entropy 跳变。→ 建议明确 checkpoint 不需要保存 coef 本身，但需要用稳定的进度源；若按 episode 退火，则从 training state 的 `current_episode` 恢复，而不是从 checkpoint 推断。
- `entropy_coef_end > entropy_coef_start` 未定义。公式会线性升高 entropy，可能是合法“升温”，也可能是配置错误；`entropy_decay_episodes <= 0` 也只在 spec 中提到 `eval_interval=0`，没有覆盖 entropy。→ 建议显式校验：默认允许但记录 warning，或强制 `end <= start`；`decay_episodes <= 0` 时使用 end/start 的确定规则。
- Inaction penalty 与 swing 模式现有 `swing_inaction_bonus` 冲突。swing 模式当前对 hold 给正奖励，同时 spec 新增连续不交易惩罚；两者叠加会出现 warmup 后既奖励又惩罚 hold 的混合信号。→ 建议明确只在 default 模式启用，或在 swing 模式关闭/替换 `swing_inaction_bonus`；验收条件应分别覆盖 default 和 swing。
- warmup 期间已有持仓时的语义不清。若 episode 初始已有持仓，持有不动可能是合理策略；若空仓不动，才是“不择时”。当前 spec 对“已有持仓的 hold”和“空仓观望”一视同仁，可能惩罚正确持股。→ 建议计数器按仓位状态区分，例如 `flat_inaction_steps` 和 `position_hold_steps`，或仅惩罚空仓/无成交且无持仓变化的长期静止。
- P0-3 对 `single_rl_monitor.py` 的影响未被纳入验收。监控脚本从 checkpoint 构造 `TrainingConfig()` 默认值并手工回测，不加载训练时的 reward config；如果默认权重改变，监控不一定受 reward 权重影响，但若后续要展示/解释 reward 或加载 config，则会与训练配置不一致。→ 建议明确监控脚本是否需要读取 training state/config；至少验证 checkpoint quick backtest 在新增字段后仍能加载 agent。
- Phase 3 隐含依赖 Phase 1/2 的 config 接口，但不是循环依赖；真正的隐藏依赖是 Phase 3 和 Phase 2 都改 `stock_day_env.py` 的 `_calculate_reward()/step()` 同一区域，Phase 3 的 reward vector、reward_components 需要包含 inaction penalty，否则 MHV/UI 指标与实际 reward 不一致。→ 建议 Phase 2 明确更新 `reward_components`、`reward_vector`、episode breakdown，Phase 3 在此基础上调整权重。
- `portfolio_train_process.py` 的 entropy 配置化被塞进 Phase 1 验收，但 Phase 1 目标写的是“单股 PPOAgent”，portfolio 训练不是 PPOAgent，训练循环、配置对象和 checkpoint 类都不同。→ 建议拆成独立子任务或明确 Phase 1 同时覆盖 single PPO 和 portfolio PPO-like loss，避免单股改完但 portfolio 验收失败。

### [P2] 建议改进
- spec 写“替换 4 处硬编码（:575, :1144, :1398）”但列出的 ppo 行号只有 3 处，第四处是 `portfolio_train_process.py:598`；描述容易让执行者遗漏。→ 建议按文件列清单：`ppo.py` 3 处、`portfolio_train_process.py` 1 处。
- `TrainingConfig.value_head_weights` 仍默认 `(1.0, 0.5, 5.0, 0.3, 1.0)`，若 Phase 3 把 reward weights 改为 `0.3/10.0` 但不同步 MHV head weights，critic 多头聚合的权重语义会和环境 reward 不一致。→ 建议定义 `value_head_weights` 是否跟随 reward weights，或说明 MHV head weights 是 critic 训练权重、不同于 reward 权重。
- eval metrics 写入 “training state JSON” 与现有状态存储机制不完全一致。`update_state()` 会把 metrics list 分流到 JSONL sidecar，主 JSON 只保留 metadata。→ 建议指定写入位置：`episode_history` 中嵌入 eval summary，或新增 `eval_history` 并加入 `METRICS_KEYS`/前端读取逻辑。
- inaction penalty 的公式使用 `log`，但没有指定 `math.log`/`np.log`、单位和符号。→ 建议验收条件明确 reward 中减去 penalty，`info.reward_components.inaction_penalty` 以负值展示，避免实现成正奖励。
- 新增字段命名与现有 `RewardConfig.default_weight_differential` 不一致，spec 用 `reward_weight_excess`。→ 建议统一术语：环境中叫 differential return，监控里叫 excess return；配置字段应能直接映射，避免 `excess/differential/alpha` 三套名字混用。
- `eval_interval=0` 已列为边缘情况，但没有说明负数、非整数或 JSON 字符串输入。→ 建议配置入口统一 cast 和 validate，非法值失败早报，而不是进入训练循环后隐式行为。
