# 开发流程

本仓库采用轻量级 Trellis 流程。长期有效的项目知识放在 `.trellis/`，
工具生成的临时文件不要提交到 git。

## 事实源

- `.trellis/workflow.md` 描述开发生命周期。
- `.trellis/project.md` 记录项目范围、当前优先级和关键约束。
- `.trellis/spec/` 保存代码规范，改代码前先读相关规范。
- `README.md` 聚焦安装、运行和产品说明。

不要在仓库里创建相互竞争的流程目录，例如 `.planning/`、`.gsd/`、
`.autobuild/`、`.claude/`、`.codex/` 或 `.agents/`。如果某个工具需要这些
文件作为本地配置或缓存，应保持 ignore，并避免进入提交历史。

## 文档语言

- 后续新增或更新的开发流程文档必须使用中文。
- 代码、API 名称、命令、路径、错误信息和第三方工具专有名词可以保留英文。
- 面向开发协作的长期规则优先写入 `.trellis/` 或本文件，不写入临时计划目录。

## 变更流程

1. 先检查 `git status --short`，不要回滚无关的用户改动。
2. 阅读 `AGENTS.md`、`.trellis/workflow.md` 和 `.trellis/spec/` 下的相关规范。
3. 为当前任务做最小且完整的变更。
4. 行为变更需要添加或更新聚焦测试。
5. 先运行最小有效验证；影响共享行为时，再运行更宽的检查。
6. 提交前复查 diff，移除误入的日志、运行状态、缓存和临时计划文件。

## 测试

后端示例：

```bash
PYTHONPATH=backend pytest backend/tests/<area> -q
PYTHONPATH=backend python3 -m py_compile <changed-python-files>
```

前端示例：

```bash
cd frontend
npm test -- --run
npm run build
```

开发中优先使用有针对性的命令。改动 API 契约、共享训练代码或前端集成点时，
合并前需要扩大验证范围。

## 仓库卫生

- 提交源码、测试、稳定文档和小型配置文件。
- 不提交日志、checkpoint、生成的训练状态、`__pycache__`、浏览器调试记录、
  本地 agent 配置或一次性实现计划。
- 长期运维知识放入 `docs/runbook.md` 或 `.trellis/`。
- 历史论文和参考资料只有在仍对项目有实际价值时才保留在 `docs/`。
