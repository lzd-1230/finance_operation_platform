# Nano Banana Pro 提示词模板库

本目录包含适用于 Nano Banana Pro 图片生成的优化提示词模板，专注于科技风格和信息图生成。

**使用方式**: 模型直接调用 Nano Banana Pro 能力，根据模板内容生成图片，无需用户手动操作外部平台。

## 目录结构

```
prompts/nano_banana_pro/
├── README.md                    # 本文件
├── tech_infographic.md          # 科技信息图模板
├── engineering_style.md         # 工程注释风格模板
├── cyberpunk_visual.md          # 赛博朋克可视化模板
├── bento_grid.md                # Bento Grid 布局模板
└── cover_image.md               # 封面图/博客头图模板
```

## 触发条件

当 `Image_Generator` 角色被调用时，根据以下条件选择模板：

| 图片类型 | 推荐模板 | 识别关键词 |
|----------|----------|------------|
| 科技产品信息图 | `bento_grid.md` | 产品展示、功能介绍、规格参数 |
| 技术架构说明 | `engineering_style.md` | 架构、系统、组件、工程 |
| 赛博朋克风格 | `cyberpunk_visual.md` | 科幻、未来、赛博、AI |
| 科技博客封面 | `cover_image.md` | 封面、头图、博客、文章 |
| 通用科技信息图 | `tech_infographic.md` | 信息图、教育、可视化 |

## 使用方法

### 1. 在 Image_Generator 中调用

```markdown
## 【角色切换：Image_Generator】

📖 **阅读角色定义**: `roles/Image_Generator.md`
📖 **参考提示词模板**: `prompts/nano_banana_pro/[模板名].md`
📋 **当前任务**: 使用 Nano Banana Pro 生成科技信息图
```

### 2. 自动生成流程

1. Image_Generator 识别到科技风格需求
2. 选择合适的模板，填充变量
3. 模型直接调用 Nano Banana Pro 生成图片
4. 图片自动保存到 `项目/images/` 目录

### 3. 模板变量说明

所有模板支持以下变量占位符：

| 变量 | 说明 | 示例 |
|------|------|------|
| `{product}` | 产品名称 | iPhone 16 Pro |
| `{topic}` | 主题内容 | AI 工具开发 |
| `{object}` | 展示对象 | 笔记本电脑 |
| `{color_primary}` | 主色调 | #1E3A5F |
| `{color_accent}` | 强调色 | #22D3EE |
| `{aspect_ratio}` | 宽高比 | 16:9 |

## 风格特点总结

### 共同特征

1. **结构化指令** - 使用 JSON/分区块组织
2. **高质量输出** - 4K/8K、照片级真实
3. **明确约束** - 负面提示词（no text, watermark）
4. **科技美学** - 未来主义、极简、发光效果

### 推荐配色方案

| 风格 | 配色 |
|------|------|
| 科技蓝 | `#1E3A5F` → `#22D3EE` |
| 赛博朋克 | `#FF6B35` + `#000000` |
| 极简白 | `#FFFFFF` + `#333333` |
| 暗夜金 | `#1A1A2E` + `#D4AF37` |
