---
name: ppt-master
description: |
  专业PPT生成工具，支持从Markdown/PDF/URL源文档生成结构化演示文稿。
  提供完整工作流程：项目创建 -> SVG生成 -> 后处理 -> PPTX导出。
  支持8种画布格式(16:9, 4:3, 小红书, 朋友圈, Story等)和3种设计风格(通用、咨询、顶级咨询)。
  当用户请求"生成PPT"、"制作幻灯片"、"导出演示文稿"时自动触发。
allowed-tools:
  - Read
  - Grep
  - Bash
  - Glob
---

# PPT Master Skill

专业PPT生成工具，将SVG设计稿导出为可编辑的PowerPoint演示文稿。

## 快速使用

```powershell
# 创建项目（输出到当前工作目录）
python "C:\Users\57626\.claude\skills\ppt-master\scripts\ppt_runner.py" create "项目名称" --format ppt169 --style consulting

# 导出PPTX（输出到项目目录）
python "C:\Users\57626\.claude\skills\ppt-master\scripts\ppt_runner.py" export "f:\path\to\xxx_ppt169_20250122" -o "D:\output.pptx"

# SVG后处理
python "C:\Users\57626\.claude\skills\ppt-master\scripts\ppt_runner.py" finalize "f:\path\to\xxx_ppt169_20250122"

# 验证项目
python "C:\Users\57626\.claude\skills\ppt-master\scripts\ppt_runner.py" validate "f:\path\to\xxx_ppt169_20250122"
```

## 功能特性

- **SVG转PPTX**: 将SVG文件批量转换为原生矢量PPTX
- **多画布格式**: 16:9, 4:3, 小红书, 朋友圈, Story等8种格式
- **多设计风格**: 通用灵活、咨询风格、顶级咨询风格
- **演讲备注**: 支持Markdown格式的演讲备注
- **页面切换**: 支持淡入、推送、擦除等切换效果

## 画布格式

| 格式 | 尺寸 | viewBox | 适用场景 |
|------|------|---------|----------|
| ppt169 | 1280×720 | 0 0 1280 720 | 现代投影、在线演示 |
| ppt43 | 1024×768 | 0 0 1024 768 | 传统投影设备 |
| wechat | 900×383 | 0 0 900 383 | 公众号头图 |
| xiaohongshu | 1242×1660 | 0 0 1242 1660 | 小红书图文 |
| moments | 1080×1080 | 0 0 1080 1080 | 朋友圈/Instagram |
| story | 1080×1920 | 0 0 1080 1920 | 短视频封面 |
| banner | 1920×1080 | 0 0 1920 1080 | 网页横幅 |
| a4 | 1240×1754 | 0 0 1240 1754 | 打印文档 |

## 设计风格

| 风格 | 标识符 | 视觉特点 | 适用场景 |
|------|--------|---------|---------|
| 通用灵活 | `general` | 简洁大方，适用于各种场景 | 日常汇报、通用演示 |
| 一般咨询 | `consulting` | 简洁清晰，注重数据可视化 | 商业提案、咨询报告 |
| 顶级咨询 | `consultant_top` | MBB级高端风格，精致专业 | 高端客户演示、战略报告 |
| 现代科技 | `modern_tech` | 浅色背景、蓝紫色渐变、科技感 | 科技产品、技术分享、技术大会 |
| 像素复古 | `pixel_retro` | 深空黑背景、霓虹绿粉色点缀 | 开发者文档、技术博客、游戏主题 |
| 禅意学术 | `zen_academic` | 水墨留白、古朴典雅、留白美学 | 学术演讲、文化研究、传统主题 |

## 配色方案

| 配色标识 | 主色 | 辅色 | 强调色 |
|---------|------|------|-------|
| consulting_blue | #005587 | #0076A8 | #F5A623 |
| tech_purple | #6366F1 | #06B6D4 | #10B981 |
| cyber_green | #00FF87 | #0DSEED | #FF006E |
| classical_gold | #C9A227 | #2C3E50 | #8B4513 |
| business_gray | #2D3436 | #636E72 | #E17055 |

## 图表模板

工具支持33种常用图表模板：

**常用图表**：bar_chart、horizontal_bar、grouped_bar、line_chart、area_chart、dual_axis_line、pie_chart、donut_chart、stacked_bar、kpi_card、gauge、progress_bar。

**进阶图表**：dumbbell、butterfly、bullet、waterfall、radar、scatter、funnel、matrix、gantt、timeline、flowchart、org_chart。

**专业图表**：boxplot、heatmap、pareto、sankey、treemap、bubble、swot、porter_five_forces。

## 图标资源

工具集成了640多种矢量图标，分类包括：interface、arrow、chart、device、user、file、folder、navigation、action、media、social、commerce、weather。

## Nano Banana Pro 图片生成

当需要生成科技风格、信息图、赛博朋克等高级视觉效果的图片时，模型会自动调用 Nano Banana Pro 进行图片生成。

### 触发条件

检测到以下关键词时自动触发：
- 科技、技术、AI、机器学习、架构
- 信息图、可视化、数据展示
- 赛博、未来、科幻、霓虹
- 产品展示、功能介绍、规格参数
- 工程、剖面、注释、技术文档

### 可用模板

| 图片类型 | 模板文件 | 核心风格 |
|----------|----------|----------|
| 科技产品信息图 | `prompts/nano_banana_pro/bento_grid.md` | 液态玻璃、8模块布局 |
| 技术架构说明 | `prompts/nano_banana_pro/engineering_style.md` | 工程注释、手绘标注 |
| 赛博朋克/AI可视化 | `prompts/nano_banana_pro/cyberpunk_visual.md` | 线框、内部发光、霓虹 |
| 科技博客封面 | `prompts/nano_banana_pro/cover_image.md` | 电影级、高对比度 |
| 通用信息图 | `prompts/nano_banana_pro/tech_infographic.md` | 编辑排版、数据可视化 |

### 使用流程

1. 识别到科技风格图片需求
2. 选择合适的模板，填充变量
3. 模型直接调用 Nano Banana Pro 生成图片
4. 图片自动保存到项目 `images/` 目录

## 命令详解

### 1. create - 创建新项目

```powershell
python "C:\Users\57626\.claude\skills\ppt-master\scripts\ppt_runner.py" create "项目名称" --format ppt169 --style consulting
```

参数:
- `name` (位置): 项目名称
- `--format`: 画布格式，默认 `ppt169`
- `--style`: 设计风格，默认 `general`，可选 general、consulting、consultant_top、modern_tech、pixel_retro、zen_academic
- `--dir`: 项目基础目录，默认当前工作目录
- `--color-scheme`: 配色方案（可选）
- `--charts`: 常用图表类型，逗号分隔（可选）
- `--icons`: 图标类别，逗号分隔（可选）
- `--layout`: 页面布局类型，逗号分隔（可选）

完整参数示例：
```powershell
python "C:\Users\57626\.claude\skills\ppt-master\scripts\ppt_runner.py" create "产品发布" \
    --format ppt169 \
    --style modern_tech \
    --color-scheme tech_purple \
    --charts "bar_chart,line_chart,funnel_chart" \
    --icons "interface,chart,device" \
    --layout "cover,title,content,summary"
```

输出示例:
```json
{
  "status": "success",
  "project_path": "C:\\Users\\57626\\Desktop\\项目名称_ppt169_20250122",
  "canvas_format": "ppt169",
  "design_style": "consulting"
}
```

### 2. export - 导出PPTX

```powershell
python "C:\Users\57626\.claude\skills\ppt-master\scripts\ppt_runner.py" export "f:\path\to\project" -o "D:\output.pptx" -t fade
```

参数:
- `project_path` (位置): 项目路径
- `-o, --output`: 输出PPTX文件路径
- `-s, --source`: SVG来源目录，默认 `final`
- `-t, --transition`: 页面切换效果 (fade/push/wipe/split/reveal/cover/random)
- `--transition-duration`: 切换持续时间，默认 0.5
- `--no-compat`: 禁用兼容模式

### 3. finalize - SVG后处理

```powershell
python "C:\Users\57626\.claude\skills\ppt-master\scripts\ppt_runner.py" finalize "f:\path\to\project" --only embed-icons crop-images
```

执行6步后处理：嵌入图标、智能裁剪、修复宽高比、嵌入图片、文本扁平化、圆角转Path

参数:
- `project_path` (位置): 项目路径
- `--only`: 只执行指定处理步骤
- `-q, --quiet`: 安静模式

### 4. convert - 内容转换

```powershell
python "C:\Users\57626\.claude\skills\ppt-master\scripts\ppt_runner.py" convert "document.pdf" -o "output_dir"
```

将PDF/URL/Markdown转换为可处理的格式

参数:
- `source` (位置): 源文件路径
- `-o, --output`: 输出目录

### 5. validate - 验证项目

```powershell
python "C:\Users\57626\.claude\skills\ppt-master\scripts\ppt_runner.py" validate "f:\path\to\project"
```

验证项目结构是否完整

输出示例:
```json
{
  "status": "valid",
  "valid": true,
  "errors": [],
  "warnings": []
}
```

### 6. info - 查看项目信息

```powershell
python "C:\Users\57626\.claude\skills\ppt-master\scripts\ppt_runner.py" info "f:\path\to\project"
```

### 7. formats - 列出所有画布格式

```powershell
python "C:\Users\57626\.claude\skills\ppt-master\scripts\ppt_runner.py" formats
```

### 8. styles - 列出所有设计风格

```powershell
python "C:\Users\57626\.claude\skills\ppt-master\scripts\ppt_runner.py" styles
```

### 9. colors - 列出所有配色方案

```powershell
python "C:\Users\57626\.claude\skills\ppt-master\scripts\ppt_runner.py" colors
```

### 10. charts - 列出所有图表模板

```powershell
python "C:\Users\57626\.claude\skills\ppt-master\scripts\ppt_runner.py" charts
```

### 11. icons - 列出所有图标类别

```powershell
python "C:\Users\57626\.claude\skills\ppt-master\scripts\ppt_runner.py" icons
```

## 项目结构

```
项目名称_格式_YYYYMMDD/
├── 设计规范与内容大纲.md    # 必需：设计规范
├── README.md               # 项目说明
├── 来源文档.md             # 可选：源文档备份
├── svg_output/             # 原始SVG文件
├── svg_final/              # 后处理完成的SVG
├── images/                 # 图片资源
└── notes/                  # 演讲备注
    ├── 01_封面.md          # 按文件名匹配
    └── 02_概述.md
```

## 使用限制

- SVG文件需包含正确的viewBox属性
- 建议使用后处理完成的svg_final目录导出
- 复杂SVG可能需要手动调整兼容性

## 依赖项

- python-pptx
- cairosvg 或 svglib+reportlab (用于PNG渲染)
- PyMuPDF (PDF转换)
- requests+beautifulsoup4 (网页转换)

## PPT Master 根目录

```
f:\file_sum\python\ppt-tools\ppt-master\
```

**项目输出目录**:
- 默认输出到**当前工作目录**
- 可用 `--dir` 指定其他目录
- 目录结构: `{项目名称}_{格式}_{YYYYMMDD}/`

---

## 内容生成质量标准

### 每页内容密度标准

| 页面类型 | 最小要点数 | 文字行数 | 图表/可视化 |
|----------|-----------|---------|------------|
| 封面 | 1-2 | 3-5行 | 可选背景图 |
| 目录/议程 | 4-8 | 8-12行 | 可选图标 |
| 执行摘要 | 3-5 | 10-15行 | 推荐KPI卡片 |
| 内容页-数据型 | 2-4 | 6-10行 | 必须有图表 |
| 内容页-概念型 | 3-5 | 12-18行 | 推荐图标/流程图 |
| 总结/结语 | 3-5 | 8-12行 | 可选行动号召 |

### 核心信息（Headline）写作原则

| 类型 | ❌ 错误示例（描述性） | ✅ 正确示例（结论性） |
|------|----------------------|----------------------|
| 市场分析 | "市场规模分析" | "中国市场规模3年内将翻倍，达500亿" |
| 财务表现 | "Q3财务数据" | "Q3净利润同比增长45%，创历史新高" |
| 竞争分析 | "竞争对手概况" | "我方市场份额反超竞品，位居行业第二" |

**信息提取要求**：
- 每个数据点必须有情境（对比基准、时间趋势、竞品参照）
- 每页必须有明确的核心信息（结论性标题），而非描述性标题
- 避免空泛陈述，如"市场表现良好"→ 应为"市场份额从15%增至22%"

### 内容完整性检查清单

生成 SVG 前，必须确认：
- [ ] 源文档的每个主要章节是否在大纲中有对应页面？
- [ ] 关键数据点是否全部提取并分配到具体页面？
- [ ] 每页是否有明确的核心信息（Headline）？
- [ ] 每页是否有 3-5 个支撑要点？
- [ ] 数据页是否有情境化对比？

---

## SVG 技术规范速查

> 📌 **核心记忆**：PPT 只认基础形状 + 内联样式 + 系统字体

### 禁止用法 vs 正确写法

| 场景 | ❌ 禁止 | ✅ 正确 |
|------|--------|--------|
| 填充透明 | `fill="rgba(255,255,255,0.1)"` | `fill="#FFFFFF" fill-opacity="0.1"` |
| 组透明度 | `<g opacity="0.2">...</g>` | 每个子元素单独设置 opacity |
| 图片透明 | `<image opacity="0.3"/>` | 图片后加遮罩层 `<rect fill="背景色" opacity="0.7"/>` |
| 多行文本 | `<foreignObject><div>...</div></foreignObject>` | `<text><tspan x="100" dy="24">行1</tspan>...</text>` |
| CSS类 | `<rect class="card"/>` + `<style>` | 内联样式 `<rect fill="#FFF" stroke="#E5E7EB"/>` |
| 箭头 | `marker-end="url(#arrow)"` | `<line.../><polygon points="195,194 210,200 195,206"/>` |
| **🚨 `&` 符号** | **`Actor & Critic`** | **`Actor &amp; Critic`** |
| **🚨 `<` 符号** | **`if x < 10`** | **`if x &lt; 10`** |
| **🚨 `>` 符号** | **`if x > 10`** | **`if x &gt; 10`** |

### 完整禁用功能清单

```
禁止使用：
- clipPath, mask, filter, fe* (滤镜)
- <style>, class, id选择器, 外部CSS
- foreignObject, 复杂 symbol+use
- textPath, @font-face (Web字体)
- animate, animateTransform, script
- marker, marker-end, marker-start
- rgba(), hsla(), CSS变量 var()

🚨 文本中禁止直接使用（必须转义）：
- & → 必须写成 &amp;  (如：Actor &amp; Critic)
- < → 必须写成 &lt;   (如：if x &lt; 10)
- > → 必须写成 &gt;   (如：if x &gt; 10)
```

### SVG 生成后自检清单

生成每页 SVG 后，执行以下检查：

**结构检查**：
- [ ] 无 `<foreignObject>` 元素
- [ ] 无 `<clipPath>` 或 `<mask>`
- [ ] 无 `<style>` 标签或 `class="..."` 属性
- [ ] 无 `rgba()` 颜色值

**画布检查**：
- [ ] `viewBox="0 0 {width} {height}"` 与画布尺寸一致
- [ ] `width` 和 `height` 属性与 viewBox 匹配

**透明度检查**：
- [ ] 无 `<g opacity=...>`（组透明度）
- [ ] 无 `<image ... opacity=...>`（图片透明度）
- [ ] 所有透明度使用 `fill-opacity` 或 `stroke-opacity`

**文本检查**：
- [ ] 多行文本使用 `<tspan>` 换行
- [ ] 字体使用系统字体栈
- [ ] **特殊字符已转义**：`<` → `&lt;`、`>` → `&gt;`、`&` → `&amp;`

### 常见渲染问题排查

| 问题 | 症状 | 解决方案 |
|------|------|----------|
| 图片不显示 | SVG 正常，PPT 中空白 | 运行 `finalize` 命令嵌入 Base64 |
| 透明度失效 | 半透明变不透明 | rgba() → #HEX + fill-opacity |
| 文字错位 | 文字位置偏移 | foreignObject → <text> + <tspan> |
| 箭头消失 | 流程图箭头不显示 | marker → <line> + <polygon> |
| 内容显示不全 | 比例错误 | 检查 viewBox 与画布尺寸匹配 |
| **文本解析失败** | **SVG 无法渲染/PPT 内容空白** | **特殊字符未转义** |

### 特殊字符转义（关键！）

> 🚨🚨🚨 **致命错误警告** 🚨🚨🚨
>
> SVG 是 XML 格式，**文本中的 `&` `<` `>` 必须转义**，否则整个 SVG 文件将**无法解析**，导致：
> - 浏览器无法渲染 SVG
> - PowerPoint 显示空白页面
> - finalize/export 命令报错

### ⚠️ `&` 符号是最常见的错误来源！

**技术术语、英文短语中经常出现 `&`，必须写成 `&amp;`：**

| ❌ 错误写法（会导致渲染失败） | ✅ 正确写法 |
|------------------------------|------------|
| `Actor & Critic` | `Actor &amp; Critic` |
| `Q&A` | `Q&amp;A` |
| `R&D` | `R&amp;D` |
| `AT&T` | `AT&amp;T` |
| `P&L` | `P&amp;L` |
| `M&A` | `M&amp;A` |
| `Supply & Demand` | `Supply &amp; Demand` |
| `Pros & Cons` | `Pros &amp; Cons` |
| `Terms & Conditions` | `Terms &amp; Conditions` |

### 完整转义规则表

| 字符 | 转义写法 | 典型场景 |
|------|----------|----------|
| **`&`** | **`&amp;`** | **术语：`Actor &amp; Critic`、`R&amp;D`、`Q&amp;A`** |
| `<` | `&lt;` | 代码：`if action &lt; 0` |
| `>` | `&gt;` | 代码：`if action &gt; 0` |

### 代码示例

```xml
<!-- ❌ 错误：直接使用 & 会导致 XML 解析失败 -->
<text>Actor & Critic</text>
<text>R&D Department</text>
<text>if action > 0</text>

<!-- ✅ 正确：转义后 PowerPoint 能正确显示 -->
<text>Actor &amp; Critic</text>
<text>R&amp;D Department</text>
<text>if action &gt; 0</text>
```

> 📌 **记忆口诀**：
> - **看到 `&` 就写 `&amp;`**
> - **看到 `<` 就写 `&lt;`**
> - **看到 `>` 就写 `&gt;`**
>
> PPT 不认 rgba、不认组透明、不认图片透明、不认 marker、**不认未转义的 `&` `<` `>`**
