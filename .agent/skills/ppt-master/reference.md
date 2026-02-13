# PPT Master Skill 技术参考

## 目录

- [概述](#概述)
- [目录结构](#目录结构)
- [工具模块](#工具模块)
- [配置选项](#配置选项)
- [常见问题](#常见问题)

---

## 概述

PPT Master 是一个专业PPT生成工具链，提供从内容到PPTX的完整转换流程。

**ppt-master 根目录**: `f:\file_sum\python\ppt-tools\ppt-master\`

**Skill 根目录**: `C:\Users\57626\.claude\skills\ppt-master\`

---

## 目录结构

### ppt-master 项目结构

```
f:\file_sum\python\ppt-tools\ppt-master\
├── tools/                    # 工具集
│   ├── svg_to_pptx.py        # SVG转PPTX核心
│   ├── finalize_svg.py       # SVG后处理
│   ├── project_manager.py    # 项目管理
│   ├── config.py             # 配置管理
│   ├── pdf_to_md.py          # PDF转Markdown
│   ├── web_to_md.py          # 网页转Markdown
│   └── ...
├── templates/                # 模板库
│   ├── charts/               # 图表模板
│   └── icons/                # SVG图标
├── roles/                    # AI角色定义
├── docs/                     # 文档
├── examples/                 # 示例
└── projects/                 # 用户项目目录
```

### Skill 目录结构

```
C:\Users\57626\.claude\skills\ppt-master\
├── SKILL.md                  # Skill主文件
├── reference.md              # 本技术文档
└── scripts/
    └── ppt_runner.py         # 命令行封装
```

---

## 工具模块

### svg_to_pptx.py - SVG转PPTX核心

**主要函数**:

```python
from svg_to_pptx import create_pptx_with_native_svg

success = create_pptx_with_native_svg(
    svg_files=list,           # SVG文件路径列表
    output_path=Path,         # 输出PPTX路径
    verbose=True,             # 详细输出
    transition=None,          # 页面切换效果
    transition_duration=0.5,  # 切换持续时间
    use_compat_mode=True,     # 兼容模式
    notes=dict,               # 演讲备注
    enable_notes=True         # 启用备注
)
```

**支持的页面切换效果**:
- `fade` - 淡入淡出
- `push` - 推送
- `wipe` - 擦除
- `split` - 分割
- `reveal` - 揭示
- `cover` - 覆盖
- `random` - 随机

### finalize_svg.py - SVG后处理

**处理步骤**:
1. 嵌入图标 - 将图标转换为内联SVG
2. 智能裁剪 - 优化图片裁剪区域
3. 修复宽高比 - 调整图片比例
4. 嵌入图片 - Base64编码图片
5. 文本扁平化 - 字体转路径
6. 圆角转Path - 圆角矩形转SVG路径

**使用方式**:

```python
from finalize_svg import finalize_project

options = {
    'embed_icons': True,
    'crop_images': True,
    'fix_aspect': True,
    'embed_images': True,
    'flatten_text': True,
    'fix_rounded': True,
}

success = finalize_project(project_path, options, quiet=False)
```

### project_manager.py - 项目管理

**主要类**:

```python
from project_manager import ProjectManager

manager = ProjectManager(base_dir='projects')

# 创建项目
project_path = manager.init_project(
    name='项目名称',
    canvas_format='ppt169',
    design_style='consulting'
)

# 验证项目
is_valid, errors, warnings = manager.validate_project(project_path)

# 获取项目信息
info = manager.get_project_info(project_path)
```

### config.py - 配置

**画布格式**:

```python
from config import CANVAS_FORMATS, Config

# 访问画布格式
format_info = CANVAS_FORMATS['ppt169']
# {
#     'name': 'PPT 16:9',
#     'dimensions': '1280×720',
#     'viewBox': '0 0 1280 720',
#     'width': 1280,
#     'height': 720,
#     'aspect_ratio': '16:9',
#     'use_case': '现代投影设备、在线演示'
# }

# 获取所有格式
all_formats = Config.get_all_canvas_formats()

# 获取配色方案
colors = Config.get_color_scheme('consulting')
```

---

## 配置选项

### 画布格式详细配置

| 格式 | width | height | aspect_ratio |
|------|-------|--------|--------------|
| ppt169 | 1280 | 720 | 16:9 |
| ppt43 | 1024 | 768 | 4:3 |
| wechat | 900 | 383 | 2.35:1 |
| xiaohongshu | 1242 | 1660 | 3:4 |
| moments | 1080 | 1080 | 1:1 |
| story | 1080 | 1920 | 9:16 |
| banner | 1920 | 1080 | 16:9 |
| a4 | 1240 | 1754 | √2:1 |

### 设计风格

| 风格 | 标识符 | 场景 |
|------|--------|------|
| 通用灵活 | `general` | 通用场景 |
| 一般咨询 | `consulting` | 商务汇报、方案展示 |
| 顶级咨询 | `consultant_top` | 高端咨询项目 |

### 项目命名规范

项目目录名格式: `{项目名称}_{格式}_{YYYYMMDD}`

示例:
- `季度汇报_ppt169_20250122`
- `产品发布_xiaohongshu_20250115`
- `年度总结_ppt43_20250120`

---

## 常见问题

### Q1: SVG文件无法导出

确保:
1. SVG文件包含正确的 `viewBox` 属性
2. 使用后处理完成的 `svg_final` 目录
3. 路径使用引号包裹（Windows路径）

### Q2: 字体显示异常

PPTX中的字体取决于系统安装的字体。建议:
- 使用通用字体（微软雅黑、Arial等）
- 或在SVG中使用系统字体

### Q3: 页面切换效果不生效

可能原因:
1. 兼容模式被禁用 (`--no-compat`)
2. PowerPoint版本过低（需要2016+）

### Q4: 演讲备注不显示

确保:
1. 备注文件在 `notes/` 目录
2. 文件名匹配SVG页面序号
3. 使用Markdown格式

### Q5: 如何在不同路径调用

使用绝对路径:

```powershell
# 从任意目录
python "C:\Users\57626\.claude\skills\ppt-master\scripts\ppt_runner.py" create "项目名"
```

### Q6: 项目输出到哪里

默认输出到 `f:\file_sum\python\ppt-tools\ppt-master\projects\` 目录

### Q7: 如何只执行部分后处理

使用 `--only` 参数:

```powershell
python ppt_runner.py finalize "project" --only embed-icons crop-images
```

### Q8: 批量导出多个项目

```powershell
# 循环导出
for /f "delims=" %i in ('dir /b /ad projects\*_ppt169_*') do python ppt_runner.py export "projects\%i" -o "output\%i.pptx"
```

---

## 相关文件

| 文件 | 路径 |
|------|------|
| 角色定义 | `f:\file_sum\python\ppt-tools\ppt-master\roles\` |
| 图表模板 | `f:\file_sum\python\ppt-tools\ppt-master\templates\charts\` |
| SVG图标 | `f:\file_sum\python\ppt-tools\ppt-master\templates\icons\` |
| 文档目录 | `f:\file_sum\python\ppt-tools\ppt-master\docs\` |
| 示例项目 | `f:\file_sum\python\ppt-tools\ppt-master\examples\` |
