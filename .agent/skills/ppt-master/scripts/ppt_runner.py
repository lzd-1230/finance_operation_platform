#!/usr/bin/env python3
r"""
PPT Master - Claude Code Skill 封装脚本

提供统一的命令行接口供 Claude Code 从任意路径调用。

用法:
    python "C:\Users\57626\.claude\skills\ppt-master\scripts\ppt_runner.py" create "项目名称"
    python "C:\Users\57626\.claude\skills\ppt-master\scripts\ppt_runner.py" export "project_path" -o output.pptx

作者: Claude Code
"""

import argparse
import json
import os
import sys
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Tuple

# ============================================================================
# 路径配置 - 使用绝对路径
# ============================================================================

# Skill 目录
SKILL_DIR = Path(__file__).parent.resolve()
SKILL_ROOT = SKILL_DIR.parent

# ppt-master 目录（固定位置）
PPT_MASTER_ROOT = Path(r"f:\file_sum\python\ppt-tools\ppt-master")
TOOLS_DIR = PPT_MASTER_ROOT / "tools"

# 将 tools 目录添加到 Python 路径
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

# ============================================================================
# 画布格式定义（本地定义，避免导入失败）
# ============================================================================

CANVAS_FORMATS = {
    'ppt169': {
        'name': 'PPT 16:9',
        'dimensions': '1280×720',
        'viewBox': '0 0 1280 720',
        'width': 1280,
        'height': 720,
        'aspect_ratio': '16:9',
        'use_case': '现代投影设备、在线演示'
    },
    'ppt43': {
        'name': 'PPT 4:3',
        'dimensions': '1024×768',
        'viewBox': '0 0 1024 768',
        'width': 1024,
        'height': 768,
        'aspect_ratio': '4:3',
        'use_case': '传统投影设备'
    },
    'wechat': {
        'name': '微信公众号头图',
        'dimensions': '900×383',
        'viewBox': '0 0 900 383',
        'width': 900,
        'height': 383,
        'aspect_ratio': '2.35:1',
        'use_case': '公众号文章配图'
    },
    'xiaohongshu': {
        'name': '小红书',
        'dimensions': '1242×1660',
        'viewBox': '0 0 1242 1660',
        'width': 1242,
        'height': 1660,
        'aspect_ratio': '3:4',
        'use_case': '小红书图文'
    },
    'moments': {
        'name': '朋友圈/Instagram',
        'dimensions': '1080×1080',
        'viewBox': '0 0 1080 1080',
        'width': 1080,
        'height': 1080,
        'aspect_ratio': '1:1',
        'use_case': '朋友圈/Instagram'
    },
    'story': {
        'name': 'Story/竖版',
        'dimensions': '1080×1920',
        'viewBox': '0 0 1080 1920',
        'width': 1080,
        'height': 1920,
        'aspect_ratio': '9:16',
        'use_case': '短视频封面'
    },
    'banner': {
        'name': '横版 Banner',
        'dimensions': '1920×1080',
        'viewBox': '0 0 1920 1080',
        'width': 1920,
        'height': 1080,
        'aspect_ratio': '16:9',
        'use_case': '网页横幅'
    },
    'a4': {
        'name': 'A4 打印',
        'dimensions': '1240×1754',
        'viewBox': '0 0 1240 1754',
        'width': 1240,
        'height': 1754,
        'aspect_ratio': '√2:1',
        'use_case': '打印文档'
    }
}

DESIGN_STYLES = {
    'general': '通用灵活',
    'consulting': '一般咨询',
    'consultant_top': '顶级咨询',
    'modern_tech': '现代科技',
    'pixel_retro': '像素复古',
    'zen_academic': '禅意学术'
}

COLOR_SCHEMES = {
    'consulting_blue': {'primary': '#005587', 'secondary': '#0076A8', 'accent': '#F5A623'},
    'tech_purple': {'primary': '#6366F1', 'secondary': '#06B6D4', 'accent': '#10B981'},
    'cyber_green': {'primary': '#00FF87', 'secondary': '#0DSEED', 'accent': '#FF006E'},
    'classical_gold': {'primary': '#C9A227', 'secondary': '#2C3E50', 'accent': '#8B4513'},
    'business_gray': {'primary': '#2D3436', 'secondary': '#636E72', 'accent': '#E17055'}
}

CHART_TEMPLATES = [
    'bar_chart', 'horizontal_bar', 'grouped_bar', 'line_chart', 'area_chart',
    'dual_axis_line', 'pie_chart', 'donut_chart', 'stacked_bar', 'kpi_card',
    'gauge', 'progress_bar', 'dumbbell', 'butterfly', 'bullet', 'waterfall',
    'radar', 'scatter', 'funnel', 'matrix', 'gantt', 'timeline', 'flowchart',
    'org_chart', 'boxplot', 'heatmap', 'pareto', 'sankey', 'treemap', 'bubble',
    'swot', 'porter_five_forces'
]

ICON_CATEGORIES = [
    'interface', 'arrow', 'chart', 'device', 'user', 'file', 'folder',
    'navigation', 'action', 'media', 'social', ' commerce', 'weather'
]


# ============================================================================
# 工具函数
# ============================================================================

def parse_project_name(dir_name: str) -> Dict[str, str]:
    """从项目目录名解析项目信息"""
    result = {
        'name': dir_name,
        'format': 'unknown',
        'format_name': '未知格式',
        'date': 'unknown',
        'date_formatted': '未知日期'
    }

    for fmt_key, fmt_info in CANVAS_FORMATS.items():
        if fmt_key in dir_name.lower():
            result['format'] = fmt_key
            result['format_name'] = fmt_info['name']
            break

    date_match = re.search(r'_(\d{8})$', dir_name)
    if date_match:
        date_str = date_match.group(1)
        result['date'] = date_str
        try:
            date_obj = datetime.strptime(date_str, '%Y%m%d')
            result['date_formatted'] = date_obj.strftime('%Y-%m-%d')
        except ValueError:
            pass

    return result


def find_svg_files(project_path: Path, source: str = 'final') -> Tuple[List[Path], Path]:
    """查找 SVG 文件"""
    source_map = {
        'output': project_path / 'svg_output',
        'final': project_path / 'svg_final'
    }

    source_dir = source_map.get(source, project_path / 'svg_final')
    svg_files = sorted(source_dir.glob('*.svg'))

    return svg_files, source_dir


def find_notes_files(project_path: Path, svg_files: List[Path]) -> Dict[int, str]:
    """查找演讲备注文件"""
    notes_dir = project_path / 'notes'
    if not notes_dir.exists():
        return {}

    notes = {}

    # 遍历 SVG 文件，按序号匹配
    for idx, svg_file in enumerate(svg_files, start=1):
        # 尝试多种文件名格式
        possible_names = [
            f"{idx:02d}_{svg_file.stem}.md",
            f"{idx:02d}.md",
            f"{idx}_{svg_file.stem}.md",
            f"{idx}.md",
            f"{svg_file.stem}.md",
        ]

        for name in possible_names:
            note_file = notes_dir / name
            if note_file.exists():
                notes[idx] = note_file.read_text(encoding='utf-8')
                break

    return notes


def markdown_to_plain_text(markdown_text: str) -> str:
    """将 Markdown 转换为纯文本"""
    import re

    # 移除 Markdown 格式
    text = re.sub(r'#+\s*', '', markdown_text)  # 标题
    text = re.sub(r'\*\*([^*]+)\*\*', r'\1', text)  # 粗体
    text = re.sub(r'\*([^*]+)\*', r'\1', text)  # 斜体
    text = re.sub(r'`([^`]+)`', r'\1', text)  # 行内代码
    text = re.sub(r'```[\s\S]*?```', '', text)  # 代码块
    text = re.sub(r'\[([^\]]+)\]\([^\)]+\)', r'\1', text)  # 链接
    text = re.sub(r'!\[([^\]]*)\]\([^\)]+\)', r'\1', text)  # 图片
    text = re.sub(r'^\s*[-*+]\s+', '', text, flags=re.MULTILINE)  # 列表
    text = re.sub(r'^\s*\d+\.\s+', '', text, flags=re.MULTILINE)  # 有序列表
    text = re.sub(r'\n{2,}', '\n\n', text)  # 多个空行
    text = re.sub(r'^\s+', '', text, flags=re.MULTILINE)  # 行首空格

    return text.strip()


# ============================================================================
# 主命令函数
# ============================================================================

def cmd_create(name: str, format_: str = 'ppt169', style: str = 'general',
               base_dir: str = None, color_scheme: str = None,
               charts: List[str] = None, icons: List[str] = None,
               layouts: List[str] = None) -> Dict:
    """创建新项目"""
    # 确定基础目录（默认使用当前工作目录）
    if base_dir:
        base_path = Path(base_dir)
    else:
        base_path = Path.cwd()  # 使用当前工作目录

    # 确保基础目录存在
    base_path.mkdir(parents=True, exist_ok=True)

    # 创建项目目录名
    date_str = datetime.now().strftime('%Y%m%d')
    project_dir_name = f"{name}_{format_}_{date_str}"
    project_path = base_path / project_dir_name

    if project_path.exists():
        return {
            'status': 'error',
            'message': f'项目目录已存在: {project_path}',
            'project_path': str(project_path)
        }

    # 创建目录结构
    project_path.mkdir(parents=True, exist_ok=True)
    (project_path / 'svg_output').mkdir(exist_ok=True)
    (project_path / 'svg_final').mkdir(exist_ok=True)
    (project_path / 'images').mkdir(exist_ok=True)
    (project_path / 'notes').mkdir(exist_ok=True)
    (project_path / 'templates').mkdir(exist_ok=True)

    # 获取画布格式信息
    canvas_info = CANVAS_FORMATS.get(format_, CANVAS_FORMATS['ppt169'])

    result = {
        'status': 'success',
        'project_path': str(project_path),
        'project_name': name,
        'canvas_format': format_,
        'canvas_format_name': canvas_info['name'],
        'canvas_dimensions': canvas_info['dimensions'],
        'design_style': style,
        'design_style_name': DESIGN_STYLES.get(style, style),
        'color_scheme': color_scheme,
        'charts': charts,
        'icons': icons,
        'layouts': layouts,
        'created_at': datetime.now().isoformat()
    }

    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def cmd_export(project_path: str, output_file: str = None, source: str = 'final',
               transition: str = None, transition_duration: float = 0.5,
               no_compat: bool = False, no_notes: bool = False) -> Dict:
    """导出 PPTX"""
    project_path = Path(project_path)

    if not project_path.exists():
        return {
            'status': 'error',
            'message': f'项目目录不存在: {project_path}'
        }

    # 查找 SVG 文件
    svg_files, source_dir = find_svg_files(project_path, source)

    if not svg_files:
        return {
            'status': 'error',
            'message': f'未找到 SVG 文件（搜索目录: {source_dir}）',
            'source_dir': str(source_dir)
        }

    # 确定输出文件
    if output_file:
        output_path = Path(output_file)
    else:
        output_path = project_path / f"{project_path.name}.pptx"

    # 确保输出目录存在
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # 查找演讲备注
    notes_dict = {}
    if not no_notes:
        notes_dict = find_notes_files(project_path, svg_files)

    # 导入并调用导出函数
    try:
        from svg_to_pptx import create_pptx_with_native_svg

        success = create_pptx_with_native_svg(
            svg_files=svg_files,
            output_path=output_path,
            verbose=True,
            transition=transition,
            transition_duration=transition_duration,
            use_compat_mode=not no_compat,
            notes=notes_dict,
            enable_notes=bool(notes_dict)
        )

        result = {
            'status': 'success' if success else 'error',
            'output_file': str(output_path),
            'slide_count': len(svg_files),
            'notes_count': len(notes_dict),
            'transition': transition,
            'compat_mode': not no_compat
        }

    except ImportError as e:
        result = {
            'status': 'error',
            'message': f'导入导出模块失败: {e}',
            'hint': '请确保在 ppt-master 目录下运行'
        }
    except Exception as e:
        result = {
            'status': 'error',
            'message': f'导出失败: {e}'
        }

    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def cmd_finalize(project_path: str, only: List[str] = None, quiet: bool = False) -> Dict:
    """SVG 后处理"""
    project_path = Path(project_path)

    if not project_path.exists():
        return {
            'status': 'error',
            'message': f'项目目录不存在: {project_path}'
        }

    # 默认处理选项
    options = {
        'embed_icons': True,
        'crop_images': True,
        'fix_aspect': True,
        'embed_images': True,
        'flatten_text': True,
        'fix_rounded': True,
    }

    # 如果指定了 only 选项
    if only:
        option_map = {
            'embed-icons': 'embed_icons',
            'crop-images': 'crop_images',
            'fix-aspect': 'fix_aspect',
            'embed-images': 'embed_images',
            'flatten-text': 'flatten_text',
            'fix-rounded': 'fix_rounded',
        }
        for opt in options:
            options[opt] = opt in [option_map.get(o, o) for o in only] if only else True

    try:
        from finalize_svg import finalize_project
        success = finalize_project(project_path, options, quiet=quiet)

        result = {
            'status': 'success' if success else 'error',
            'project_path': str(project_path),
            'options_applied': options
        }

    except ImportError:
        result = {
            'status': 'error',
            'message': '无法导入 finalize_svg 模块',
            'hint': '请确保在 ppt-master 目录下运行'
        }
    except Exception as e:
        result = {
            'status': 'error',
            'message': f'后处理失败: {e}'
        }

    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def cmd_validate(project_path: str) -> Dict:
    """验证项目"""
    project_path = Path(project_path)
    errors = []
    warnings = []

    if not project_path.exists():
        return {
            'status': 'error',
            'message': f'项目目录不存在: {project_path}',
            'valid': False
        }

    if not project_path.is_dir():
        return {
            'status': 'error',
            'message': f'不是有效的目录: {project_path}',
            'valid': False
        }

    # 检查必需文件
    spec_files = ['设计规范与内容大纲.md', 'design_specification.md', '设计规范.md']
    has_spec = any((project_path / f).exists() for f in spec_files)
    if not has_spec:
        errors.append('缺少设计规范文件（建议文件名: 设计规范与内容大纲.md）')

    # 检查 svg_output 目录
    svg_output = project_path / 'svg_output'
    if not svg_output.exists():
        errors.append('缺少 svg_output 目录')
    else:
        svg_files = list(svg_output.glob('*.svg'))
        if len(svg_files) == 0:
            warnings.append('svg_output 目录为空')

    # 检查 svg_final 目录
    svg_final = project_path / 'svg_final'
    if not svg_final.exists():
        warnings.append('缺少 svg_final 目录（运行 finalize 命令生成）')
    else:
        final_files = list(svg_final.glob('*.svg'))
        if len(final_files) == 0:
            warnings.append('svg_final 目录为空')

    is_valid = len(errors) == 0

    result = {
        'status': 'valid' if is_valid else 'invalid',
        'valid': is_valid,
        'project_path': str(project_path),
        'errors': errors,
        'warnings': warnings
    }

    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def cmd_info(project_path: str) -> Dict:
    """获取项目信息"""
    project_path = Path(project_path)

    if not project_path.exists():
        return {
            'status': 'error',
            'message': f'项目目录不存在: {project_path}'
        }

    # 解析项目名
    project_info = parse_project_name(project_path.name)

    # 统计文件
    svg_output_count = len(list((project_path / 'svg_output').glob('*.svg'))) if (project_path / 'svg_output').exists() else 0
    svg_final_count = len(list((project_path / 'svg_final').glob('*.svg'))) if (project_path / 'svg_final').exists() else 0
    notes_count = len(list((project_path / 'notes').glob('*.md'))) if (project_path / 'notes').exists() else 0
    images_count = len(list((project_path / 'images').glob('*'))) if (project_path / 'images').exists() else 0

    result = {
        'status': 'success',
        'project_path': str(project_path),
        'name': project_info['name'],
        'format': project_info['format'],
        'format_name': project_info['format_name'],
        'date': project_info['date_formatted'],
        'files': {
            'svg_output': svg_output_count,
            'svg_final': svg_final_count,
            'notes': notes_count,
            'images': images_count
        }
    }

    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def cmd_formats() -> Dict:
    """列出所有画布格式"""
    result = {
        'status': 'success',
        'formats': {}
    }

    for key, info in CANVAS_FORMATS.items():
        result['formats'][key] = {
            'name': info['name'],
            'dimensions': info['dimensions'],
            'viewBox': info['viewBox'],
            'aspect_ratio': info['aspect_ratio'],
            'use_case': info['use_case']
        }

    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def cmd_styles() -> Dict:
    """列出所有设计风格"""
    result = {
        'status': 'success',
        'styles': {}
    }

    for key, name in DESIGN_STYLES.items():
        result['styles'][key] = {
            'name': name,
            'description': f'{name}风格设计'
        }

    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def cmd_colors() -> Dict:
    """列出所有配色方案"""
    result = {
        'status': 'success',
        'color_schemes': {}
    }

    for key, colors in COLOR_SCHEMES.items():
        result['color_schemes'][key] = {
            'primary': colors['primary'],
            'secondary': colors['secondary'],
            'accent': colors['accent']
        }

    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def cmd_charts() -> Dict:
    """列出所有图表模板"""
    result = {
        'status': 'success',
        'charts': CHART_TEMPLATES
    }

    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def cmd_icons() -> Dict:
    """列出所有图标类别"""
    result = {
        'status': 'success',
        'icons': ICON_CATEGORIES
    }

    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def cmd_convert(source_path: str, output_dir: str = None) -> Dict:
    """内容转换（PDF/URL -> Markdown）"""
    import shutil

    source_path = Path(source_path)

    if not source_path.exists():
        return {
            'status': 'error',
            'message': f'源文件不存在: {source_path}'
        }

    output_dir = Path(output_dir) if output_dir else source_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    if source_path.suffix.lower() == '.pdf':
        try:
            from pdf_to_md import extract_pdf_to_markdown
            output_file = output_dir / f"{source_path.stem}.md"
            content = extract_pdf_to_markdown(str(source_path), str(output_file))

            result = {
                'status': 'success',
                'source': str(source_path),
                'output': str(output_file),
                'content_length': len(content)
            }
        except ImportError:
            result = {
                'status': 'error',
                'message': '无法导入 pdf_to_md 模块',
                'hint': '请确保在 ppt-master 目录下运行'
            }
        except Exception as e:
            result = {
                'status': 'error',
                'message': f'PDF转换失败: {e}'
            }

    elif source_path.suffix.lower() == '.md':
        output_file = output_dir / source_path.name
        shutil.copy(source_path, output_file)

        result = {
            'status': 'success',
            'source': str(source_path),
            'output': str(output_file)
        }

    else:
        result = {
            'status': 'error',
            'message': f'不支持的文件格式: {source_path.suffix}',
            'supported_formats': ['.pdf', '.md']
        }

    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


# ============================================================================
# 主程序
# ============================================================================

import re


def main():
    """主入口"""
    parser = argparse.ArgumentParser(
        description='PPT Master - Claude Code Skill 封装脚本',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    subparsers = parser.add_subparsers(dest='action', help='可用操作')

    # create
    parser_create = subparsers.add_parser('create', help='创建新项目')
    parser_create.add_argument('name', help='项目名称')
    parser_create.add_argument('--format', default='ppt169',
                               choices=['ppt169', 'ppt43', 'wechat', 'xiaohongshu', 'moments', 'story', 'banner', 'a4'],
                               help='画布格式')
    parser_create.add_argument('--style', default='general',
                               choices=['general', 'consulting', 'consultant_top', 'modern_tech', 'pixel_retro', 'zen_academic'],
                               help='设计风格')
    parser_create.add_argument('--dir', default=None,
                               help='项目基础目录（默认: projects）')
    parser_create.add_argument('--color-scheme', default=None,
                               choices=list(COLOR_SCHEMES.keys()),
                               help='配色方案')
    parser_create.add_argument('--charts', default=None,
                               help='常用图表类型（逗号分隔）')
    parser_create.add_argument('--icons', default=None,
                               help='图标类别（逗号分隔）')
    parser_create.add_argument('--layout', default=None,
                               help='页面布局类型（逗号分隔）')

    # export
    parser_export = subparsers.add_parser('export', help='导出PPTX')
    parser_export.add_argument('project_path', help='项目路径')
    parser_export.add_argument('-o', '--output', default=None, help='输出文件路径')
    parser_export.add_argument('-s', '--source', default='final',
                               choices=['output', 'final'], help='SVG来源目录')
    parser_export.add_argument('-t', '--transition', default=None,
                               choices=['fade', 'push', 'wipe', 'split', 'reveal', 'cover', 'random'],
                               help='页面切换效果')
    parser_export.add_argument('--transition-duration', type=float, default=0.5, help='切换持续时间')
    parser_export.add_argument('--no-compat', action='store_true', help='禁用兼容模式')
    parser_export.add_argument('--no-notes', action='store_true', help='禁用演讲备注')

    # finalize
    parser_finalize = subparsers.add_parser('finalize', help='SVG后处理')
    parser_finalize.add_argument('project_path', help='项目路径')
    parser_finalize.add_argument('--only', nargs='+',
                                 choices=['embed-icons', 'crop-images', 'fix-aspect', 'embed-images', 'flatten-text', 'fix-rounded'],
                                 help='只执行指定处理')
    parser_finalize.add_argument('-q', '--quiet', action='store_true', help='安静模式')

    # convert
    parser_convert = subparsers.add_parser('convert', help='内容转换')
    parser_convert.add_argument('source', help='源文件路径')
    parser_convert.add_argument('-o', '--output', default=None, help='输出目录')

    # validate
    parser_validate = subparsers.add_parser('validate', help='验证项目')
    parser_validate.add_argument('project_path', help='项目路径')

    # info
    parser_info = subparsers.add_parser('info', help='查看项目信息')
    parser_info.add_argument('project_path', help='项目路径')

    # formats
    subparsers.add_parser('formats', help='列出画布格式')

    # styles
    subparsers.add_parser('styles', help='列出设计风格')

    # colors
    subparsers.add_parser('colors', help='列出配色方案')

    # charts
    subparsers.add_parser('charts', help='列出图表模板')

    # icons
    subparsers.add_parser('icons', help='列出图标类别')

    args = parser.parse_args()

    if not args.action:
        parser.print_help()
        sys.exit(1)

    # 执行操作
    if args.action == 'create':
        charts = args.charts.split(',') if args.charts else None
        icons = args.icons.split(',') if args.icons else None
        layouts = args.layout.split(',') if args.layout else None
        cmd_create(args.name, args.format, args.style, args.dir,
                   args.color_scheme, charts, icons, layouts)
    elif args.action == 'export':
        cmd_export(args.project_path, args.output, args.source,
                   args.transition, args.transition_duration,
                   args.no_compat, args.no_notes)
    elif args.action == 'finalize':
        cmd_finalize(args.project_path, args.only, args.quiet)
    elif args.action == 'convert':
        cmd_convert(args.source, args.output)
    elif args.action == 'validate':
        cmd_validate(args.project_path)
    elif args.action == 'info':
        cmd_info(args.project_path)
    elif args.action == 'formats':
        cmd_formats()
    elif args.action == 'styles':
        cmd_styles()
    elif args.action == 'colors':
        cmd_colors()
    elif args.action == 'charts':
        cmd_charts()
    elif args.action == 'icons':
        cmd_icons()


if __name__ == '__main__':
    main()
