"""
《日本蜡烛图技术》精华提取脚本

功能：
- 从PDF中提取指定章节内容
- 文本清洗和格式化
- 自动生成结构化Markdown文档
"""

import pdfplumber
import re
from pathlib import Path
from typing import List, Tuple, Dict


class CandlestickKnowledgeExtractor:
    """蜡烛图知识提取器"""

    def __init__(self, pdf_path: str, output_base_dir: str):
        self.pdf_path = pdf_path
        self.output_base_dir = Path(output_base_dir)
        self.output_base_dir.mkdir(parents=True, exist_ok=True)

    def extract_pages(self, start_page: int, end_page: int) -> str:
        """
        提取指定页码范围的文本

        Args:
            start_page: 起始页码（从1开始）
            end_page: 结束页码（包含）

        Returns:
            提取的文本内容
        """
        text_content = []

        with pdfplumber.open(self.pdf_path) as pdf:
            # PDF页码从0开始，用户输入从1开始
            for page_num in range(start_page - 1, end_page):
                if page_num >= len(pdf.pages):
                    break

                page = pdf.pages[page_num]
                text = page.extract_text()

                if text:
                    text_content.append(f"\n--- 第{page_num + 1}页 ---\n")
                    text_content.append(text)

        return "\n".join(text_content)

    def clean_text(self, text: str) -> str:
        """
        清洗文本内容

        - 移除多余空白
        - 修复断行
        - 统一标点符号
        """
        # 移除页眉页脚常见内容
        text = re.sub(r'第\s*\d+\s*页.*?共\s*\d+\s*页', '', text)
        text = re.sub(r'\d+\s*/\s*\d+', '', text)

        # 移除多余空白
        text = re.sub(r'\n\s*\n\s*\n+', '\n\n', text)
        text = re.sub(r'[ \t]+', ' ', text)

        # 修复中文断行（连续的中文字符间的换行）
        text = re.sub(r'([\u4e00-\u9fff])\n([\u4e00-\u9fff])', r'\1\2', text)

        return text.strip()

    def extract_chapter(self, chapter_info: Dict) -> str:
        """
        提取单个章节并生成Markdown

        Args:
            chapter_info: 章节信息字典，包含：
                - title: 章节标题
                - start_page: 起始页码
                - end_page: 结束页码
                - sections: 小节列表（可选）

        Returns:
            格式化的Markdown内容
        """
        title = chapter_info['title']
        start_page = chapter_info['start_page']
        end_page = chapter_info['end_page']

        print(f"正在提取：{title} (第{start_page}-{end_page}页)")

        # 提取原始文本
        raw_text = self.extract_pages(start_page, end_page)

        # 清洗文本
        cleaned_text = self.clean_text(raw_text)

        # 生成Markdown
        markdown = self._format_as_markdown(title, cleaned_text, chapter_info)

        return markdown

    def _format_as_markdown(self, title: str, content: str, chapter_info: Dict) -> str:
        """
        将提取的内容格式化为Markdown

        这个方法会：
        1. 添加标题和元信息
        2. 识别并格式化小节
        3. 提取要点列表
        4. 添加总结框架
        """
        md_lines = [
            f"# {title}",
            "",
            f"> 📖 **来源**：《日本蜡烛图技术（第2版）》",
            f"> 📄 **页码**：第{chapter_info['start_page']}-{chapter_info['end_page']}页",
            "",
            "---",
            "",
            "## 原文内容",
            "",
            content,
            "",
            "---",
            "",
            "## 核心要点提炼",
            "",
            "### 主要概念",
            "",
            "（待整理）",
            "",
            "### 关键形态/技术",
            "",
            "（待整理）",
            "",
            "### 实战应用",
            "",
            "（待整理）",
            "",
            "## 总结",
            "",
            "（待整理）",
            "",
        ]

        return "\n".join(md_lines)

    def save_markdown(self, content: str, filename: str, subdir: str = ""):
        """
        保存Markdown文件

        Args:
            content: Markdown内容
            filename: 文件名（不含路径）
            subdir: 子目录（相对于output_base_dir）
        """
        if subdir:
            output_dir = self.output_base_dir / subdir
            output_dir.mkdir(parents=True, exist_ok=True)
        else:
            output_dir = self.output_base_dir

        output_path = output_dir / filename

        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(content)

        print(f"✅ 已保存：{output_path}")


def get_chapter_definitions() -> Dict[str, List[Dict]]:
    """
    定义所有章节的页码范围

    根据PDF目录结构定义各章节
    注意：这些页码需要根据实际PDF调整
    """
    return {
        "priority_1": [
            {
                "title": "第4章：反转形态（基础）",
                "start_page": 50,  # 需要根据实际PDF调整
                "end_page": 85,
                "output_file": "03_反转形态_基础.md",
                "output_dir": "01_基础知识",
                "sections": ["锤子线", "吊颈线", "吞没形态", "乌云盖顶", "刺透形态"]
            },
            {
                "title": "第5章：星线形态",
                "start_page": 86,
                "end_page": 110,
                "output_file": "04_反转形态_星线.md",
                "output_dir": "01_基础知识",
                "sections": ["启明星", "黄昏星", "十字星", "流星", "倒锤子"]
            },
            {
                "title": "第8章：神奇的十字线",
                "start_page": 140,
                "end_page": 160,
                "output_file": "07_十字线.md",
                "output_dir": "01_基础知识",
                "sections": ["十字线的类型", "市场意义", "组合应用"]
            }
        ],
        "priority_2": [
            {
                "title": "第6章：其他反转形态",
                "start_page": 111,
                "end_page": 139,
                "output_file": "05_反转形态_高级.md",
                "output_dir": "01_基础知识",
                "sections": ["孕线", "平头", "捉腰带", "三只乌鸦", "白色三兵"]
            },
            {
                "title": "第7章：持续形态",
                "start_page": 161,
                "end_page": 180,
                "output_file": "06_持续形态.md",
                "output_dir": "01_基础知识",
                "sections": ["窗口", "跳空并列阴阳线", "三法"]
            }
        ],
        "priority_3": [
            {
                "title": "第13章：蜡烛图与移动平均线",
                "start_page": 250,
                "end_page": 270,
                "output_file": "04_移动平均线.md",
                "output_dir": "02_组合应用"
            },
            {
                "title": "第14章：蜡烛图与摆动指数",
                "start_page": 271,
                "end_page": 295,
                "output_file": "05_摆动指数.md",
                "output_dir": "02_组合应用",
                "sections": ["RSI", "MACD", "随机指数"]
            },
            {
                "title": "第17章：东西方技术珠联璧合",
                "start_page": 320,
                "end_page": 350,
                "output_file": "07_价格目标.md",
                "output_dir": "02_组合应用"
            }
        ]
    }


def main():
    """主函数"""
    # 配置路径
    pdf_path = r"C:\Users\57626\Downloads\日本蜡烛图.pdf"
    output_dir = r"F:\file_sum\python\Reinforcement-Learning-in-Finance_Minimal-implementation\docs\paper\candel"

    # 创建提取器
    extractor = CandlestickKnowledgeExtractor(pdf_path, output_dir)

    # 获取章节定义
    chapters = get_chapter_definitions()

    print("=" * 60)
    print("《日本蜡烛图技术》精华提取")
    print("=" * 60)
    print()

    # 按优先级提取
    for priority_name, chapter_list in chapters.items():
        print(f"\n📚 {priority_name.upper()}")
        print("-" * 60)

        for chapter_info in chapter_list:
            try:
                # 提取章节
                markdown_content = extractor.extract_chapter(chapter_info)

                # 保存文件
                extractor.save_markdown(
                    content=markdown_content,
                    filename=chapter_info['output_file'],
                    subdir=chapter_info.get('output_dir', '')
                )

            except Exception as e:
                print(f"❌ 提取失败：{chapter_info['title']}")
                print(f"   错误：{str(e)}")
                continue

    print("\n" + "=" * 60)
    print("✅ 提取完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()
