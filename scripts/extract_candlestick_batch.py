"""
批量提取《日本蜡烛图技术》核心章节内容
并自动总结实战精华
"""

import pdfplumber
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')

# 配置
PDF_PATH = r"C:\Users\57626\Downloads\日本蜡烛图.pdf"
OUTPUT_DIR = Path(r"F:\file_sum\python\Reinforcement-Learning-in-Finance_Minimal-implementation\docs\paper\candel")

def find_chapter_pages(pdf, chapter_keywords):
    """查找章节起始页"""
    for i in range(len(pdf.pages)):
        text = pdf.pages[i].extract_text()
        if text:
            for keyword in chapter_keywords:
                if keyword in text:
                    return i
    return None

def extract_chapter_content(pdf, start_page, num_pages=20):
    """提取章节内容"""
    content = []
    for i in range(start_page, min(start_page + num_pages, len(pdf.pages))):
        text = pdf.pages[i].extract_text()
        if text:
            content.append(f"\n=== 第{i+1}页 ===\n{text}")
    return "\n".join(content)

def main():
    print("正在打开PDF...")
    pdf = pdfplumber.open(PDF_PATH)
    print(f"PDF总页数: {len(pdf.pages)}")

    # 定义要提取的章节
    chapters = [
        {
            "name": "第4章_反转形态基础",
            "keywords": ["第四章", "反转形态"],
            "search_start": 40,
            "num_pages": 30
        },
        {
            "name": "第5章_星线",
            "keywords": ["第五章", "星线"],
            "search_start": 70,
            "num_pages": 25
        },
        {
            "name": "第6章_其他反转",
            "keywords": ["第六章", "其他反转"],
            "search_start": 95,
            "num_pages": 25
        },
        {
            "name": "第8章_十字线",
            "keywords": ["第八章", "神奇的十字线"],
            "search_start": 130,
            "num_pages": 20
        },
    ]

    # 提取每个章节
    for chapter in chapters:
        print(f"\n{'='*60}")
        print(f"正在查找: {chapter['name']}")

        # 在指定范围内搜索
        start_page = None
        for i in range(chapter['search_start'], min(chapter['search_start'] + 50, len(pdf.pages))):
            text = pdf.pages[i].extract_text()
            if text:
                for keyword in chapter['keywords']:
                    if keyword in text:
                        start_page = i
                        print(f"找到起始页: 第{i+1}页")
                        break
            if start_page is not None:
                break

        if start_page is None:
            print(f"❌ 未找到章节: {chapter['name']}")
            continue

        # 提取内容
        print(f"正在提取 {chapter['num_pages']} 页内容...")
        content = extract_chapter_content(pdf, start_page, chapter['num_pages'])

        # 保存原始内容
        output_path = OUTPUT_DIR / "extracted_raw" / f"{chapter['name']}_原始.txt"
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(content)

        print(f"✅ 已保存: {output_path}")
        print(f"   内容长度: {len(content)} 字符")

    pdf.close()
    print(f"\n{'='*60}")
    print("✅ 提取完成！")

if __name__ == "__main__":
    main()
