#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""PDF信息提取工具"""

import pdfplumber
import sys

def extract_pdf_info(pdf_path, pages_to_show=5):
    """提取PDF基本信息和前几页内容"""
    with pdfplumber.open(pdf_path) as pdf:
        print(f"PDF文件: {pdf_path}")
        print(f"总页数: {len(pdf.pages)}")
        print("\n" + "="*80)

        # 提取前几页内容
        for i in range(min(pages_to_show, len(pdf.pages))):
            print(f"\n第 {i+1} 页内容:")
            print("-" * 80)
            text = pdf.pages[i].extract_text()
            if text:
                # 只显示前1000字符
                preview = text[:1000]
                print(preview)
                if len(text) > 1000:
                    print(f"\n... (该页还有 {len(text)-1000} 字符)")
            else:
                print("(该页无法提取文本，可能是图片页)")
            print("-" * 80)

if __name__ == "__main__":
    pdf_path = r"C:\Users\57626\Downloads\日本蜡烛图.pdf"
    extract_pdf_info(pdf_path, pages_to_show=3)
