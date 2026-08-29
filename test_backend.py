#!/usr/bin/env python3
"""
简单测试后端服务
"""

import requests
import time

def test_backend():
    # 测试健康检查
    try:
        response = requests.get("http://localhost:8000/api/health", timeout=10)
        print(f"健康检查: {response.status_code == 200}")
        print(f"响应: {response.text}")
    except Exception as e:
        print(f"健康检查失败: {e}")

    # 测试模型列表
    try:
        response = requests.get("http://localhost:8000/api/models/", timeout=10)
        print(f"模型列表: {response.status_code == 200}")
        print(f"响应: {response.text[:200]}...")
    except Exception as e:
        print(f"模型列表失败: {e}")

if __name__ == "__main__":
    test_backend()