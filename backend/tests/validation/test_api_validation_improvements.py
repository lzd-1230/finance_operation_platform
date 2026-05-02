"""
手动测试脚本：验证API端点的改进功能

测试场景：
1. /available-data 端点 - 列出所有可用股票
2. /predict-history 和 /predict-next - 使用不存在的股票代码
3. /predict-history 和 /predict_next - 使用存在的股票代码

运行此脚本前，请确保API服务器正在运行：
cd backend && python -m uvicorn api.main:app --port 8000
"""

import requests
import json

BASE_URL = "http://localhost:8000/api/validation"


def test_available_data():
    """测试1：列出所有可用股票"""
    print("\n" + "="*80)
    print("测试1：列出所有可用股票数据")
    print("="*80)

    response = requests.get(f"{BASE_URL}/available-data")

    if response.status_code == 200:
        data = response.json()
        print(f"✅ 成功！找到 {data['total']} 只股票")
        print(f"数据路径: {data['data_path']}")
        print("\n可用股票列表:")
        for stock in data['stocks'][:5]:  # 只显示前5个
            print(f"  - {stock['code']}: {stock['rows']} 行, 最新日期 {stock['latest_date']}")
        if data['total'] > 5:
            print(f"  ... 还有 {data['total'] - 5} 只股票")
    else:
        print(f"❌ 失败！状态码: {response.status_code}")
        print(response.text)


def test_nonexistent_stock_code():
    """测试2：使用不存在的股票代码"""
    print("\n" + "="*80)
    print("测试2：请求不存在的股票代码 (515880)")
    print("="*80)

    # 准备请求数据
    payload = {
        "model_path": "backend/model/PPO_60d563020L5F5R2H256U64K20DP0.2_unfixed_ex_5000.pth",
        "stock_code": "515880",  # 故意使用不存在的代码（应该是518880）
        "seq_length": 10,
        "num_predictions": 100
    }

    response = requests.post(
        f"{BASE_URL}/predict-history",
        json=payload,
        headers={"Content-Type": "application/json"}
    )

    if response.status_code == 404:
        error_detail = response.json()['detail']
        print("✅ 成功捕获不存在的股票代码！")
        print(f"\n错误信息:")
        print(f"  {error_detail['error']}")
        print(f"\n请求的代码: {error_detail['requested_code']}")
        print(f"可用股票数量: {error_detail['available_count']}")
        print(f"示例可用代码: {', '.join(error_detail['sample_available'][:5])}")
        print(f"\n提示: {error_detail['hint']}")
    else:
        print(f"❌ 预期状态码404，实际收到: {response.status_code}")
        print(response.text)


def test_existing_stock_code():
    """测试3：使用存在的股票代码"""
    print("\n" + "="*80)
    print("测试3：请求存在的股票代码 (563020)")
    print("="*80)

    # 准备请求数据
    payload = {
        "model_path": "backend/model/PPO_60d563020L5F5R2H256U64K20DP0.2_unfixed_ex_5000.pth",
        "stock_code": "563020",  # 使用存在的代码
        "seq_length": 10,
        "num_predictions": 50  # 减少预测数量以加快测试
    }

    print("发送请求...")
    response = requests.post(
        f"{BASE_URL}/predict-history",
        json=payload,
        headers={"Content-Type": "application/json"},
        timeout=30  # 设置超时
    )

    if response.status_code == 200:
        data = response.json()
        print("✅ 成功！预测完成")
        print(f"\n股票代码: {data['stock_code']}")
        print(f"总预测数: {data['total_predictions']}")
        print(f"方向准确率: {data['accuracy']}%")
        print(f"\n各类操作准确率:")
        for action_type, stats in data['direction_accuracy'].items():
            if stats['total'] > 0:
                print(f"  {action_type}: {stats['correct']}/{stats['total']} = {stats['rate']}%")
    else:
        print(f"❌ 失败！状态码: {response.status_code}")
        print(response.text[:500])  # 只显示前500字符


def main():
    """运行所有测试"""
    print("\n" + "="*80)
    print("股票数据验证错误处理改进 - 手动测试")
    print("="*80)

    try:
        # 测试1：列出可用数据
        test_available_data()

        # 测试2：不存在的股票代码
        test_nonexistent_stock_code()

        # 测试3：存在的股票代码（可选，可能需要较长时间）
        print("\n" + "="*80)
        print("是否要测试存在的股票代码？这可能需要30秒以上...")
        choice = input("输入 y 继续测试，其他键跳过: ").strip().lower()
        if choice == 'y':
            test_existing_stock_code()

        print("\n" + "="*80)
        print("测试完成！")
        print("="*80)

    except requests.exceptions.ConnectionError:
        print("\n❌ 错误：无法连接到API服务器")
        print("请确保API服务器正在运行:")
        print("  cd backend && python -m uvicorn api.main:app --port 8000")
    except Exception as e:
        print(f"\n❌ 测试过程中发生错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
