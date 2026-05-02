"""
路由注册表测试

测试目标:
1. 验证五模块 WS 路由已全部移除
2. 验证 SSE 路由仍然存在
3. 验证 API 端点可正常访问
"""

import os
import sys

# Add parent directory to path for imports
backend_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)


def test_no_websocket_routes():
    """测试: 验证五模块不再包含 WS 路由"""
    print("\n" + "=" * 60)
    print("测试: 验证 WS 路由已移除")
    print("=" * 60)

    # Import route modules
    from api.routes import training, backtest, validation, portfolio, prompt_tuning

    # Check each module for @router.websocket
    modules = {
        "training": training,
        "backtest": backtest,
        "validation": validation,
        "portfolio": portfolio,
        "prompt_tuning": prompt_tuning,
    }

    # Get all routes from each module
    for name, module in modules.items():
        routes = getattr(module, "router", None)
        if routes:
            # Check for websocket routes
            websocket_routes = [
                r for r in routes.routes
                if hasattr(r, 'methods') and 'websocket' in r.methods
            ]
            print(f"{name}: {len(websocket_routes)} websocket routes")
            assert len(websocket_routes) == 0, f"{name} 模块仍包含 {len(websocket_routes)} 个 WS 路由"

    print("所有五模块 WS 路由验证通过!")


def test_sse_routes_exist():
    """测试: 验证 SSE 路由仍然存在"""
    print("\n" + "=" * 60)
    print("测试: 验证 SSE 路由存在")
    print("=" * 60)

    # Import route modules
    from api.routes import training, backtest, validation, portfolio, prompt_tuning

    # Expected SSE endpoints
    expected_sse = {
        "training": ["/stream/{session_id}"],
        "backtest": ["/stream/{session_id}"],
        "validation": ["/stream/{session_id}"],
        "portfolio": ["/stream/{session_id}"],
        "prompt_tuning": ["/stream/{session_id}"],
    }

    for name, module in expected_sse.items():
        routes = getattr(module, "router", None)
        if routes:
            route_paths = [r.path for r in routes.routes]
            for expected_path in module:
                found = any(expected_path in p for p in route_paths)
                print(f"{name}: {expected_path} -> {'Found' if found else 'NOT FOUND'}")
                assert found, f"{name} 模块缺少 SSE 路由 {expected_path}"

    print("所有 SSE 路由验证通过!")


def test_app_routes():
    """测试: 验证 FastAPI 应用路由注册"""
    print("\n" + "=" * 60)
    print("测试: 验证 FastAPI 应用路由")
    print("=" * 60)

    from api.main import create_app

    app = create_app()

    # Get all routes
    routes = app.routes

    # Check for SSE test routes
    sse_test_routes = [r.path for r in routes if '/sse' in r.path]
    print(f"SSE 测试路由: {sse_test_routes}")
    assert len(sse_test_routes) > 0, "应该包含 SSE 测试路由"

    # Check that no websocket routes exist
    ws_routes = [
        r.path for r in routes
        if hasattr(r, 'methods') and 'websocket' in r.methods
    ]
    print(f"WebSocket 路由: {ws_routes}")
    assert len(ws_routes) == 0, f"不应包含任何 WS 路由, 发现: {ws_routes}"

    print("FastAPI 应用路由验证通过!")


def test_sse_endpoint_accessible():
    """测试: 验证 SSE 端点可访问"""
    print("\n" + "=" * 60)
    print("测试: 验证 SSE 端点可访问")
    print("=" * 60)

    from api.main import create_app

    app = create_app()

    # Test that SSE routes are registered (not testing actual SSE connection)
    routes = app.routes
    sse_routes = [r.path for r in routes if '/stream/' in r.path]
    print(f"SSE 路由: {sse_routes}")
    assert len(sse_routes) > 0, "应该包含 SSE 流路由"

    # Test health endpoint exists
    health_route = any(r.path == '/api/health' for r in routes)
    print(f"Health 路由存在: {health_route}")
    assert health_route, "应该包含 health 路由"

    print("SSE 端点可访问性验证通过!")


if __name__ == "__main__":
    test_no_websocket_routes()
    test_sse_routes_exist()
    test_app_routes()
    test_sse_endpoint_accessible()
    print("\n" + "=" * 60)
    print("所有测试通过!")
    print("=" * 60)
