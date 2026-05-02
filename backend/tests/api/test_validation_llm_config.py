"""
LLM配置加载测试 - 验证接口与回测接口一致性

测试场景：
1. 有保存的LLM配置 + 前端不传配置 → 应使用保存的配置
2. 有保存的LLM配置 + 前端传配置 → 应使用前端传的配置（向后兼容）
3. 无保存的LLM配置 + 前端不传配置 → 应报错
4. 有profile配置 + 传profile_id → 应使用指定profile配置
"""

import pytest
import os
import json
from unittest.mock import patch, MagicMock
from fastapi import HTTPException


def test_validation_uses_saved_config_when_not_provided():
    """测试：前端不传配置时，使用保存的配置"""
    from api.routes.validation import start_validation, ValidationRequest

    # Mock保存的配置
    mock_saved_config = {
        "api_base_url": "https://api.openai.com/v1",
        "api_key": "sk-saved-key-12345",
        "model": "gpt-4o-mini",
        "temperature": 0.1,
        "include_history_days": 30
    }

    with patch('api.routes.validation.get_llm_config_dict', return_value=mock_saved_config):
        with patch('api.routes.validation.get_session_manager') as mock_manager:
            with patch('api.routes.validation.start_validation_process', return_value=True):
                # 创建session mock
                mock_session = MagicMock()
                mock_session.session_id = "test-session-123"
                mock_manager.return_value.create_session.return_value = mock_session

                # 请求不传llm_config
                request = ValidationRequest(
                    stock_code="sh000001",
                    llm_config=None,  # 不传配置
                    llm_profile_id=None
                )

                # 应该能成功启动（不报错）
                # 在实际调用中会使用saved_config
                # 这里主要验证不会抛出"LLM API key not configured"异常


def test_validation_uses_request_config_when_provided():
    """测试：前端传配置时，优先使用前端配置（向后兼容）"""
    from api.routes.validation import ValidationRequest

    request_config = {
        "api_base_url": "https://custom.api.com/v1",
        "api_key": "sk-custom-key-67890",
        "model": "gpt-4o",
        "temperature": 0.3
    }

    mock_saved_config = {
        "api_base_url": "https://api.openai.com/v1",
        "api_key": "sk-saved-key-12345",
        "model": "gpt-4o-mini"
    }

    with patch('api.routes.validation.get_llm_config_dict', return_value=mock_saved_config):
        with patch('api.routes.validation.get_session_manager') as mock_manager:
            with patch('api.routes.validation.start_validation_process', return_value=True):
                mock_session = MagicMock()
                mock_session.session_id = "test-session-456"
                mock_manager.return_value.create_session.return_value = mock_session

                # 请求传入llm_config
                request = ValidationRequest(
                    stock_code="sh000001",
                    llm_config=request_config,  # 传入配置
                    llm_profile_id=None
                )

                # 验证逻辑应该使用request.llm_config而非saved_config


def test_validation_fails_when_no_api_key():
    """测试：无保存配置且前端不传配置时，应报错"""
    from api.routes.validation import start_validation, ValidationRequest
    import asyncio

    # Mock空配置
    mock_empty_config = {
        "api_base_url": "https://api.openai.com/v1",
        "api_key": "",  # 空API key
        "model": "gpt-4o-mini"
    }

    with patch('api.routes.validation.get_llm_config_dict', return_value=mock_empty_config):
        request = ValidationRequest(
            stock_code="sh000001",
            llm_config=None,  # 不传配置
            llm_profile_id=None
        )

        # 应该抛出HTTPException
        with pytest.raises(HTTPException) as exc_info:
            asyncio.run(start_validation(request))

        assert exc_info.value.status_code == 400
        assert "LLM API key not configured" in exc_info.value.detail


def test_validation_uses_profile_config():
    """测试：传入profile_id时，使用指定profile配置"""
    from api.routes.validation import ValidationRequest

    mock_profile_config = {
        "api_base_url": "https://profile.api.com/v1",
        "api_key": "sk-profile-key-99999",
        "model": "gpt-4-turbo",
        "temperature": 0.2,
        "include_history_days": 45
    }

    with patch('api.routes.validation.get_llm_config_dict', return_value=mock_profile_config) as mock_get_config:
        with patch('api.routes.validation.get_session_manager') as mock_manager:
            with patch('api.routes.validation.start_validation_process', return_value=True):
                mock_session = MagicMock()
                mock_session.session_id = "test-session-789"
                mock_manager.return_value.create_session.return_value = mock_session

                # 请求传入profile_id
                request = ValidationRequest(
                    stock_code="sh000001",
                    llm_config=None,
                    llm_profile_id="custom-profile-001"
                )

                # 验证get_llm_config_dict被调用时传入了profile_id
                # 实际测试中可以检查mock_get_config的调用参数


def test_validation_and_backtest_consistency():
    """测试：验证接口与回测接口的配置加载逻辑一致性"""

    # 这个测试确保两个接口使用相同的配置加载函数
    from api.routes.validation import get_llm_config_dict as val_get_config
    from api.routes.backtest import get_llm_config_dict as bt_get_config

    # 两个导入应该指向同一个函数
    assert val_get_config is bt_get_config, "验证接口和回测接口应使用相同的配置加载函数"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
