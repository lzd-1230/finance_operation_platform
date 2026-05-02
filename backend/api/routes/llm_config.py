"""
LLM Configuration API routes.

Provides CRUD operations for LLM agent settings and API connection testing.
Supports multiple LLM configuration profiles for different trading strategies.
"""

import os
import json
import httpx
import uuid
import datetime
from typing import Optional, List, Dict, Any, Tuple
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field


router = APIRouter()

# Configuration file path
CONFIG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "config")
CONFIG_FILE = os.path.join(CONFIG_DIR, "llm_settings.json")
PROFILES_DIR = os.path.join(CONFIG_DIR, "llm_profiles")

_profiles_cache: Dict[str, Any] = {
    "signature": None,
    "profiles": []
}


class LLMConfigRequest(BaseModel):
    """LLM configuration request model."""
    api_base_url: str = Field(default="https://api.openai.com/v1", description="API Base URL")
    api_key: str = Field(default="", description="API Key")
    model: str = Field(default="gpt-4o-mini", description="Model name")
    temperature: float = Field(default=0.1, ge=0.0, le=2.0, description="Temperature")
    include_history_days: int = Field(default=30, ge=1, le=100, description="History days for prompt")


class LLMProfileRequest(BaseModel):
    """LLM profile create/update request model."""
    name: str = Field(..., min_length=1, max_length=50, description="Profile name")
    description: str = Field(default="", max_length=200, description="Profile description")
    api_base_url: str = Field(default="https://api.openai.com/v1", description="API Base URL")
    api_key: str = Field(default="", description="API Key")
    model: str = Field(default="gpt-4o-mini", description="Model name")
    temperature: float = Field(default=0.1, ge=0.0, le=2.0, description="Temperature")
    include_history_days: int = Field(default=30, ge=1, le=100, description="History days for prompt")


class LLMProfileSummary(BaseModel):
    """LLM profile summary for listing."""
    id: str
    name: str
    description: str
    model: str
    has_api_key: bool


class LLMConfigResponse(BaseModel):
    """LLM configuration response model (with masked API key)."""
    api_base_url: str
    api_key_masked: str
    model: str
    temperature: float
    include_history_days: int
    has_api_key: bool


class TestConnectionRequest(BaseModel):
    """Test connection request model."""
    api_base_url: Optional[str] = None
    api_key: Optional[str] = None
    model: Optional[str] = None


class SystemPromptRequest(BaseModel):
    """System prompt save request model."""
    system_prompt: str = Field(..., description="System prompt text")
    profile_id: Optional[str] = Field(default=None, description="Optional profile ID to save to")


class SystemPromptResponse(BaseModel):
    """System prompt response model."""
    system_prompt: str
    profile_id: Optional[str] = None
    saved_at: str


def _load_config() -> dict:
    """Load configuration from file."""
    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            print(f"[LLMConfig] Error loading config: {e}")

    # Return default config
    return {
        "api_base_url": "https://api.openai.com/v1",
        "api_key": "",
        "model": "gpt-4o-mini",
        "temperature": 0.1,
        "include_history_days": 30
    }


def _save_config(config: dict) -> None:
    """Save configuration to file."""
    os.makedirs(CONFIG_DIR, exist_ok=True)
    with open(CONFIG_FILE, 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=2, ensure_ascii=False)


def _mask_api_key(api_key: str) -> str:
    """Mask API key for display."""
    if not api_key:
        return ""
    if len(api_key) <= 8:
        return "*" * len(api_key)
    return api_key[:4] + "*" * (len(api_key) - 8) + api_key[-4:]


@router.get("/config", response_model=LLMConfigResponse)
async def get_llm_config():
    """
    Get LLM configuration.

    Returns configuration with masked API key for security.
    """
    config = _load_config()

    return LLMConfigResponse(
        api_base_url=config.get("api_base_url", "https://api.openai.com/v1"),
        api_key_masked=_mask_api_key(config.get("api_key", "")),
        model=config.get("model", "gpt-4o-mini"),
        temperature=config.get("temperature", 0.1),
        include_history_days=config.get("include_history_days", 30),
        has_api_key=bool(config.get("api_key", ""))
    )


@router.post("/config")
async def save_llm_config(request: LLMConfigRequest):
    """
    Save LLM configuration.

    If api_key is empty and there's an existing key, preserve the existing key.
    """
    # Load existing config to preserve API key if not provided
    existing_config = _load_config()

    # Build new config
    new_config = {
        "api_base_url": request.api_base_url,
        "model": request.model,
        "temperature": request.temperature,
        "include_history_days": request.include_history_days
    }

    # Handle API key: only update if new key is provided
    if request.api_key:
        new_config["api_key"] = request.api_key
    else:
        # Preserve existing API key
        new_config["api_key"] = existing_config.get("api_key", "")

    _save_config(new_config)

    return {
        "status": "success",
        "message": "LLM configuration saved successfully",
        "config": {
            "api_base_url": new_config["api_base_url"],
            "api_key_masked": _mask_api_key(new_config["api_key"]),
            "model": new_config["model"],
            "temperature": new_config["temperature"],
            "include_history_days": new_config["include_history_days"],
            "has_api_key": bool(new_config["api_key"])
        }
    }


# ==================== System Prompt Management ====================

def _get_system_prompt_storage_path(profile_id: str = None) -> str:
    """Get the file path for system prompt storage."""
    if profile_id:
        return os.path.join(PROFILES_DIR, f"{profile_id}_system_prompt.json")
    return os.path.join(CONFIG_DIR, "system_prompt.json")


def _load_system_prompt(profile_id: str = None) -> str:
    """Load system prompt from file or profile."""
    # If profile_id is provided, try to load from profile first
    if profile_id:
        profile = _load_profile(profile_id)
        if profile and profile.get("system_prompt"):
            return profile["system_prompt"]

    # Try to load from dedicated system prompt file
    path = _get_system_prompt_storage_path(profile_id)
    if os.path.exists(path):
        try:
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                return data.get("system_prompt", "")
        except Exception as e:
            print(f"[SystemPrompt] Error loading: {e}")

    # Fallback to default from LLMConfig
    try:
        from core.config import LLMConfig
        return LLMConfig.system_prompt
    except ImportError:
        return ""


def _save_system_prompt_to_file(system_prompt: str, profile_id: str = None) -> str:
    """Save system prompt to file. Returns the saved timestamp."""
    path = _get_system_prompt_storage_path(profile_id)
    os.makedirs(os.path.dirname(path), exist_ok=True)

    data = {
        "system_prompt": system_prompt,
        "saved_at": datetime.datetime.now().isoformat()
    }

    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    return data["saved_at"]


@router.get("/system-prompt", response_model=SystemPromptResponse)
async def get_system_prompt(profile_id: Optional[str] = None):
    """
    Get the current system prompt.

    If profile_id is provided, loads from that profile.
    Otherwise loads from default storage.
    Falls back to the default system prompt from config.
    """
    system_prompt = _load_system_prompt(profile_id)

    return SystemPromptResponse(
        system_prompt=system_prompt,
        profile_id=profile_id,
        saved_at=datetime.datetime.now().isoformat()
    )


@router.post("/system-prompt")
async def save_system_prompt(request: SystemPromptRequest):
    """
    Save the system prompt.

    If profile_id is provided, saves to that profile's storage.
    Otherwise saves to default storage.
    """
    saved_at = _save_system_prompt_to_file(request.system_prompt, request.profile_id)

    return {
        "status": "success",
        "message": "System prompt saved successfully",
        "saved_at": saved_at,
        "profile_id": request.profile_id
    }


@router.post("/test")
async def test_llm_connection(request: TestConnectionRequest):
    """
    Test LLM API connection.

    Uses provided settings or falls back to saved config.
    Sends a simple request to verify API connectivity.
    """
    config = _load_config()

    # Use request values or fall back to config
    api_base_url = request.api_base_url or config.get("api_base_url", "https://api.openai.com/v1")
    api_key = request.api_key or config.get("api_key", "")
    model = request.model or config.get("model", "gpt-4o-mini")

    if not api_key:
        raise HTTPException(status_code=400, detail="API key is required for connection test")

    # Test connection
    try:
        # Normalize URL
        base_url = api_base_url.rstrip('/')
        if not base_url.endswith('/v1'):
            if '/v1' not in base_url:
                base_url = f"{base_url}/v1"

        chat_url = f"{base_url}/chat/completions"

        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(
                chat_url,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json"
                },
                json={
                    "model": model,
                    "messages": [
                        {"role": "user", "content": "Hello, this is a connection test. Reply with 'OK'."}
                    ],
                    "max_tokens": 10,
                    "temperature": 0.0
                }
            )

            if response.status_code == 200:
                data = response.json()
                reply = data.get("choices", [{}])[0].get("message", {}).get("content", "")
                return {
                    "status": "success",
                    "message": "Connection successful",
                    "details": {
                        "model": model,
                        "response": reply[:50],  # Truncate response
                        "api_base_url": api_base_url
                    }
                }
            elif response.status_code == 401:
                raise HTTPException(status_code=401, detail="Invalid API key")
            elif response.status_code == 404:
                raise HTTPException(status_code=404, detail=f"Model '{model}' not found or API endpoint invalid")
            else:
                error_detail = response.json() if response.headers.get("content-type", "").startswith("application/json") else response.text
                raise HTTPException(
                    status_code=response.status_code,
                    detail=f"API error: {error_detail}"
                )

    except httpx.ConnectError as e:
        raise HTTPException(status_code=503, detail=f"Connection failed: Cannot reach {api_base_url}")
    except httpx.TimeoutException:
        raise HTTPException(status_code=504, detail="Connection timeout")
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Connection test failed: {str(e)}")


@router.get("/models")
async def list_available_models():
    """
    List commonly used models.

    Returns a list of popular models that can be used with OpenAI-compatible APIs.
    """
    return {
        "models": [
            {
                "id": "gpt-4o-mini",
                "name": "GPT-4o Mini",
                "description": "Fast and cost-effective, good for most tasks",
                "provider": "OpenAI"
            },
            {
                "id": "gpt-4o",
                "name": "GPT-4o",
                "description": "Most capable OpenAI model",
                "provider": "OpenAI"
            },
            {
                "id": "gpt-4-turbo",
                "name": "GPT-4 Turbo",
                "description": "GPT-4 with improved performance",
                "provider": "OpenAI"
            },
            {
                "id": "gpt-3.5-turbo",
                "name": "GPT-3.5 Turbo",
                "description": "Fast and affordable",
                "provider": "OpenAI"
            },
            {
                "id": "claude-3-5-sonnet-20241022",
                "name": "Claude 3.5 Sonnet",
                "description": "Anthropic's balanced model",
                "provider": "Anthropic"
            },
            {
                "id": "claude-3-haiku-20240307",
                "name": "Claude 3 Haiku",
                "description": "Fast and efficient",
                "provider": "Anthropic"
            },
            {
                "id": "deepseek-chat",
                "name": "DeepSeek Chat",
                "description": "DeepSeek's chat model",
                "provider": "DeepSeek"
            },
            {
                "id": "qwen-turbo",
                "name": "Qwen Turbo",
                "description": "Alibaba's Qwen model",
                "provider": "Alibaba"
            },
            {
                "id": "Qwen3-Coder-Next",
                "name": "Qwen3-Coder-Next",
                "description": "Alibaba's latest code-specialized model with strong reasoning capabilities",
                "provider": "Alibaba"
            }
        ]
    }


def get_llm_config_dict(
    profile_id: str = None, custom_system_prompt: Optional[str] = None
) -> dict:
    """
    Get LLM configuration as dict for use by other modules.

    Args:
        profile_id: Optional profile ID. If provided, loads from that profile.
                   If None, loads from legacy config file.
        custom_system_prompt: Optional custom prompt for one-time override.

    This function is used by the backtest route to get saved LLM settings.
    """
    config: dict
    if profile_id:
        profile = _load_profile(profile_id)
        if profile:
            config = {
                "api_base_url": profile.get("api_base_url", "https://api.openai.com/v1"),
                "api_key": profile.get("api_key", ""),
                "model": profile.get("model", "gpt-4o-mini"),
                "temperature": profile.get("temperature", 0.1),
                "include_history_days": profile.get("include_history_days", 30)
            }
        else:
            config = _load_config()
    else:
        config = _load_config()

    resolved_system_prompt = _load_system_prompt(profile_id)
    if isinstance(custom_system_prompt, str) and custom_system_prompt.strip():
        resolved_system_prompt = custom_system_prompt
    config["system_prompt"] = resolved_system_prompt

    return config


# ==================== Profile Management ====================

def _invalidate_profiles_cache() -> None:
    """Invalidate in-memory profile list cache."""
    _profiles_cache["signature"] = None
    _profiles_cache["profiles"] = []


def _build_profiles_signature() -> Tuple[Tuple[str, int, int], ...]:
    """Build a stable signature for profile files."""
    if not os.path.exists(PROFILES_DIR):
        return tuple()

    signature: List[Tuple[str, int, int]] = []
    for entry in os.scandir(PROFILES_DIR):
        if not entry.is_file() or not entry.name.endswith(".json"):
            continue
        stat = entry.stat()
        signature.append((entry.name, stat.st_mtime_ns, stat.st_size))

    signature.sort(key=lambda item: item[0])
    return tuple(signature)


def _ensure_profiles_dir() -> None:
    """Create profiles directory and migrate legacy config if needed."""
    os.makedirs(PROFILES_DIR, exist_ok=True)

    # Check if migration is needed
    default_profile_path = os.path.join(PROFILES_DIR, "default.json")
    if not os.path.exists(default_profile_path) and os.path.exists(CONFIG_FILE):
        _migrate_legacy_config()


def _migrate_legacy_config() -> None:
    """Migrate legacy llm_settings.json to default profile."""
    try:
        legacy_config = _load_config()
        if legacy_config.get("api_key"):
            # Create default profile from legacy config
            default_profile = {
                "id": "default",
                "name": "默认配置",
                "description": "从旧配置迁移",
                "api_base_url": legacy_config.get("api_base_url", "https://api.openai.com/v1"),
                "api_key": legacy_config.get("api_key", ""),
                "model": legacy_config.get("model", "gpt-4o-mini"),
                "temperature": legacy_config.get("temperature", 0.1),
                "include_history_days": legacy_config.get("include_history_days", 30)
            }

            profile_path = os.path.join(PROFILES_DIR, "default.json")
            with open(profile_path, 'w', encoding='utf-8') as f:
                json.dump(default_profile, f, indent=2, ensure_ascii=False)

            _invalidate_profiles_cache()
            print(f"[LLMConfig] Migrated legacy config to default profile")
    except Exception as e:
        print(f"[LLMConfig] Error migrating legacy config: {e}")


def _load_profile(profile_id: str) -> Optional[dict]:
    """Load a profile by ID."""
    _ensure_profiles_dir()
    profile_path = os.path.join(PROFILES_DIR, f"{profile_id}.json")

    if os.path.exists(profile_path):
        try:
            with open(profile_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            print(f"[LLMConfig] Error loading profile {profile_id}: {e}")

    return None


def _save_profile(profile: dict) -> None:
    """Save a profile to file."""
    _ensure_profiles_dir()
    profile_id = profile.get("id")
    if not profile_id:
        raise ValueError("Profile must have an ID")

    profile_path = os.path.join(PROFILES_DIR, f"{profile_id}.json")
    with open(profile_path, 'w', encoding='utf-8') as f:
        json.dump(profile, f, indent=2, ensure_ascii=False)
    _invalidate_profiles_cache()


def _delete_profile(profile_id: str) -> bool:
    """Delete a profile by ID."""
    profile_path = os.path.join(PROFILES_DIR, f"{profile_id}.json")
    if os.path.exists(profile_path):
        os.remove(profile_path)
        _invalidate_profiles_cache()
        return True
    return False


def _list_profiles() -> List[dict]:
    """List all profiles."""
    _ensure_profiles_dir()

    signature = _build_profiles_signature()
    if _profiles_cache["signature"] == signature:
        return [profile.copy() for profile in _profiles_cache["profiles"]]

    profiles: List[dict] = []
    for filename, _, _ in signature:
        profile_id = filename[:-5]  # Remove .json
        profile_path = os.path.join(PROFILES_DIR, filename)
        try:
            with open(profile_path, 'r', encoding='utf-8') as f:
                profile = json.load(f)
        except Exception as e:
            print(f"[LLMConfig] Error loading profile {profile_id}: {e}")
            continue

        profiles.append({
            "id": profile.get("id", profile_id),
            "name": profile.get("name", profile_id),
            "description": profile.get("description", ""),
            "model": profile.get("model", "gpt-4o-mini"),
            "has_api_key": bool(profile.get("api_key", ""))
        })

    _profiles_cache["signature"] = signature
    _profiles_cache["profiles"] = profiles
    return [profile.copy() for profile in profiles]


# ==================== Profile API Endpoints ====================

@router.get("/profiles")
async def list_llm_profiles():
    """
    List all LLM configuration profiles.

    Returns a list of profile summaries (without sensitive data).
    """
    profiles = _list_profiles()
    return {"profiles": profiles}


@router.post("/profiles")
async def create_llm_profile(request: LLMProfileRequest):
    """
    Create a new LLM configuration profile.
    """
    # Generate unique ID
    profile_id = str(uuid.uuid4())[:8]

    # Build profile
    profile = {
        "id": profile_id,
        "name": request.name,
        "description": request.description,
        "api_base_url": request.api_base_url,
        "api_key": request.api_key,
        "model": request.model,
        "temperature": request.temperature,
        "include_history_days": request.include_history_days
    }

    _save_profile(profile)

    return {
        "status": "success",
        "message": f"Profile '{request.name}' created",
        "profile": {
            "id": profile_id,
            "name": request.name,
            "description": request.description,
            "model": request.model,
            "has_api_key": bool(request.api_key)
        }
    }


@router.get("/profiles/{profile_id}")
async def get_llm_profile(profile_id: str):
    """
    Get a specific LLM profile by ID.

    Returns profile details with masked API key.
    """
    profile = _load_profile(profile_id)

    if not profile:
        raise HTTPException(status_code=404, detail=f"Profile '{profile_id}' not found")

    return {
        "id": profile.get("id", profile_id),
        "name": profile.get("name", profile_id),
        "description": profile.get("description", ""),
        "api_base_url": profile.get("api_base_url", "https://api.openai.com/v1"),
        "api_key_masked": _mask_api_key(profile.get("api_key", "")),
        "model": profile.get("model", "gpt-4o-mini"),
        "temperature": profile.get("temperature", 0.1),
        "include_history_days": profile.get("include_history_days", 30),
        "has_api_key": bool(profile.get("api_key", ""))
    }


@router.put("/profiles/{profile_id}")
async def update_llm_profile(profile_id: str, request: LLMProfileRequest):
    """
    Update an existing LLM profile.

    If api_key is empty, preserves the existing key.
    """
    existing_profile = _load_profile(profile_id)

    if not existing_profile:
        raise HTTPException(status_code=404, detail=f"Profile '{profile_id}' not found")

    # Build updated profile
    updated_profile = {
        "id": profile_id,
        "name": request.name,
        "description": request.description,
        "api_base_url": request.api_base_url,
        "model": request.model,
        "temperature": request.temperature,
        "include_history_days": request.include_history_days
    }

    # Handle API key: only update if new key is provided
    if request.api_key:
        updated_profile["api_key"] = request.api_key
    else:
        updated_profile["api_key"] = existing_profile.get("api_key", "")

    _save_profile(updated_profile)

    return {
        "status": "success",
        "message": f"Profile '{request.name}' updated",
        "profile": {
            "id": profile_id,
            "name": request.name,
            "description": request.description,
            "model": request.model,
            "has_api_key": bool(updated_profile["api_key"])
        }
    }


@router.delete("/profiles/{profile_id}")
async def delete_llm_profile(profile_id: str):
    """
    Delete an LLM profile.

    Cannot delete the 'default' profile.
    """
    if profile_id == "default":
        raise HTTPException(status_code=400, detail="Cannot delete the default profile")

    if not _delete_profile(profile_id):
        raise HTTPException(status_code=404, detail=f"Profile '{profile_id}' not found")

    return {
        "status": "success",
        "message": f"Profile '{profile_id}' deleted"
    }


@router.post("/profiles/{profile_id}/test")
async def test_profile_connection(profile_id: str):
    """
    Test connection using a specific profile's settings.
    """
    profile = _load_profile(profile_id)

    if not profile:
        raise HTTPException(status_code=404, detail=f"Profile '{profile_id}' not found")

    api_key = profile.get("api_key", "")
    if not api_key:
        raise HTTPException(status_code=400, detail="Profile has no API key configured")

    # Reuse the test connection logic
    request = TestConnectionRequest(
        api_base_url=profile.get("api_base_url"),
        api_key=api_key,
        model=profile.get("model")
    )

    return await test_llm_connection(request)


# ==================== Judge LLM Configuration Resolver ====================

def resolve_judge_config(judge_config: dict) -> dict:
    """
    解析Judge LLM配置，自动加载Profile数据并合并。

    优先级：
    1. 如果配置中有 profile_id，从Profile加载配置
    2. 使用内联的 api_base_url, api_key, model 等字段
    3. 合并两者，内联字段覆盖Profile字段

    Args:
        judge_config: Judge配置字典，可能包含 profile_id 或内联配置

    Returns:
        dict: 完整的配置，包含 api_base_url, api_key, model, temperature, max_tokens
    """
    result = {}

    # Debug: print input config
    print(f"[resolve_judge_config] Input judge_config keys: {list(judge_config.keys())}")
    print(f"[resolve_judge_config] Input judge_config: {judge_config}")

    # Step 1: 如果有 profile_id，从Profile加载配置
    profile_id = judge_config.get("profile_id")
    print(f"[resolve_judge_config] Extracted profile_id: '{profile_id}'")

    if profile_id:
        print(f"[resolve_judge_config] Loading profile '{profile_id}'...")
        profile = _load_profile(profile_id)
        print(f"[resolve_judge_config] Profile loaded: {profile is not None}")

        if profile:
            # 从Profile读取配置
            model_from_profile = profile.get("model", "")
            print(f"[resolve_judge_config] model_from_profile = '{model_from_profile}' (type: {type(model_from_profile).__name__})")
            print(f"[resolve_judge_config] model_from_profile is truthy: {bool(model_from_profile)}")

            result = {
                "api_base_url": profile.get("api_base_url", "https://api.openai.com/v1"),
                "api_key": profile.get("api_key", ""),
                "model": model_from_profile if model_from_profile else "Qwen3-Coder-Next",
                "temperature": profile.get("temperature", 0.3),
                "include_history_days": profile.get("include_history_days", 30),
                "max_tokens": profile.get("max_tokens", 262144),  # 从 Profile 读取 max_tokens
            }
            print(f"[resolve_judge_config] Loaded profile '{profile_id}': model={result['model']}, api_base_url={result['api_base_url']}")
        else:
            print(f"[resolve_judge_config] Warning: Profile '{profile_id}' not found, using inline config")
            # Profile not found, use defaults
            result = {
                "api_base_url": "https://api.openai.com/v1",
                "api_key": "",
                "model": "Qwen3-Coder-Next",
                "temperature": 0.3,
                "include_history_days": 30,
                "max_tokens": 262144,
            }
    else:
        # 没有profile_id时使用默认值
        result = {
            "api_base_url": "https://api.openai.com/v1",
            "api_key": "",
            "model": "Qwen3-Coder-Next",
            "temperature": 0.3,
            "include_history_days": 30,
            "max_tokens": 262144,
        }

    # Step 2: 使用内联字段覆盖Profile配置
    # 注意：如果使用了 profile_id，只有当内联字段不是默认值时才覆盖
    # 这是为了避免 Pydantic model_dump() 的默认值覆盖 profile 的实际值

    # api_base_url (总是允许覆盖)
    if judge_config.get("api_base_url"):
        result["api_base_url"] = judge_config["api_base_url"]

    # api_key (如果提供，总是允许覆盖)
    if judge_config.get("api_key"):
        result["api_key"] = judge_config["api_key"]

    # model (只有在没有使用 profile_id 时才允许覆盖)
    # 因为 Pydantic 的 model_dump() 会包含默认的 model="gpt-4o"
    if not profile_id and judge_config.get("model"):
        result["model"] = judge_config["model"]
    elif profile_id and judge_config.get("model") and judge_config.get("model") != "gpt-4o":
        # 如果有 profile_id，只有显式设置了非默认的 model 才覆盖
        result["model"] = judge_config["model"]
        print(f"[resolve_judge_config] Overriding profile model with inline model: {judge_config.get('model')}")

    # temperature (如果提供)
    if judge_config.get("temperature") is not None:
        result["temperature"] = judge_config["temperature"]

    # max_tokens (如果提供)
    if judge_config.get("max_tokens") is not None:
        result["max_tokens"] = judge_config["max_tokens"]

    # 保留原始的 profile_id 以便参考
    if profile_id:
        result["profile_id"] = profile_id

    # Debug log
    print(f"[resolve_judge_config] Final config: model={result['model']}, api_base_url={result['api_base_url']}, has_api_key={bool(result['api_key'])}")

    return result
