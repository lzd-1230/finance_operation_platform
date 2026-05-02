"""
OpenAI-compatible API client for LLM trading decisions.
"""

import os
import json
import re
import time
import asyncio
import threading
import signal
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from typing import Dict, Any, Optional, Tuple, Callable, Generator
import logging

logger = logging.getLogger(__name__)

# Default timeout values (in seconds)
DEFAULT_CONNECT_TIMEOUT = 30.0  # Connection timeout
DEFAULT_READ_TIMEOUT = 30.0  # Read timeout per chunk
DEFAULT_TOTAL_TIMEOUT = 60.0  # Total request timeout

# Try to use OpenAI SDK, fall back to httpx
try:
    from openai import OpenAI as OpenAIClient

    OPENAI_SDK_AVAILABLE = True
except ImportError:
    OPENAI_SDK_AVAILABLE = False
    import httpx

from core.config import LLMConfig


class CancelledException(Exception):
    """Exception raised when operation is cancelled."""

    pass


# Global thread pool for async streaming
_executor: Optional[ThreadPoolExecutor] = None


def _get_executor() -> ThreadPoolExecutor:
    """Get or create global thread pool executor."""
    global _executor
    if _executor is None:
        _executor = ThreadPoolExecutor(
            max_workers=4, thread_name_prefix="llm_streaming"
        )
    return _executor


def _shutdown_executor():
    """Shutdown the global executor."""
    global _executor
    if _executor is not None:
        _executor.shutdown(wait=False)
        _executor = None


class TimeoutException(Exception):
    """Exception raised when an operation times out."""

    pass


# Signal handling for graceful cancellation
_signal_received = False


def _setup_signal_handlers():
    """Setup signal handlers for graceful cancellation."""
    global _signal_received
    _signal_received = False

    def handler(signum, frame):
        global _signal_received
        _signal_received = True
        print(f"[LLMClient] Received signal {signum}, marking for cancellation")

    # Register handlers for common termination signals
    try:
        signal.signal(signal.SIGINT, handler)
        signal.signal(signal.SIGTERM, handler)
    except (ValueError, OSError):
        # Signal registration may fail in some environments
        pass


def check_signal_cancelled() -> bool:
    """Check if a termination signal has been received."""
    global _signal_received
    return _signal_received


def reset_signal_flag():
    """Reset the signal flag (for testing purposes)."""
    global _signal_received
    _signal_received = False


class TimeoutWrapper:
    """Context manager for timeout-protected operations."""

    def __init__(self, timeout_seconds: float = DEFAULT_TOTAL_TIMEOUT):
        self.timeout_seconds = timeout_seconds
        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="timeout_wrapper"
        )

    def __enter__(self):
        self._future = self._executor.submit(time.sleep, 0)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self._executor.shutdown(wait=False)
        return False

    def run_with_timeout(self, func, *args, **kwargs):
        """Run a function with timeout protection.

        Args:
            func: Callable to execute
            *args: Positional arguments for func
            **kwargs: Keyword arguments for func

        Returns:
            Result from func

        Raises:
            TimeoutException: If the operation times out
        """
        try:
            from concurrent.futures import wait, FIRST_COMPLETED

            # Submit the task
            future = self._executor.submit(func, *args, **kwargs)

            # Wait for completion or timeout
            done, _ = wait([future], timeout=self.timeout_seconds)

            if future in done:
                return future.result()
            else:
                # Cancel the future if it timed out
                future.cancel()
                raise TimeoutException(
                    f"Operation timed out after {self.timeout_seconds}s"
                )
        except FuturesTimeoutError:
            raise TimeoutException(f"Operation timed out after {self.timeout_seconds}s")


class LLMClient:
    """
    OpenAI-compatible API client for trading decisions.

    Supports any API that follows the OpenAI chat completion format,
    including OpenAI, Azure OpenAI, local LLMs (Ollama, vLLM, etc.).

    Uses OpenAI SDK by default if available, falls back to httpx.
    """

    def __init__(self, config: Optional[LLMConfig] = None, log_callback: Optional[Callable[[str, str], None]] = None):
        """
        Initialize the LLM client.

        Args:
            config: LLMConfig instance. If None, uses default config.
            log_callback: Optional callback for debug logging (log_type, content) -> None
        """
        self.config = config or LLMConfig()

        # Debug log callback for forwarding parse events to frontend
        self._log_callback = log_callback

        # Get API key from config or environment
        self.api_key = self.config.api_key or os.getenv("OPENAI_API_KEY", "")
        if not self.api_key:
            print(
                "[LLMClient] Warning: No API key provided. Set OPENAI_API_KEY environment variable."
            )

        # Initialize client (SDK or httpx)
        if OPENAI_SDK_AVAILABLE:
            print("[LLMClient] Using OpenAI SDK")
            self._init_openai_client()
        else:
            print("[LLMClient] OpenAI SDK not available, using httpx")
            self._init_httpx_client()

        # Statistics
        self.total_requests = 0
        self.total_tokens = 0
        self.failed_requests = 0
        self.timeout_count = 0

        # Cancellation callback
        self._cancel_check: Optional[Callable[[], bool]] = None

        # Keep latest raw output + parsing metadata for downstream persistence.
        self._last_output_meta: Dict[str, Any] = {
            "raw_text": "",
            "parse_status": "unknown",
            "parse_note": "",
        }

        # Stopping flag for cancellation (thread-safe)
        self._stopping = False
        self._stopping_lock = threading.Lock()

        # Active streaming task tracking
        self._active_task: Optional[asyncio.Task] = None

    def _init_openai_client(self):
        """Initialize OpenAI SDK client with explicit timeouts."""
        import httpx

        # httpx 1.0+ requires all four timeout parameters explicitly
        connect_timeout = getattr(
            self.config, "connect_timeout", DEFAULT_CONNECT_TIMEOUT
        )
        read_timeout = getattr(self.config, "read_timeout", DEFAULT_READ_TIMEOUT)
        # httpx 1.0+ Timeout signature: Timeout(connect=?, read=?, write=?, pool=?)
        timeout_config = httpx.Timeout(
            connect=connect_timeout,
            read=read_timeout,
            write=read_timeout,  # Use read_timeout for write as well
            pool=connect_timeout,  # Use connect_timeout for pool
        )
        self.sdk_client = OpenAIClient(
            api_key=self.api_key,
            base_url=self.config.api_base_url,
            timeout=timeout_config,
        )

    def _init_httpx_client(self):
        """Initialize httpx client (fallback) with explicit timeouts."""
        connect_timeout = getattr(
            self.config, "connect_timeout", DEFAULT_CONNECT_TIMEOUT
        )
        read_timeout = getattr(self.config, "read_timeout", DEFAULT_READ_TIMEOUT)
        self._httpx_client = httpx.Client(
            timeout=httpx.Timeout(read_timeout, connect=connect_timeout),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
        )

    def set_cancel_check(self, cancel_check: Optional[Callable[[], bool]]):
        """Set a callback to check if operation should be cancelled."""
        self._cancel_check = cancel_check

    def _check_cancelled(self):
        """Check if operation is cancelled and raise if so."""
        if self._cancel_check and self._cancel_check():
            raise CancelledException("Operation cancelled by user")

    def _log(self, log_type: str, content: str):
        """Send log message via callback if set.

        Args:
            log_type: Type of log (e.g., "input", "output", "action", "parsing")
            content: Log content
        """
        if self._log_callback:
            try:
                self._log_callback(log_type, content, 0)
            except Exception:
                pass

    def _set_last_output_meta(
        self,
        raw_text: Optional[str] = None,
        parse_status: Optional[str] = None,
        parse_note: Optional[str] = None,
    ) -> None:
        """Update latest raw output and parsing metadata."""
        if raw_text is not None:
            self._last_output_meta["raw_text"] = raw_text
        if parse_status is not None:
            self._last_output_meta["parse_status"] = parse_status
        if parse_note is not None:
            self._last_output_meta["parse_note"] = parse_note

    def get_last_output_meta(self) -> Dict[str, Any]:
        """Return a copy of latest output metadata."""
        return dict(self._last_output_meta)

    def _get_chat_endpoint(self) -> str:
        """Get the chat completion endpoint URL."""
        base = self.config.api_base_url.rstrip("/")
        return f"{base}/chat/completions"

    def chat_completion(
        self, messages: list, temperature: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        Send a chat completion request.

        Args:
            messages: List of message dicts with 'role' and 'content'
            temperature: Override default temperature

        Returns:
            API response as dict

        Raises:
            Exception: If all retries fail
            CancelledException: If operation is cancelled
        """
        last_error = None
        for attempt in range(self.config.max_retries):
            # Check for cancellation before each attempt
            self._check_cancelled()

            try:
                if OPENAI_SDK_AVAILABLE:
                    result = self._chat_completion_sdk(messages, temperature)
                else:
                    result = self._chat_completion_httpx(messages, temperature)

                self.total_requests += 1
                return result

            except Exception as e:
                last_error = e
                print(f"[LLMClient] Error on attempt {attempt + 1}: {e}")

                # Check for cancellation before sleeping
                self._check_cancelled()

                # Check if we should retry
                if self._should_retry(e):
                    self._interruptible_sleep(2**attempt)  # Exponential backoff
                else:
                    raise

        self.failed_requests += 1
        raise Exception(
            f"All {self.config.max_retries} retries failed. Last error: {last_error}"
        )

    def _should_retry(self, error: Exception) -> bool:
        """Determine if we should retry after an error."""
        if OPENAI_SDK_AVAILABLE:
            # OpenAI SDK errors
            from openai import (
                BadRequestError,
                AuthenticationError,
                RateLimitError,
                APIError,
            )

            if isinstance(error, (BadRequestError, AuthenticationError)):
                return False  # Don't retry client errors
            if isinstance(error, (RateLimitError, APIError)):
                return True  # Retry server errors and rate limits
            return True  # Default to retry for unknown errors
        else:
            # httpx errors
            if isinstance(error, httpx.HTTPStatusError):
                if error.response.status_code == 429:  # Rate limit
                    return True
                if error.response.status_code >= 500:  # Server error
                    return True
                if error.response.status_code < 500:  # Client error
                    return False
            if isinstance(error, httpx.TimeoutException):
                return True
            return True

    def _chat_completion_sdk(
        self, messages: list, temperature: Optional[float]
    ) -> Dict[str, Any]:
        """Send chat completion using OpenAI SDK."""
        response = self.sdk_client.chat.completions.create(
            model=self.config.model,
            messages=messages,
            temperature=temperature
            if temperature is not None
            else self.config.temperature,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )

        # Convert SDK response to dict format for compatibility
        result = {
            "choices": [{"message": {"content": response.choices[0].message.content}}],
            "usage": {
                "total_tokens": response.usage.total_tokens if response.usage else 0
            },
        }

        # Track token usage
        if response.usage:
            self.total_tokens += response.usage.total_tokens

        return result

    def _chat_completion_httpx(
        self, messages: list, temperature: Optional[float]
    ) -> Dict[str, Any]:
        """Send chat completion using httpx (fallback)."""
        payload = {
            "model": self.config.model,
            "messages": messages,
            "temperature": temperature
            if temperature is not None
            else self.config.temperature,
            "chat_template_kwargs": {"enable_thinking": False},
        }

        response = self._httpx_client.post(self._get_chat_endpoint(), json=payload)
        response.raise_for_status()
        result = response.json()

        # Track token usage
        if "usage" in result:
            self.total_tokens += result["usage"].get("total_tokens", 0)

        return result

    def _interruptible_sleep(self, seconds: float):
        """Sleep that can be interrupted by cancellation."""
        # Sleep in small increments, checking for cancellation
        increment = 0.1
        elapsed = 0.0
        while elapsed < seconds:
            self._check_cancelled()
            sleep_time = min(increment, seconds - elapsed)
            time.sleep(sleep_time)
            elapsed += sleep_time

    def get_trading_action(self, prompt: str) -> Tuple[float, str]:
        """
        Get a trading action from the LLM.

        Args:
            prompt: The formatted market data prompt

        Returns:
            Tuple of (action: float in [-1, 1], reasoning: str)
        """
        messages = [
            {"role": "system", "content": self.config.system_prompt},
            {"role": "user", "content": prompt},
        ]

        try:
            response = self.chat_completion(messages)
            content = response["choices"][0]["message"]["content"]
            self._set_last_output_meta(raw_text=content)

            # Parse the JSON response
            action, reasoning = self._parse_action_response(content)
            return action, reasoning

        except Exception as e:
            print(f"[LLMClient] Failed to get trading action: {e}")
            # Return hold action on failure
            self._set_last_output_meta(
                raw_text=f"Error: {str(e)}",
                parse_status="error",
                parse_note=str(e),
            )
            return 0.0, f"Error: {str(e)}"

    def stream_chat_completion(
        self,
        messages: list,
        temperature: Optional[float] = None,
        on_chunk: Optional[Callable[[str], None]] = None,
    ) -> Generator[str, None, str]:
        """
        Stream chat completion with real-time output.

        Args:
            messages: List of message dicts
            temperature: Override default temperature
            on_chunk: Callback for each chunk received

        Yields:
            Chunks of the response (for backward compatibility)

        Returns:
            Full response content
        """
        if not OPENAI_SDK_AVAILABLE:
            raise NotImplementedError("Streaming requires OpenAI SDK")

        self._check_cancelled()

        stream = self.sdk_client.chat.completions.create(
            model=self.config.model,
            messages=messages,
            temperature=temperature
            if temperature is not None
            else self.config.temperature,
            stream=True,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )

        full_content = ""

        try:
            # OpenAI SDK's stream=True returns a synchronous iterator,
            # not an async generator. We iterate it directly with timeout control via thread.
            import threading
            import queue

            # Queue to signal timeout
            timeout_queue = queue.Queue(maxsize=1)
            iteration_done = threading.Event()

            def timeout_monitor():
                """Monitor thread that signals timeout after 30 seconds."""
                import time
                time.sleep(120.0)
                if not iteration_done.is_set():
                    try:
                        timeout_queue.put_nowait(True)
                    except queue.Full:
                        pass

            # Start timeout monitor thread
            monitor_thread = threading.Thread(target=timeout_monitor, daemon=True)
            monitor_thread.start()

            try:
                for chunk in stream:
                    # Check for cancellation
                    self._check_cancelled()

                    # Check for timeout
                    try:
                        timeout_queue.get_nowait()
                        # Timeout reached
                        print(
                            f"[LLMClient] Stream timeout after 30 seconds, returning partial content: {full_content[:200]}..."
                        )
                        raise TimeoutException("Streaming timed out after 30 seconds")
                    except queue.Empty:
                        pass

                    if chunk.choices[0].delta.content:
                        content = chunk.choices[0].delta.content
                        full_content += content
                        yield content
                        if on_chunk:
                            on_chunk(content)
            finally:
                iteration_done.set()
                # Don't join the monitor thread - it's a daemon thread

        except TimeoutException:
            raise
        except CancelledException:
            raise
        except Exception as e:
            print(f"[LLMClient] Stream error: {e}")
            raise

    def stream_trading_action(
        self, prompt: str, on_chunk: Optional[Callable[[str], None]] = None
    ) -> Generator[str, None, Tuple[float, str]]:
        """
        Stream a trading action from the LLM with real-time output.

        Args:
            prompt: The formatted market data prompt
            on_chunk: Callback for each chunk received

        Yields:
            Chunks of the reasoning for real-time display

        Returns:
            Tuple of (action: float in [-1, 1], reasoning: str)
        """
        messages = [
            {"role": "system", "content": self.config.system_prompt},
            {"role": "user", "content": prompt},
        ]

        try:
            # Stream completion
            full_reasoning = ""
            for chunk in self.stream_chat_completion(messages, on_chunk=on_chunk):
                full_reasoning += chunk
            self._set_last_output_meta(raw_text=full_reasoning)

            # Parse the JSON response
            action, reasoning = self._parse_action_response(full_reasoning)

            # ✅ 新增: 验证提取的action与reasoning的一致性
            if action == 0.0 and any(
                keyword in reasoning for keyword in ["满仓", "加仓", "重仓"]
            ):
                print(f"[WARNING] Action提取异常: reasoning包含买入关键词但action=0.0")
                print(f"[WARNING] Reasoning末尾500字符: {full_reasoning[-500:]}")

            return action, reasoning

        except CancelledException:
            raise
        except Exception as e:
            # ✅ 改进: 记录完整错误上下文
            error_msg = f"LLM调用失败: {str(e)}"
            print(f"[LLMClient] {error_msg}")
            print(f"[LLMClient] Prompt前200字符: {prompt[:200]}")
            # ❌ 不再静默返回0.0，而是记录详细错误
            print(f"[LLMClient] Full error traceback:")
            import traceback

            traceback.print_exc()
            self._set_last_output_meta(
                raw_text=f"Error: {str(e)}",
                parse_status="error",
                parse_note=str(e),
            )
            return 0.0, f"Error: {str(e)}"

    def _parse_action_response(self, content: str) -> Tuple[float, str]:
        """
        增强的JSON提取策略,支持多种LLM输出格式.

        Args:
            content: Raw response content from LLM

        Returns:
            Tuple of (action: float, reasoning: str)
        """
        # Strategy 1: parse JSON after </think> for reasoning models.
        think_end_idx = content.rfind("</think>")
        if think_end_idx != -1:
            json_candidate = content[think_end_idx + len("</think>") :].strip()
            try:
                data = json.loads(json_candidate)
                action_val = data.get("action", 0.0)
                if isinstance(action_val, (int, float)):
                    action = max(-1.0, min(1.0, float(action_val)))
                    reasoning = data.get("reasoning", data.get("reason", ""))
                    self._set_last_output_meta(
                        parse_status="json_after_think",
                        parse_note="strategy_1",
                    )
                    self._log("parsing", f"策略1成功: 从</think>后提取到 action={action}")
                    return action, reasoning
            except json.JSONDecodeError:
                pass

        # Strategy 2: parse whole response as JSON directly.
        try:
            data = json.loads(content)
            action_val = data.get("action", 0.0)
            if isinstance(action_val, (int, float)):
                action = max(-1.0, min(1.0, float(action_val)))
                reasoning = data.get("reasoning", data.get("reason", ""))
                self._set_last_output_meta(
                    parse_status="json_full",
                    parse_note="strategy_2",
                )
                self._log("parsing", f"策略2成功: 直接解析到 action={action}")
                return action, reasoning
        except json.JSONDecodeError:
            pass

        # Strategy 3: reverse-search a strict JSON block containing action+reasoning.
        json_pattern = r'\{(?:[^{}]|(?:\{[^}]*\}))*"action"(?:[^{}]|(?:\{[^}]*\}))*"reasoning"(?:[^{}]|(?:\{[^}]*\}))*\}'
        matches = list(re.finditer(json_pattern, content, re.DOTALL))

        if matches:
            for match in reversed(matches):
                try:
                    data = json.loads(match.group())
                    action_val = data.get("action", 0.0)
                    if isinstance(action_val, (int, float)):
                        action = max(-1.0, min(1.0, float(action_val)))
                        reasoning = data.get("reasoning", data.get("reason", ""))
                        self._set_last_output_meta(
                            parse_status="json_reverse_strict",
                            parse_note="strategy_3",
                        )
                        self._log(
                            "parsing", f"策略3成功: 从倒序匹配提取到 action={action}"
                        )
                        return action, reasoning
                except json.JSONDecodeError:
                    continue

        # Strategy 4: loose JSON-like block with action field.
        json_pattern_loose = r'\{[^{}]*"action"\s*:\s*[\d\.\-]+[^{}]*\}'
        matches_loose = list(re.finditer(json_pattern_loose, content, re.DOTALL))

        if matches_loose:
            for match in reversed(matches_loose):
                try:
                    data = json.loads(match.group())
                    action_val = data.get("action", 0.0)
                    if isinstance(action_val, (int, float)):
                        action = max(-1.0, min(1.0, float(action_val)))
                        reasoning = data.get("reasoning", data.get("reason", ""))
                        self._set_last_output_meta(
                            parse_status="json_reverse_loose",
                            parse_note="strategy_4",
                        )
                        self._log("parsing", f"策略4成功: 从宽松匹配提取到 action={action}")
                        return action, reasoning
                except json.JSONDecodeError:
                    continue

        # Strategy 5: fallback to extracting numeric action only.
        action_match = re.search(r'"action"\s*:\s*(-?\d+\.?\d*)', content)
        if action_match:
            try:
                action = float(action_match.group(1))
                action = max(-1.0, min(1.0, action))
                self._set_last_output_meta(
                    parse_status="action_only_regex",
                    parse_note="strategy_5",
                )
                self._log("parsing", f"策略5成功: 从纯数字提取到 action={action}")
                return action, content
            except ValueError:
                pass

        # All parsing strategies failed.
        warning_msg = (
            f"[CRITICAL] LLM响应解析失败，使用默认action=0.0\n"
            f"Content长度: {len(content)}\n"
            f"Content末尾500字符: {content[-500:]}\n"
            f"完整content已保存到reasoning字段"
        )
        print(warning_msg)
        self._set_last_output_meta(
            parse_status="fallback_default",
            parse_note="all_strategies_failed",
        )
        return 0.0, content

    def get_stats(self) -> Dict[str, Any]:
        """Get client statistics."""
        return {
            "total_requests": self.total_requests,
            "total_tokens": self.total_tokens,
            "failed_requests": self.failed_requests,
            "success_rate": (self.total_requests - self.failed_requests)
            / max(1, self.total_requests),
        }

    def close(self):
        """Close the HTTP client."""
        if OPENAI_SDK_AVAILABLE and hasattr(self, "sdk_client"):
            # OpenAI SDK manages its own connections
            pass
        elif hasattr(self, "_httpx_client"):
            self._httpx_client.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
