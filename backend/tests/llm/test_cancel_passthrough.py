"""Regression tests for cancellation passthrough in LLMAgent."""

import numpy as np
import pytest

from agents.llm.client import CancelledException
from agents.llm_agent import LLMAgent


class _PromptBuilderStub:
    def build_simple_prompt(self, **kwargs):
        return "test prompt"

    def build_prompt(self, **kwargs):
        return "test prompt"


class _ClientCancelStub:
    def get_trading_action(self, prompt):
        raise CancelledException("Operation cancelled by user")

    def stream_trading_action(self, prompt, on_chunk):
        raise CancelledException("Operation cancelled by user")


def _build_agent_with_cancel_stub() -> LLMAgent:
    agent = LLMAgent()
    agent.prompt_builder = _PromptBuilderStub()
    agent.client = _ClientCancelStub()
    # Current implementation initializes these fields lazily in set_cancel_check().
    agent.total_steps = 0
    agent.total_updates = 0
    return agent


def test_select_action_re_raises_cancelled_exception():
    agent = _build_agent_with_cancel_stub()
    state = np.zeros((2, 3), dtype=np.float32)

    with pytest.raises(CancelledException):
        agent.select_action(state, deterministic=True)


def test_select_action_streaming_re_raises_cancelled_exception():
    agent = _build_agent_with_cancel_stub()
    state = np.zeros((2, 3), dtype=np.float32)

    with pytest.raises(CancelledException):
        agent.select_action_streaming(state, deterministic=True)
