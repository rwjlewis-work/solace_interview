"""Chat-model factory defaults and caller keyword overrides."""

from __future__ import annotations

import os
import unittest
from unittest.mock import Mock, patch

from utils.models import (
    DEFAULT_NUM_CTX,
    DEFAULT_STRUCTURED_NUM_PREDICT,
    get_judge_model,
    get_model,
    get_structured_model,
)


class GetModelKwargsTests(unittest.TestCase):
    def setUp(self):
        self._saved = {
            key: os.environ.get(key)
            for key in (
                "LABS_MODEL",
                "LABS_JUDGE_MODEL",
                "OLLAMA_BASE_URL",
                "LABS_ALLOW_REMOTE_OLLAMA",
            )
        }
        os.environ["LABS_MODEL"] = "ollama:qwen3.5:9b"
        os.environ["LABS_JUDGE_MODEL"] = "ollama:qwen3.5:9b"
        os.environ["OLLAMA_BASE_URL"] = "http://localhost:11434"
        os.environ.pop("LABS_ALLOW_REMOTE_OLLAMA", None)

    def tearDown(self):
        for key, value in self._saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    def test_default_temperature_is_zero(self):
        created = Mock(name="chat-model")
        with patch("utils.models.init_chat_model", return_value=created) as init:
            model = get_model()
        self.assertIs(model, created)
        init.assert_called_once_with(
            "ollama:qwen3.5:9b",
            base_url="http://localhost:11434",
            temperature=0,
            num_ctx=DEFAULT_NUM_CTX,
        )

    def test_caller_temperature_is_forwarded(self):
        created = Mock(name="chat-model")
        with patch("utils.models.init_chat_model", return_value=created) as init:
            model = get_model(temperature=0.4)
        self.assertIs(model, created)
        init.assert_called_once_with(
            "ollama:qwen3.5:9b",
            base_url="http://localhost:11434",
            temperature=0.4,
            num_ctx=DEFAULT_NUM_CTX,
        )

    def test_judge_model_forwards_caller_temperature(self):
        created = Mock(name="judge-model")
        with patch("utils.models.init_chat_model", return_value=created) as init:
            model = get_judge_model(temperature=0.2)
        self.assertIs(model, created)
        init.assert_called_once_with(
            "ollama:qwen3.5:9b",
            base_url="http://localhost:11434",
            temperature=0.2,
            num_ctx=DEFAULT_NUM_CTX,
            reasoning=False,
            num_predict=DEFAULT_STRUCTURED_NUM_PREDICT,
        )

    def test_structured_model_disables_reasoning_and_caps_generation(self):
        created = Mock(name="structured-model")
        with patch("utils.models.init_chat_model", return_value=created) as init:
            model = get_structured_model()
        self.assertIs(model, created)
        init.assert_called_once_with(
            "ollama:qwen3.5:9b",
            base_url="http://localhost:11434",
            temperature=0,
            num_ctx=DEFAULT_NUM_CTX,
            reasoning=False,
            num_predict=DEFAULT_STRUCTURED_NUM_PREDICT,
        )

    def test_structured_model_forwards_caller_reasoning(self):
        created = Mock(name="structured-model")
        with patch("utils.models.init_chat_model", return_value=created) as init:
            model = get_structured_model(reasoning=True)
        self.assertIs(model, created)
        init.assert_called_once_with(
            "ollama:qwen3.5:9b",
            base_url="http://localhost:11434",
            temperature=0,
            num_ctx=DEFAULT_NUM_CTX,
            reasoning=True,
            num_predict=DEFAULT_STRUCTURED_NUM_PREDICT,
        )
