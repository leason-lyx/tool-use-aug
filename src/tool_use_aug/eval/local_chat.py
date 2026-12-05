"""Connect BFCL's native function-calling loop to a managed SGLang chat endpoint."""

from __future__ import annotations

import json
import os
from copy import deepcopy
from typing import Any, cast

from bfcl_eval.constants.eval_config import LOCAL_SERVER_PORT
from bfcl_eval.constants.model_config import MODEL_CONFIG_MAPPING, ModelConfig
from bfcl_eval.model_handler.api_inference.openai_completion import OpenAICompletionsHandler
from openai.types.chat import ChatCompletion
from typing_extensions import override


class LocalChatHandler(OpenAICompletionsHandler):
    """Use SGLang's checkpoint template and return structured calls to BFCL."""

    @override
    def _build_client_kwargs(self) -> dict[str, Any]:
        port = int(os.environ.get("LOCAL_SERVER_PORT", LOCAL_SERVER_PORT))
        options: dict[str, Any] = {"base_url": f"http://127.0.0.1:{port}/v1", "api_key": "local"}
        if timeout := os.environ.get("BFCL_LOCAL_CHAT_TIMEOUT"):
            options["timeout"] = float(timeout)
        return options

    @override
    def _query_FC(self, inference_data: dict[str, Any]) -> tuple[ChatCompletion, float]:
        # The runner verifies SGLang advertises the absolute checkpoint path before generation.
        request: dict[str, Any] = {
            "model": os.environ["BFCL_LOCAL_CHAT_MODEL"],
            "messages": inference_data["message"],
            "temperature": self.temperature,
            **json.loads(os.environ["BFCL_LOCAL_CHAT_OPTIONS"]),
        }
        if tools := inference_data["tools"]:
            request["tools"] = tools
        response, latency = self.generate_with_backoff(**request)
        # BFCL mutates the conversation after every step. Save the actual request body
        # and the entire returned choice, including the reason for ending generation.
        request.update(request.pop("extra_body"))
        inference_data["inference_input_log"] = {
            "request": deepcopy(request),
            "response": response.choices[0].model_dump(exclude_none=True),
        }
        return response, latency

    @override
    def _parse_query_response_FC(self, api_response: ChatCompletion) -> dict[str, Any]:
        response = super()._parse_query_response_FC(api_response)
        message = api_response.choices[0].message
        response["model_responses_message_for_chat_history"] = message.model_dump(exclude_none=True)
        # Qwen3.8's template can consume previous reasoning alongside the calls and tool results.
        response["reasoning_content"] = getattr(message, "reasoning_content", None) or ""
        return response


def register_local_models() -> None:
    """Register project checkpoints in the current BFCL process before model lookup."""
    name = "Qwen/Qwen3.8-27B"
    MODEL_CONFIG_MAPPING[f"{name}-FC"] = ModelConfig(
        model_name=name,
        display_name="Qwen3.8-27B (FC)",
        url=f"https://huggingface.co/{name}",
        org="Qwen",
        license="apache-2.0",
        # BFCL annotates this field as str but instantiates the class at runtime.
        model_handler=cast(str, LocalChatHandler),
        underscore_to_dot=True,
    )
