import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import httpx
from dotenv import load_dotenv
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage
from langchain_core.output_parsers import JsonOutputParser, PydanticOutputParser
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable, RunnableMap, RunnablePassthrough
from pydantic import BaseModel

load_dotenv(Path(__file__).with_name(".env"))

DEFAULT_DOMO_BASE_URL = "https://gwcteq-partner.domo.com/api"
DEFAULT_DOMO_MODEL = "domo.openai.gpt-5.5"
DEFAULT_EMBEDDING_MODEL = "domo-default"
DEFAULT_TIMEOUT = 180.0
_RETRY_STATUSES = {429, 502, 503, 504}

_HTTP_CLIENT = httpx.Client()


def _reset_http_client() -> None:
    global _HTTP_CLIENT
    _HTTP_CLIENT.close()
    _HTTP_CLIENT = httpx.Client()


def _env_or_default(key: str, default: str) -> str:
    value = os.getenv(key, "").strip()
    return value or default


def _get_timeout() -> float:
    raw = os.getenv("DOMO_TIMEOUT", "").strip()
    return float(raw) if raw else DEFAULT_TIMEOUT


def _domo_headers(api_key: str) -> Dict[str, str]:
    if not api_key:
        raise ValueError("DOMO_API_KEY is not set in .env.")
    return {
        "X-DOMO-Developer-Token": api_key,
        "Content-Type": "application/json",
    }


def _post_domo(
    url: str,
    api_key: str,
    payload: Dict[str, Any],
    timeout: float,
    max_attempts: int = 4,
) -> Dict[str, Any]:
    headers = _domo_headers(api_key)
    for attempt in range(max_attempts):
        try:
            response = _HTTP_CLIENT.post(url, headers=headers, json=payload, timeout=timeout)
        except httpx.TransportError:
            _reset_http_client()
            if attempt == max_attempts - 1:
                raise
            time.sleep(2**attempt)
            continue

        if response.status_code == 200:
            return response.json()
        if response.status_code in _RETRY_STATUSES and attempt < max_attempts - 1:
            time.sleep(2**attempt)
            continue
        raise RuntimeError(f"Domo AI API error ({response.status_code}): {response.text}")

    raise RuntimeError("Domo AI API request failed after retries.")


def _format_messages(messages: List[BaseMessage]) -> tuple[Optional[str], str]:
    system_parts: List[str] = []
    conversation: List[tuple[str, str]] = []
    for msg in messages:
        text = msg.content if isinstance(msg.content, str) else str(msg.content)
        if isinstance(msg, SystemMessage):
            system_parts.append(text)
        else:
            conversation.append((msg.type, text))

    system_prompt = "\n\n".join(system_parts) if system_parts else None
    if len(conversation) == 1 and conversation[0][0] == "human":
        return system_prompt, conversation[0][1]

    formatted = "\n".join(f"{role.upper()}: {text}" for role, text in conversation)
    return system_prompt, formatted


def _apply_stop(text: str, stop: Optional[List[str]]) -> str:
    if not stop:
        return text
    indices = [text.find(token) for token in stop if token and token in text]
    return text[: min(indices)] if indices else text


class DomoChatModel(BaseChatModel):
    """LangChain chat model wrapper for Domo's AI Service Layer text generation API."""

    base_url: str
    api_key: str
    model: str
    temperature: Optional[float] = None
    timeout: float = DEFAULT_TIMEOUT

    @property
    def _llm_type(self) -> str:
        return "domo_ai_service_layer"

    @property
    def _identifying_params(self) -> Dict[str, Any]:
        return {"model": self.model, "base_url": self.base_url}

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        system_prompt, user_input = _format_messages(messages)
        structured_instructions = kwargs.get("structured_instructions")
        if structured_instructions:
            system_prompt = (
                f"{system_prompt}\n\n{structured_instructions}"
                if system_prompt
                else structured_instructions
            )
        payload: Dict[str, Any] = {
            "input": user_input,
            "model": self.model,
        }
        if system_prompt:
            payload["system"] = system_prompt
        if self.temperature is not None:
            payload["parameters"] = {"temperature": self.temperature}

        url = f"{self.base_url.rstrip('/')}/ai/v1/text/generation"
        data = _post_domo(url, self.api_key, payload, self.timeout)

        output_text = data.get("output") or ""
        if not output_text and data.get("choices"):
            output_text = data["choices"][0].get("output", "")
        output_text = _apply_stop(output_text, stop)

        usage = data.get("modelProviderUsage") or {}
        usage_metadata = None
        if "inputTokens" in usage or "outputTokens" in usage:
            in_tok = int(usage.get("inputTokens", 0))
            out_tok = int(usage.get("outputTokens", 0))
            usage_metadata = {
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "total_tokens": int(usage.get("totalTokens", in_tok + out_tok)),
            }

        message = AIMessage(content=output_text, usage_metadata=usage_metadata)
        return ChatResult(generations=[ChatGeneration(message=message)])

    def with_structured_output(
        self,
        schema: Union[Dict[str, Any], type],
        *,
        include_raw: bool = False,
        **kwargs: Any,
    ) -> Runnable[Any, Any]:
        if isinstance(schema, type) and issubclass(schema, BaseModel):
            parser: Any = PydanticOutputParser(pydantic_object=schema)
        else:
            parser = JsonOutputParser()

        instructions = f"{parser.get_format_instructions()}\nReturn only valid JSON matching the schema."
        bound = self.bind(structured_instructions=instructions)
        if include_raw:
            return RunnableMap(raw=bound) | RunnablePassthrough.assign(
                parsed=lambda x: parser.invoke(x["raw"]),
                parsing_error=lambda _: None,
            )
        return bound | parser


class DomoEmbeddings(Embeddings):
    """LangChain embeddings wrapper for Domo's AI Service Layer embedding API."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: Optional[str] = None,
        batch_size: int = 16,
        timeout: float = DEFAULT_TIMEOUT,
    ) -> None:
        self.base_url = base_url
        self.api_key = api_key
        self.model = model
        self.batch_size = batch_size
        self.timeout = timeout

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        url = f"{self.base_url.rstrip('/')}/ai/v1/embedding/text"
        vectors: List[List[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            payload: Dict[str, Any] = {"input": batch}
            if self.model and self.model != DEFAULT_EMBEDDING_MODEL:
                payload["model"] = self.model
            data = _post_domo(url, self.api_key, payload, self.timeout)
            vectors.extend(data["embeddings"])
        return vectors

    def embed_query(self, text: str) -> List[float]:
        return self.embed_documents([text])[0]


def get_chat_model_name() -> str:
    """Return the configured Domo chat model name."""
    return _env_or_default("DOMO_MODEL", DEFAULT_DOMO_MODEL)


def get_chat_model(temperature: Optional[float] = None) -> DomoChatModel:
    """Return a DomoChatModel configured from .env."""
    return DomoChatModel(
        base_url=_env_or_default("DOMO_BASE_URL", DEFAULT_DOMO_BASE_URL),
        api_key=os.getenv("DOMO_API_KEY", "").strip(),
        model=get_chat_model_name(),
        temperature=temperature,
        timeout=_get_timeout(),
    )


def get_embeddings(model_name: Optional[str] = None) -> DomoEmbeddings:
    """Return a DomoEmbeddings instance configured from .env."""
    embed_model = (model_name or "").strip() or os.getenv("DOMO_EMBEDDING_MODEL", "").strip() or None
    return DomoEmbeddings(
        base_url=_env_or_default("DOMO_BASE_URL", DEFAULT_DOMO_BASE_URL),
        api_key=os.getenv("DOMO_API_KEY", "").strip(),
        model=embed_model,
        timeout=_get_timeout(),
    )
