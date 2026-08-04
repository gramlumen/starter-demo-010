"""AI Web Chat 接口 — 基于 DeepSeek Responses API 的 OpenAI 兼容实现。

参考文档: https://api-docs.deepseek.com/zh-cn/guides/responses_api/

启动:
    uvicorn app.main:app --reload

接口文档:
    http://127.0.0.1:8000/docs

浏览器聊天页:
    http://127.0.0.1:8000/

端点:
    POST /v1/responses         标准 Responses API（流式/非流式）
    POST /v1/chat/completions  兼容旧接口，内部转换为 Responses API
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, AsyncIterator, Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from openai import AsyncOpenAI
from pydantic import BaseModel, Field, model_validator

BASE_DIR = Path(__file__).resolve().parent


def load_dotenv(path: str | os.PathLike[str] = ".env") -> None:
    """极简 .env 加载器：每行 KEY=VALUE，# 开头为注释，支持引号包裹的值。"""
    env_file = Path(path)
    if not env_file.is_file():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip("\"'")
        if key and key not in os.environ:
            os.environ[key] = value


load_dotenv(BASE_DIR.parent / ".env")

# API_KEY = os.getenv("DEEPSEEK_API_KEY") or os.getenv("API_KEY")
API_KEY = os.getenv("API_KEY")
# BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://token.sensenova.cn/v1")
DEFAULT_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-v4-flash")


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ChatCompletionRequest(BaseModel):
    """兼容旧版 Chat Completions 请求（内部会转换为 Responses API 调用）。"""

    model: str = DEFAULT_MODEL
    messages: list[ChatMessage] = Field(min_length=1)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, ge=0.0, le=1.0)
    max_tokens: int | None = Field(default=None, ge=1)
    stream: bool = False


class ResponsesRequest(BaseModel):
    """标准 OpenAI Responses API 请求（DeepSeek 兼容子集）。"""

    model: str = DEFAULT_MODEL
    input: str | list[dict[str, Any]] | None = None
    instructions: str | None = None
    stream: bool = False
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, ge=0.0, le=1.0)
    max_output_tokens: int | None = Field(default=None, ge=1)
    top_logprobs: int | None = Field(default=None, ge=0, le=20)
    user: str | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: str | dict[str, Any] | None = None
    reasoning: dict[str, Any] | None = None
    text: dict[str, Any] | None = None

    @model_validator(mode="after")
    def _check_input(self):
        if self.input is None and self.instructions is None:
            raise ValueError("input 与 instructions 至少需要提供一个")
        return self


app = FastAPI(
    title="AI Web Chat API",
    version="0.1.0",
    description="基于 DeepSeek Responses API 的 OpenAI 兼容聊天接口，支持流式（SSE）与非流式调用。",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_client: AsyncOpenAI | None = None


def get_client() -> AsyncOpenAI:
    """惰性创建上游模型客户端；未配置 Key 时给出明确报错。"""
    global _client
    if not API_KEY or API_KEY == "sk-xxxx":
        raise HTTPException(
            status_code=500,
            detail=(
                "未配置有效的 DEEPSEEK_API_KEY。"
                "请复制 .env.example 为 .env 并填入 API Key 后重启服务。"
            ),
        )
    if _client is None:
        _client = AsyncOpenAI(
            api_key=API_KEY,
            base_url=BASE_URL,
            timeout=60.0,
            max_retries=2,
        )
    return _client


def build_responses_payload(request: ResponsesRequest) -> dict:
    payload: dict = {"model": request.model}
    if request.input is not None:
        payload["input"] = request.input
    if request.instructions is not None:
        payload["instructions"] = request.instructions
    for name in (
        "temperature",
        "top_p",
        "max_output_tokens",
        "top_logprobs",
        "user",
        "tools",
        "tool_choice",
        "reasoning",
        "text",
    ):
        value = getattr(request, name)
        if value is not None:
            payload[name] = value
    return payload


def sse_headers() -> dict:
    return {
        "Cache-Control": "no-cache",
        "X-Accel-Buffering": "no",
        "Connection": "keep-alive",
    }


async def stream_responses(client: AsyncOpenAI, payload: dict) -> AsyncIterator[str]:
    """转发 DeepSeek Responses API 的原始 SSE 事件（无 data: [DONE] 结尾）。"""
    try:
        stream = await client.responses.create(stream=True, **payload)
        async for event in stream:
            yield f"data: {event.model_dump_json()}\n\n"
    except Exception as exc:
        error = {"type": "error", "error": {"message": str(exc), "type": "upstream_error"}}
        yield f"data: {json.dumps(error, ensure_ascii=False)}\n\n"


@app.get("/", response_class=FileResponse)
async def index():
    """浏览器聊天页。"""
    return BASE_DIR / "static" / "index.html"


@app.post("/v1/responses")
async def create_response(request: ResponsesRequest):
    """标准 Responses API：请求与响应均兼容 OpenAI Responses API 格式。"""
    client = get_client()
    payload = build_responses_payload(request)

    if request.stream:
        return StreamingResponse(
            stream_responses(client, payload),
            media_type="text/event-stream",
            headers=sse_headers(),
        )

    try:
        response = await client.responses.create(**payload)
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"上游模型服务调用失败: {exc}",
        ) from exc
    return response.model_dump()

