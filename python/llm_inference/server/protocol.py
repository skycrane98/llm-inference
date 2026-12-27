"""The parts of OpenAI's chat API that this server understands.

A field that is not listed here is an error. If the server ignored it, a client would believe that
it works.
"""

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ApiError(Exception):
    """An answer with an error, in OpenAI's format."""

    def __init__(
        self,
        message: str,
        status: int = 400,
        param: str | None = None,
        code: str | None = None,
        kind: str = "invalid_request_error",
    ) -> None:
        super().__init__(message)
        self.status = status
        self.body = {"error": {"message": message, "type": kind, "param": param, "code": code}}


class _Strict(BaseModel):
    # strict: the text "5" is not a number.
    model_config = ConfigDict(extra="forbid", strict=True)


class TextPart(_Strict):
    type: Literal["text"]
    text: str


class Message(_Strict):
    role: Literal["system", "developer", "user", "assistant"]
    content: str | list[TextPart]
    # What the model thought before an earlier reply. The chat template can use it.
    reasoning_content: str | None = None

    def for_template(self) -> dict[str, Any]:
        content = self.content
        if not isinstance(content, str):
            content = "".join(part.text for part in content)
        # "developer" is OpenAI's newer name for "system".
        role = "system" if self.role == "developer" else self.role
        message = {"role": role, "content": content}
        if self.reasoning_content is not None:
            message["reasoning_content"] = self.reasoning_content
        return message


class StreamOptions(_Strict):
    include_usage: bool = False


class TemplateOptions(_Strict):
    enable_thinking: bool = True


class ChatRequest(_Strict):
    model: str
    messages: Annotated[list[Message], Field(min_length=1)]
    stream: bool = False
    stream_options: StreamOptions | None = None
    max_tokens: Annotated[int, Field(ge=1)] | None = None
    max_completion_tokens: Annotated[int, Field(ge=1)] | None = None  # the newer name
    temperature: Annotated[float, Field(ge=0, le=2)] | None = None
    top_p: Annotated[float, Field(gt=0, le=1)] | None = None
    seed: Annotated[int, Field(ge=-(2**63), lt=2**63)] | None = None
    stop: str | list[str] | None = None

    # Not in OpenAI's API, but other servers use the same names.
    top_k: Annotated[int, Field(ge=0, lt=2**31)] | None = None
    chat_template_kwargs: TemplateOptions = TemplateOptions()

    # Some clients always send these. Only the values that change nothing are accepted.
    n: Literal[1] | None = None
    logprobs: Literal[False] | None = None
    presence_penalty: Annotated[float, Field(ge=0, le=0)] | None = None
    frequency_penalty: Annotated[float, Field(ge=0, le=0)] | None = None

    @model_validator(mode="after")
    def _check(self) -> "ChatRequest":
        if self.stream_options is not None and not self.stream:
            raise ValueError("stream_options needs stream=true")
        both = {self.max_tokens, self.max_completion_tokens} - {None}
        if len(both) > 1:
            raise ValueError("max_tokens and max_completion_tokens mean the same: send only one")
        if len(self.stop_texts) > 4 or "" in self.stop_texts:
            raise ValueError("stop can have at most 4 texts, and none of them can be empty")
        return self

    @property
    def stop_texts(self) -> list[str]:
        return [self.stop] if isinstance(self.stop, str) else self.stop or []

    @property
    def token_limit(self) -> int | None:
        return self.max_tokens or self.max_completion_tokens


def explain(errors: list[dict[str, Any]]) -> ApiError:
    """Turn a problem that Pydantic found into one clear sentence."""
    # A field that allows a text or a list reports an error for each. The one that got further into
    # the request describes the real problem.
    error = max(errors, key=lambda error: len(error["loc"]))
    if error["type"] == "json_invalid":
        return ApiError("the request is not valid JSON")
    # The first part is always "body". The names of the types are of no use for a client.
    parts = [str(part) for part in error["loc"][1:]]
    path = ".".join(part for part in parts if part != "str" and not part.startswith("list["))
    if not path and error["type"] == "model_attributes_type":
        return ApiError("the request must be a JSON object, with Content-Type: application/json")
    if error["type"] == "extra_forbidden":
        message = f"this server does not support the field '{path}'"
        return ApiError(message, param=path, code="unsupported_parameter")
    message = error["msg"].removeprefix("Value error, ")
    return ApiError(f"{path}: {message}" if path else message, param=path or None)
