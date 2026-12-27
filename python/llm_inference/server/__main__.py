"""Starts the server.

uv run python -m llm_inference.server --backend fake
uv run python -m llm_inference.server --backend cuda --model Qwen3.8-27B-INT4
"""

import argparse

import uvicorn

from llm_inference.server.app import create_app
from llm_inference.server.backends import BACKENDS, load_chat

# Python's usual event loop on Windows stops listening if a client breaks off its connection at a
# bad moment. The server would then run on, but nobody could reach it. This one keeps listening.
EVENT_LOOP = "asyncio:SelectorEventLoop"
LOCAL_NAMES = ["localhost", "127.0.0.1", "[::1]"]


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="llm_inference.server", description="Serve a model through OpenAI's chat API."
    )
    parser.add_argument("--backend", choices=BACKENDS, required=True)
    parser.add_argument(
        "--model", default="Qwen3.8-27B-INT4", help="folder name inside ENGINE_MODELS_DIR"
    )
    parser.add_argument(
        "--max-context", type=int, default=32_768, help="tokens of a prompt and its reply"
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="address to listen on. Everything except the default can make the server reachable "
        "for other computers, and it has no password",
    )
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    chat = load_chat(args.backend, args.model, args.max_context)
    local = args.host in ("127.0.0.1", "localhost", "::1")
    app = create_app(chat, allowed_hosts=LOCAL_NAMES if local else ["*"])
    # Ctrl+C ends the server after this time, even if a client is still connected.
    uvicorn.run(app, host=args.host, port=args.port, loop=EVENT_LOOP, timeout_graceful_shutdown=2)


if __name__ == "__main__":
    main()
