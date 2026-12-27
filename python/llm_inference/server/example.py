"""Asks the running server a question with the official OpenAI client, and prints the reply live.

uv run python -m llm_inference.server.example "What is 17 times 23?"
"""

import argparse
import sys
import time

from openai import OpenAI  # installed for development


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("question")
    parser.add_argument("--no-thinking", action="store_true", help="answer without reasoning")
    parser.add_argument("--max-tokens", type=int, default=2000)
    parser.add_argument("--url", default="http://127.0.0.1:8000/v1")
    args = parser.parse_args()
    sys.stdout.reconfigure(errors="replace")  # not every console can show every character

    client = OpenAI(base_url=args.url, api_key="unused")  # the server has no password
    start = time.perf_counter()
    events = client.chat.completions.create(
        model=client.models.list().data[0].id,
        messages=[{"role": "user", "content": args.question}],
        max_tokens=args.max_tokens,
        stream=True,
        stream_options={"include_usage": True},
        extra_body={"chat_template_kwargs": {"enable_thinking": not args.no_thinking}},
    )
    first, usage, energy, reason, answering = None, None, None, None, False
    for event in events:
        usage = event.usage or usage
        energy = getattr(event, "energy", None) or energy  # our own extra field
        for choice in event.choices:
            reason = choice.finish_reason or reason
            thoughts = getattr(choice.delta, "reasoning_content", None)
            text = thoughts or choice.delta.content
            if not text:
                continue
            first = first or time.perf_counter() - start
            if not thoughts and not answering:
                answering = True
                print("\n--- Answer ---")
            print(text, end="", flush=True)
    seconds = time.perf_counter() - start
    print(
        f"\n\nFirst text after {first or seconds:.2f} s, finished after {seconds:.2f} s ({reason})"
    )
    print(f"{usage.prompt_tokens} prompt tokens, {usage.completion_tokens} generated")
    for name, value in (energy or {}).items():
        print(f"{name}: {value:.1f}")


if __name__ == "__main__":
    main()
