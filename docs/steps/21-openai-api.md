# Step 21: OpenAI's chat API

**Task:** 21 · **PR:** [#30](https://github.com/skycrane98/llm-inference/pull/30) · **Previous step:** [20, DeltaNet in chunks](20-prefill-deltanet.md)

## In short

The engine now has a web server that understands OpenAI's chat API. Tools that already work with this API can use our engine without any change to them. With the 27B, a reply through the server has 42 tokens per second, about the same as in the benchmark.

## The problem

Until now, only our own Python code could use the engine. Chat programs, editors and libraries cannot call a Python class. Many of them can talk to OpenAI's web API, though, and let the user enter another address. So a server that speaks the same language is enough for all of them.

One engine also brings its own problems. It has the memory of a single conversation, and it is busy for seconds. The server must decide what happens when a second request arrives, or when a client leaves in the middle of a reply.

## The idea

### The API

A client sends the whole conversation as JSON to `/v1/chat/completions`:

```json
{"model": "Qwen3.8-27B-INT4", "messages": [{"role": "user", "content": "What is 17 times 23?"}], "stream": true}
```

Without `stream`, the server answers once, when the reply is complete. With `stream`, it sends each new piece of text at once. This uses **server-sent events**: a normal web response that stays open, in which every event is a line that starts with `data: `. The last one is `data: [DONE]`.

### From tokens to text

Three things make the pieces harder than "decode each token":

**1. A character can have several tokens.** 🤖 has four bytes in UTF-8: `F0 9F A4 96`. If each byte is a token, the first three tokens have no text yet. The server waits until the character is complete. A token can also have the end of one character and the start of the next.

**2. The reasoning ends with a mark.** The model thinks first, then writes `</think>`, then the answer. Clients expect both in separate fields. The mark can be spread over several tokens, so after `</th` the server does not know yet if this is the mark or normal text.

**3. A stop text must not be sent.** A client can say: end the reply at `STOP`. If the model has written `ST`, the server cannot send it yet.

The answer to 2 and 3 is the same: hold back only an end that could become a mark. An example with the stop text `STOP`:

| The model writes | Held back | Sent |
|---|---|---|
| `x ` | | `x ` |
| `S` | `S` | |
| `T` | `ST` | |
| `A` | | `STA` |

After `A`, it can no longer become `STOP`, so everything is sent.

### One engine, several clients

One request runs and one more can wait. A third gets the error 429, "the server is busy". Clients know this error and can try again later.

If a client leaves, nobody needs the rest of the reply. Without a check, the GPU would still work on it, and the next request would have to wait.

## Code walkthrough

Everything is in [`python/llm_inference/server/`](../../python/llm_inference/server/).

**1. [`protocol.py`](../../python/llm_inference/server/protocol.py)** lists the fields that the server understands:

| Field | Meaning |
|---|---|
| `model`, `messages` | Required. Only text: `system`, `developer`, `user` and `assistant` |
| `stream`, `stream_options.include_usage` | Send the reply in pieces, with the token counts at the end |
| `max_tokens` or `max_completion_tokens` | Longest reply, including the reasoning |
| `temperature`, `top_p`, `top_k`, `seed` | How the next token is chosen. The defaults come from the model's `generation_config.json` |
| `stop` | Up to 4 texts that end the answer |
| `chat_template_kwargs.enable_thinking` | `false`: answer without reasoning |

Every other field is an error. It would be simpler to ignore unknown fields. But then a client that asks for JSON output, for example, would get normal text and not know why. Some clients always send fields such as `n: 1`. These are accepted with the one value that changes nothing.

**2. [`text.py`](../../python/llm_inference/server/text.py)** does the work of the section above. `_Decoder` waits for complete characters, and `ReplyText` separates reasoning and answer and looks for stop texts. The reasoning goes into the field `reasoning_content`. OpenAI's API has no such field, but other servers use this name.

**3. [`chat.py`](../../python/llm_inference/server/chat.py)** connects a request to the engine and knows nothing about the web. `prepare` checks the request and makes the tokens. `run` generates. It adds the prompt in parts of 2,048 tokens, because the engine cannot be stopped during a call of `prefill`. That is four batches of the engine, so the parts cost no speed.

**4. [`app.py`](../../python/llm_inference/server/app.py)** is the web part, with FastAPI:

- The engine has its own thread. Otherwise the server could not answer anything else while it generates, and would not notice that a client left.
- `_Turns` counts who runs and who waits.
- `_wait_until_gone` checks five times per second if the client is still there. If not, it sets `cancelled`, and the engine stops after the current token.
- The turn ends when the engine's thread has really finished, not when the client is gone. Otherwise two requests could use the engine at once.

**5. [`backends.py`](../../python/llm_inference/server/backends.py)** creates the engine: `cuda`, `reference` (PyTorch) or `fake`. The fake one always replies with the same text and needs no GPU and no model. All tests use it.

### Who can reach the server

The server has no password, so by default it listens on `127.0.0.1`. Only programs on the same computer can reach this address.

A website in the user's browser also runs on this computer. Its owner could let the site's name point to `127.0.0.1`, and the browser would then send its requests to our server. But the browser still sends the name of the site along. The server accepts only `localhost`, `127.0.0.1` and `[::1]` there.

With another `--host`, such as `0.0.0.0`, other computers may reach the server. Then this check is off, and there is still no password.

## Run it yourself

### 1. With the fake engine

This needs no GPU and no model.

```powershell
uv run python -m llm_inference.server --backend fake
```

Expected after a few seconds: `Uvicorn running on http://127.0.0.1:8000`. The server runs until you press Ctrl+C. In a second terminal:

```powershell
uv run python -m llm_inference.server.example "Hi"
```

This script uses OpenAI's official Python client. Expected: one sentence of reasoning, then `Hello! I am a fake engine 🤖 and always say the same.`

### 2. Test

```powershell
uv run pytest tests/server
```

Expected: `79 passed` in about 20 seconds.

### 3. With the 27B

You need the converted 27B from [step 06](06-int4-weights.md#run-it-yourself). Stop the fake server first. Nothing else should use the GPU.

```powershell
uv run python -m llm_inference.server --backend cuda --model Qwen3.8-27B-INT4
```

```powershell
uv run python -m llm_inference.server.example "What is 17 times 23?"
```

Expected: the reasoning and the answer 391. Add `--no-thinking` for an answer without reasoning.

| If you see | Do this |
|---|---|
| `Set ENGINE_MODELS_DIR` | Set it to the folder with the models, see [step 06](06-int4-weights.md#run-it-yourself) |
| An error that the address is already in use | Another program uses port 8000. Start the server with `--port 8001` and the script with `--url http://127.0.0.1:8001/v1` |
| `the server is busy` | One request is running and one is waiting. Try again later |
| `the messages have … tokens, the context …` | Start the server with a larger `--max-context`, if the GPU has enough memory |

## Results

These are short trial runs with the 27B through the server, each done once. They are no replacement for the benchmark, and there is no file for them in `results/`. A small script with the official client measured them. The questions had fewer than 50 words. The speed counts the time from the first to the last piece of text, without the wait for the first.

| Measurement | Result |
|---|---|
| Speed of a reply with 400 tokens, always the most likely token | 42.0 tokens per second |
| The same with the model's own sampling settings | 41.6 tokens per second |
| First text for a short question | 0.21 and 0.23 s |
| The same `seed` twice | The same text |
| Client leaves while the engine generates | A new short reply is complete after 0.36 s |
| Client leaves during a prompt of about 27,000 tokens | A new short reply is complete after 2.48 s |
| GPU use two seconds after that | 0% |

The [benchmark of step 20](20-prefill-deltanet.md#results) has 41.7 tokens per second, without a server. So the server costs no speed that we can see here.

In the tests with the fake engine, the official client works with and without streaming.

## What we learned

- **A prompt cannot be cancelled at once.** After 27,000 tokens, the next client waited 2.5 seconds. The engine first finishes its part of 2,048 tokens. Smaller parts would react faster. We kept them for now.
- **A server can be alive and deaf.** On Windows, Python's usual event loop stops listening if a client breaks off its connection at a bad moment. The model stays loaded, but nobody can connect any more. A separate review found this after 54 broken connections in one try and 238 in another. We now use Python's other event loop, and a test breaks off 1,500 connections.
- **"More than four tokens cannot be one character" was wrong.** Our first version gave up waiting after four tokens, because a character has at most four bytes. But when each token has parts of two characters, the text ends in the middle of a character many times in a row. The review found 2 wrong texts in 10,000 with random Korean characters. Now only the last, unfinished character waits. Of 140,000 random texts with the model's tokenizer, all are right.
- **The automatic error messages were confusing.** Our library for checking requests tries each allowed type and reports an error for each. For an image in a message, the first error said that the content must be a text. Now the server reports the error that lies deepest in the request: the part has the wrong type.
- **Try the example, not only the tests.** All tests passed, but the example script crashed at the 🤖 when its output did not go to a console. Windows then uses an old character set without it. Now the script prints `?` in this case.

## Check your understanding

<details>
<summary>1. Why can the server not simply decode each token and send the text?</summary>

A character can consist of several tokens, and one part of it has no valid text. Also, the last characters could be the start of `</think>` or of a stop text, which the client must not get.
</details>

<details>
<summary>2. Why does the engine run in its own thread?</summary>

A call of the engine takes seconds. In the thread of the web server, it would block everything else: other requests, and also the check whether the client is still there. The engine releases Python's global lock while it calculates, so both threads really run at the same time.
</details>

<details>
<summary>3. A client leaves. Why is its turn not over immediately?</summary>

The engine may still calculate a token or a part of the prompt. If the next request started now, two threads would change the same memory. So the turn ends when the engine's thread has finished.
</details>

<details>
<summary>4. Why is an unknown field an error?</summary>

The client would believe that it works. If it asks for something the server cannot do, a clear error is better than a reply that silently ignores it.
</details>

<details>
<summary>5. The server listens only on this computer. Why does it still check the `Host` header?</summary>

Websites run in the browser on this computer. An attacker can let the name of a site point to `127.0.0.1`, and the browser then treats our server as a part of this site. The `Host` header still has the name of the site, so the server can refuse. This attack is called DNS rebinding.
</details>
