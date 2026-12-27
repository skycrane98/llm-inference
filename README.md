# A 27B language model on a laptop GPU

This inference engine runs Qwen3.8-27B with INT4 weights on a single RTX 5090 Laptop GPU with 24 GB, natively on Windows. Its CUDA kernels were written for this project, without a kernel library such as cuBLAS. It serves one user at a time, also through an API that OpenAI's clients understand.

The engine started simple and slow. Then each optimization was measured and explained in its own guide.

**[See the results page](https://skycrane98.github.io/llm-inference/)** with interactive charts.

## Results

<!-- results: written by site/build.py -->
With a prompt of 128 tokens, the engine writes **41.7 tokens per second**. The first complete version wrote 4.7.

[llama.cpp](https://github.com/ggml-org/llama.cpp), a widely used and much more general engine, writes 50.5 with the same weights. So this engine reaches 83% of its speed when writing, and 40% when reading a prompt of 4,096 tokens. With 32,768 tokens, it reaches 73% when writing and 35% when reading.

| Prompt tokens | | This engine | llama.cpp |
|---|---|---|---|
| 128 | Writing | 41.7 tokens/s | 50.5 tokens/s |
|  | Reading the prompt | 645 tokens/s | 1,459 tokens/s |
|  | Waiting for the first token | 0.2 s | 0.1 s |
| 4,096 | Writing | 39.7 tokens/s | 49.6 tokens/s |
|  | Reading the prompt | 780 tokens/s | 1,946 tokens/s |
|  | Waiting for the first token | 5.3 s | 2.1 s |
| 32,768 | Writing | 32.9 tokens/s | 44.9 tokens/s |
|  | Reading the prompt | 585 tokens/s | 1,663 tokens/s |
|  | Waiting for the first token | 56.0 s | 19.7 s |
<!-- end of results -->

Both engines ran on the same laptop in its Turbo mode, with the same INT4 weights and 256 generated tokens. All values are medians of at least five runs.

![Generated tokens per second of each version](site/public/speed.svg)

With a limit of 1,800 MHz for the GPU clock, the engine keeps most of its writing speed and needs less energy per token, but it reads prompts much more slowly. [Step 23](docs/steps/23-energy-study.md) shows how much.

## How it works

```mermaid
flowchart LR
    client[Client] --> server[Server<br>OpenAI's chat API]
    server --> engine[Python interface<br>Engine]
    engine --> cpp[C++ runtime<br>memory, order of the kernels]
    cpp --> kernels[CUDA kernels]
    engine -.-> torch[PyTorch version<br>reference for tests]
```

- **The model** has 64 layers. 48 of them are Gated DeltaNet layers, which keep a table of fixed size instead of all earlier tokens. The other 16 are attention layers.
- **When writing**, each token needs all weights except the word table, which stays in the computer's normal memory. So the speed of the GPU memory sets a limit. The calculation uses FP32.
- **When reading a prompt**, the engine processes up to 512 tokens at once and rounds the inputs of the matrices to INT8.
- **A PyTorch version** of the same model exists only to check the kernels. Every kernel is compared with it.

| Folder | Contents |
|---|---|
| [`cpp/kernels/`](cpp/kernels) | The CUDA kernels |
| [`cpp/runtime/`](cpp/runtime) | Memory plan, loading, and the order of the kernels |
| [`python/llm_inference/`](python/llm_inference) | Interface, server, PyTorch version, benchmark |
| [`docs/steps/`](docs/steps) | One guide for each step |
| [`results/`](results) | All measurements as JSON files |

## The guides

Each guide explains the problem, the idea with a small example, the code and the results. No knowledge of CUDA is needed at the start.

| Topic | Steps |
|---|---|
| Foundations | [Build](docs/steps/01-scaffold.md), [benchmark](docs/steps/02-bench-harness.md), [llama.cpp](docs/steps/03-llamacpp-baseline.md) |
| The model in PyTorch | [Attention](docs/steps/04-reference-attention.md), [DeltaNet](docs/steps/05-reference-deltanet.md), [INT4 weights](docs/steps/06-int4-weights.md), [reference outputs](docs/steps/07-start-speed.md) |
| The first CUDA engine | [Runtime](docs/steps/08-cuda-runtime.md), [MLP](docs/steps/09-kernels-mlp.md), [attention](docs/steps/10-kernels-attention.md), [DeltaNet](docs/steps/11-kernels-deltanet.md), [complete engine](docs/steps/12-cuda-decode-loop.md) |
| Writing faster | [Reading INT4](docs/steps/14-opt-int4-gemv.md), [larger kernels](docs/steps/15-opt-fusion.md), [DeltaNet](docs/steps/16-opt-deltanet.md), [CUDA graphs](docs/steps/17-opt-cuda-graphs.md), [choosing tokens](docs/steps/13-opt-sync.md) |
| Reading prompts faster | [Many tokens at once](docs/steps/19-prefill-batched.md), [DeltaNet](docs/steps/20-prefill-deltanet.md) |
| Using it | [API](docs/steps/21-openai-api.md), [energy and metrics](docs/steps/22-energy-metrics.md), [speed and energy](docs/steps/23-energy-study.md) |

## Run it

You need Windows 11 and an NVIDIA GPU of the RTX 50 series. The 27B needs 24 GB of GPU memory and about 50 GB on the disk.

### The first time

1. [Step 01](docs/steps/01-scaffold.md#run-it-yourself) installs the tools and builds the engine.
2. [Step 06](docs/steps/06-int4-weights.md#run-it-yourself) downloads and converts the 27B.

To try only the server, without a model and without a GPU, use `--backend fake` in the command below.

### Every day

1. Start the server in the project's folder. It is ready when it prints `Uvicorn running on http://127.0.0.1:8000`:

   ```powershell
   uv run python -m llm_inference.server --backend cuda
   ```

2. Ask something in a second terminal. Add `--no-thinking` for a faster answer without reasoning:

   ```powershell
   uv run python -m llm_inference.server.example "What is 17 times 23?"
   ```

3. Stop the server with Ctrl+C when you need the GPU for something else. Until then, the model fills most of its memory.

### From your own program

The server understands the chat API of OpenAI, at `http://127.0.0.1:8000/v1` and with any text as the key:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="unused")
reply = client.chat.completions.create(
    model="Qwen3.8-27B-INT4",
    messages=[{"role": "user", "content": "Name three rivers in Europe."}],
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
)
print(reply.choices[0].message.content)
```

To continue a conversation, send all earlier messages again. The server has no password, and with its normal settings only programs on the same computer can reach it. [Step 21](docs/steps/21-openai-api.md) explains the settings and what to do about errors.

## Limitations

- One user and one conversation at a time
- Only this model family. The CUDA engine was tested only with the 27B and a tiny made-up model
- Text only: no images, no tool calls
- Reading a prompt is much slower than in llama.cpp
- Tested on a single laptop
