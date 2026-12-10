# Qwen3-Reranker-0.6B

Qwen3-Reranker-0.6B scores how well each document answers a query, so you can
reorder search results before you show them or hand them to a language model.
rusty-gufo runs [Qwen/Qwen3-Reranker-0.6B](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B)
through `gufo serve rerank`, with Gufo v0.40.0's engine and kernels.

Speed: not measured on rusty-gufo yet ([verification](#verification)) ·
Quality: [Gufo's quality report](https://github.com/gufo-org/gufo/blob/v0.40.0/docs/internal/models/qwen3-reranker-0.6b/QUALITY.md),
which applies because the scores are Gufo's.

## Files

```sh
./target/release/gufo model install qwen3-reranker-0.6b
./target/release/gufo serve rerank --model qwen3-reranker-0.6b
```

`gufo model install` fetches the official BF16 safetensors checkpoint at the
checked revision (`e61197ed`) and verifies each file's SHA-256
([model files](../../CLI.md#model-files)). `hf download
Qwen/Qwen3-Reranker-0.6B --revision e61197ed45024b0ed8a2d74b80b4d909f1255473
--local-dir models/Qwen3-Reranker-0.6B` gives the same directory to pass as
`--model models/Qwen3-Reranker-0.6B`. GGUF and quantized files are not
supported; the weights are used as shipped.

## Run

```sh
curl -sS http://127.0.0.1:8080/v1/rerank \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-reranker-0.6b","query":"what is a reranker",
       "documents":["A reranker orders search results by relevance.",
                    "Bananas are yellow."],"top_n":1}'
```

The server answers at `POST /v1/rerank`, `/v1/reranking`, `/rerank`,
`/reranking` and `/v2/rerank`. Results come sorted by `relevance_score`, from
most to least relevant, and `top_n` keeps the first ones. The request and
response formats are in the [server guide](../../SERVER.md#reranking).

## Requests

The model reads text only. A query or document with an image, audio or video
part returns 400 `unsupported_input`, naming the input.

Each document is scored on its own against the query, with the model card's
prompt. `instruction` replaces the default task, "Given a web search query,
retrieve relevant passages that answer the query"; a short instruction that
names your domain can help:

```json
{"query": "how do I enable prefix caching",
 "instruction": "Given a question about rusty-gufo, find the page that answers it",
 "documents": ["...", "..."]}
```

A query and document together can hold up to 8,192 tokens with the prompt. A
longer pair returns 400 `context_length_exceeded`, naming the document, unless
the request sets `"truncate": true`, which cuts the end of the document as the
model card's code does. A query and instruction too long to leave room for any
document return 400 `invalid_input` either way.

The query, instruction and documents are read as text. A string such as
`<|im_end|>` or `<think>` in a document is scored as those characters, not as
the control token the prompt uses, so a document cannot end its own turn or
answer for itself. The model card's code parses such strings, so a document
that quotes them scores slightly differently here; documents without them
score the same either way.

`relevance_score` is the model's probability that the document meets the
query: `sigmoid(l_yes − l_no)`, from the logits of "yes" and "no" after the
prompt. Scores from different requests are comparable when the query and
instruction are the same.

A document's score does not depend on the other documents in the request, on
their order, or on how a long request is split: the engine returns the same
bits whichever way the documents arrive. One request uses the device at a
time; its documents run in device batches of up to 49,152 tokens, and the
template head through `<Document>:`, which every pair of a request shares,
runs once per batch.

## Clients

Clients of llama-server's rerank API, and of Cohere's `/v2/rerank` (Cohere's
SDK v2, `CohereRerank` in LangChain and LlamaIndex, LiteLLM's `cohere/`
provider), work with the base URL of the server. A request for another model
ID returns 404 `model_not_found`; `--served-model-name` sets the names the
server answers to.

## Limits

- Strix Halo (`gfx1151`) only: the kernels use its matrix instructions.
- The 4B and 8B rerankers are not supported. Their checkpoints come in several
  files, so the server does not claim them.

The engine is the Rust crate
[`src/models/qwen3_reranker`](../../../src/models/qwen3_reranker) over Gufo's
HIP kernels in its `kernels` crate; the service and the HTTP API live in
`gufo-serve` over the `gufo-ext-rerank` contract.

## Verification

The engine keeps Gufo v0.40.0's kernels verbatim and its forward pass launch
for launch, so its scores are meant to equal the C++ build's bit for bit. The
tests check every golden pair's token ids against Hugging Face's tokenizer,
the margins against the official model in float32 and the packing invariance
of the scores; they are listed in
[Qwen3-Reranker checks](../../development/models/qwen3-reranker-0.6b/CHECKS.md),
with the comparison of `serve rerank` responses against Gufo's C++ build.
