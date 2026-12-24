# Running Open Models: Hosted API vs Local Pipelines, llama.cpp & Quantization

> Source inspiration: `generative-ai-mastery/Materials/LangChain_with_Hugging_Face.ipynb`, `falconopenllm/Code/`, `open llm/Code/How_to_run_Llama_2.ipynb`, `open llm/Code/Llama_2_LangChain.ipynb`, `open llm/Code/Website_bot_using_Llama2,_Pinecone_&_LangChain.ipynb`, `Mistral_with_llamaindex.ipynb` from [Nrish_Karik_SataDience](https://github.com/yash9614/Nrish_Karik_SataDience/tree/main/generative-ai-mastery/Materials). Pairs with [HF-PIPELINE-BASICS.md](HF-PIPELINE-BASICS.md).

---

## 1. Three Ways to Use a Hugging Face Model

| Approach | How | Pros | Cons |
|----------|-----|------|------|
| **Hosted API / Inference** | `HuggingFaceHub(repo_id=...)` or Inference Endpoints | No GPU needed | Network latency, usage limits/cost, less control |
| **Local Transformers pipeline** | Download weights, `pipeline(...)`, wrap with `HuggingFacePipeline` | Full control, privacy | Needs RAM/VRAM, setup |
| **Quantized via llama.cpp** | GGUF/GGML files + `llama-cpp-python` | Runs on CPU / small GPUs | Some quality loss, format-specific |

Gated models (e.g. Llama family) require accepting the license and `huggingface-cli login`.

### Hosted (reference approach 1)
```python
# Reference-era imports (fail on LangChain 1.x): from langchain import PromptTemplate, LLMChain
from langchain_core.prompts import PromptTemplate
from langchain_huggingface import HuggingFaceEndpoint   # partner package (langchain_community is being sunset)

prompt = PromptTemplate(input_variables=["product"],
                        template="What is a good name for a company that makes {product}?")
# Hosted inference APIs have changed over time; check current LangChain HF integrations.
```

### Local pipeline (reference approach 2)
```python
import torch
from transformers import AutoTokenizer, pipeline
from langchain_huggingface import HuggingFacePipeline

model_id = "tiiuae/falcon-7b-instruct"
tokenizer = AutoTokenizer.from_pretrained(model_id)
pipe = pipeline(
    "text-generation",
    model=model_id,
    tokenizer=tokenizer,
    torch_dtype=torch.bfloat16,
    trust_remote_code=True,
    device_map="auto",
    max_new_tokens=200,
    do_sample=True,
    top_k=10,
)
llm = HuggingFacePipeline(pipeline=pipe)
print(llm.invoke("Question: Explain what Artificial Intelligence is.\nAnswer:"))
```

**Seq2seq vs causal:** the reference distinguishes **text2text-generation** models (encoder-decoder, e.g. FLAN-T5, loaded with `AutoModelForSeq2SeqLM`) from **text-generation** models (decoder-only, e.g. Falcon, Llama).

---

## 2. Generation Parameters for Open Models

| Parameter | Meaning |
|-----------|---------|
| `temperature` | Randomness (lower = more deterministic) |
| `do_sample` | If `False`, greedy decoding; if `True`, sample using temperature/top-k/top-p |
| `top_k` | Sample only from the *k* most likely next tokens |
| `top_p` | Sample from the smallest token set with cumulative probability ≥ *p* |
| `repeat_penalty` (llama.cpp) | Penalize repeated tokens to reduce loops |
| `max_new_tokens` / `max_length` | Output length limit (`max_length` counts prompt + output) |
| `num_return_sequences` | Number of sequences to return |
| `eos_token_id` | Token that signals the end of generation |

---

## 3. Quantization & llama.cpp

- **Quantization** stores weights at lower precision (e.g. 8-bit, 5-bit, 4-bit) to reduce memory and speed up inference, with some quality trade-off.
- **llama.cpp** is a C/C++ runtime designed to run Llama-family models efficiently on consumer hardware (CPU, Apple Silicon, GPUs) using quantized weights.
- **GGML** was the earlier file format; **GGUF** is its successor and the format used today.
- Community repos (e.g. TheBloke) publish pre-quantized models.

```python
from huggingface_hub import hf_hub_download
from llama_cpp import Llama

model_path = hf_hub_download(repo_id="TheBloke/Llama-2-7B-Chat-GGUF", filename="llama-2-7b-chat.Q4_K_M.gguf")

llm = Llama(
    model_path=model_path,
    n_threads=2,       # CPU threads
    n_batch=512,       # prompt processing batch size (affects memory)
    n_gpu_layers=0,    # layers offloaded to GPU; raise if you have VRAM
    n_ctx=2048,        # context window
)

prompt = "Write a linear regression code"
prompt_template = f"""SYSTEM: You are a helpful, respectful and honest assistant.
USER: {prompt}
ASSISTANT:
"""
out = llm(prompt=prompt_template, max_tokens=256, temperature=0.5,
          top_p=0.95, top_k=150, repeat_penalty=1.2)
print(out["choices"][0]["text"])
```

The reference installs a CUDA build with `CMAKE_ARGS="-DLLAMA_CUBLAS=on"` (current builds use different flags) and uses an old GGML model file; prefer current GGUF models.

Memory-saving options when loading with Transformers: `load_in_8bit=True` / `load_in_4bit=True` (bitsandbytes), `torch_dtype=torch.float16`, `device_map="auto"`.

---

## 4. Chat Templates Matter

Instruction/chat models expect their own prompt format:
- Llama 2 chat: `<s>[INST] {prompt} [/INST]`
- Mistral Instruct: `<|USER|>{query_str}<|ASSISTANT|>` (used as `query_wrapper_prompt` in the Mistral + LlamaIndex notebook)

Using the wrong template degrades quality. Prefer `tokenizer.apply_chat_template(...)`.

---

## 5. Open-Source RAG: Local LLM + Local Embeddings

The reference website bot combines:
```
URLs → UnstructuredURLLoader → chunks → HuggingFaceEmbeddings → Pinecone
     → Llama-2-7b-chat (loaded in 8-bit) via HuggingFacePipeline → RetrievalQA
```

The Falcon multi-document notebook uses `DirectoryLoader` over news `.txt` files, `RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)`, **Chroma** with `intfloat/e5-large-v2` embeddings, and Falcon-7B-instruct for answering, returning source documents.

**Lesson:** you can build a fully open-source RAG stack — open embedding model + local vector store + local LLM — trading some quality for privacy and no per-token API cost. Embedding models like `e5`, `bge`, and `all-MiniLM` run locally on CPU.

---

## Practice
1. Run a small instruct model locally with `pipeline` and vary `temperature`, `top_k`, `top_p`.
2. Run a quantized GGUF model with llama.cpp on CPU and compare speed/quality.
3. Build RAG with local embeddings + local LLM and compare with an API-based version.

## Important Questions
See [IMPORTANT-QUESTIONS.md → Open models & fine-tuning](../IMPORTANT-QUESTIONS.md#12-open-models-quantization--fine-tuning).

**Back to:** [06-Fine-tuning-HuggingFace](README.md)
