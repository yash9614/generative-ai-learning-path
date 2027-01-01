# Hugging Face `pipeline` Basics — Multimodal (Image + Text)

> Source inspiration: `full-stack-ai-with-python/hf_basic/main.py` from the reference repo [Nrish_Karik_SataDience](https://github.com/yash9614/Nrish_Karik_SataDience/tree/main/full-stack-ai-with-python).

The Hugging Face **`pipeline`** API is the quickest way to run open models locally (or on your own GPU/server) without writing model-specific inference code.

```bash
uv add transformers torch accelerate
# Gated models (e.g. some Gemma variants) require accepting the license on the Hub
# and logging in: huggingface-cli login   (uses HUGGINGFACEHUB_API_TOKEN)
```

```python
from transformers import pipeline

pipe = pipeline("image-text-to-text", model="google/gemma-3-4b-it")

messages = [
    {
        "role": "user",
        "content": [
            {"type": "image", "url": "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/p-blog/candy.JPG"},
            {"type": "text", "text": "What animal is on the candy?"},
        ],
    },
]

result = pipe(text=messages)
print(result)
```

## Key points
- **`pipeline(task, model)`** downloads the model + processor/tokenizer from the Hub (cached locally) and wires up pre-processing → inference → post-processing.
- **Task names** select the behaviour, e.g. `"text-generation"`, `"image-text-to-text"`, `"text-classification"`, `"automatic-speech-recognition"`, `"feature-extraction"` (embeddings). Transformers v5 removed the older `"summarization"`, `"translation"` and `"text2text-generation"` pipelines; for those tasks, load the tokenizer and model directly and call `generate`, or prompt an instruct model.
- **Chat format:** instruct models expect messages with `role` and `content`; for multimodal input, `content` is a list of parts (`image` + `text`) — the same idea as OpenAI's multimodal messages (see [Tokenization & LLM APIs](../01-Foundations/TOKENIZATION-AND-LLM-APIS.md)).
- **Instruction-tuned (`-it`) models** follow chat instructions; base models just continue text.
- **Chat templates:** the pipeline applies the model's chat template; manually, use `processor.apply_chat_template(...)`.
- **Hardware:** 4B-parameter models need several GB of RAM/VRAM; use smaller models, quantization, or hosted Inference Endpoints on modest machines.
- **Local vs hosted:** local = privacy, no per-token cost, full control; hosted APIs = stronger models, no infra to manage.

## Practice
1. Run the image Q&A above with a different image and question.
2. Try `pipeline("text-generation", model=...)` with a chat message list.
3. Compare answers from the local model vs a hosted vision model.

## Important Questions
See [IMPORTANT-QUESTIONS.md → Hugging Face](../IMPORTANT-QUESTIONS.md#7-hugging-face--fine-tuning).

**Back to:** [06-Fine-tuning-HuggingFace](README.md)
