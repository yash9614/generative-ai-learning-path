# 01 - Foundations

Before jumping into LangChain, understand the building blocks.

## Topics
- Text preprocessing (tokenization, stemming, lemmatization, stopwords)
- Bag of Words, TF-IDF, Word2Vec
- RNNs, LSTMs, Bidirectional RNNs
- Attention mechanism and Transformers
- Embeddings

## Transformer Intuition

For a focused walkthrough of Transformer intuition (self-attention, why attention, positional encoding, encoder/decoder ideas):

- **sunnysavita10/Full-Stack-GenAI-Bootcamp-1.0** → `Class-09-19-Apr-Transformer-Intution`  
  Contains handwritten notes PDF and Notion notes PDF.  
  Follow with Class-10 (part 2) and later classes on self-attention / multi-head.

See also the class mapping in the companion agentic path: [SUNNYSAVITA-FULLSTACK-GENAI-BOOTCAMP.md](https://github.com/yash9614/agentic-ai-learning-path/blob/main/reference/SUNNYSAVITA-FULLSTACK-GENAI-BOOTCAMP.md).

## New: Tokenization & First LLM API Calls
**[TOKENIZATION-AND-LLM-APIS.md](TOKENIZATION-AND-LLM-APIS.md)** — hands-on notes adapted from the `full-stack-ai-with-python` reference (`01_tokenization`, `hello_world`, `image`):
- Tokenization with `tiktoken`: encode/decode, why token counts matter (cost, context window, RAG chunking)
- First chat completion with the OpenAI SDK, message roles, `.env` for keys
- Calling Gemini through its OpenAI-compatible endpoint, and the native `google-genai` SDK
- Multimodal input: sending an image with text to a vision model

**Important questions:** [IMPORTANT-QUESTIONS.md → Foundations](../IMPORTANT-QUESTIONS.md#1-foundations-tokenization-llm-apis-multimodal)

## What to do
Review the classical NLP notebooks and PDFs from the original materials if you need a refresher.  
Focus on understanding **what embeddings are** and why vector similarity works — this is the foundation of RAG.  
Spend time on the Transformer intuition notes above so attention and multi-head concepts are clear before agents and RAG.

**Next:** Move to `02-LangChain-Basics`.
