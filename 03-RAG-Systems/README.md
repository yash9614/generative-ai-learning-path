# 03 - RAG Systems

Retrieval-Augmented Generation is the most practical skill for real applications.

## Start Here (Recommended for Transition / Junior Roles)

**[SIMPLE-RAG-PROJECT-GUIDE.md](SIMPLE-RAG-PROJECT-GUIDE.md)** — A clean, practical end-to-end RAG project you can build and explain.

Includes:
- Short, clear explanations of chunking, embeddings, retrieval, citations, and hallucination
- A simple pipeline you can implement
- A 30–45 second interview explanation
- Common interview questions with short, speakable answers

This is the highest-value starting point if you are moving from a non-technical background into Python / GenAI roles.

---

## Krish Naik RAG Bootcamp Guide (Full Curriculum)

**[KRISH-NAIK-RAG-BOOTCAMP-GUIDE.md](KRISH-NAIK-RAG-BOOTCAMP-GUIDE.md)** — Structured learning path based on the Ultimate RAG Bootcamp (LangChain + LangGraph + LangSmith).

It organizes the full bootcamp into a clear progression:
1. Data Ingestion & Parsing
2. Chunking Strategies (including semantic chunking)
3. Embeddings & Vector Stores
4. Retrieval Techniques (dense, sparse, hybrid, MMR, reranking)
5. Query Transformation (expansion, decomposition, HyDE)
6. Advanced RAG Patterns (Corrective, Adaptive, Self-reflection, Multimodal, PageIndex, CAG)
7. Agentic & LangGraph RAG
8. Evaluation with LangSmith

Includes a notebook map and recommended practice order.

---

## Core Pipeline (Naive)
1. Load documents
2. Split into chunks (with overlap)
3. Create embeddings
4. Store in a vector database
5. Retrieve top-k similar chunks for a query
6. Stuff the chunks into a prompt and generate an answer

## Production RAG (What Actually Ships)
Naive RAG breaks under real data and users. Production systems add:

- **Better retrieval**: Hybrid search (dense + BM25) + Reciprocal Rank Fusion
- **Query improvement**: Rewrite / expand / decompose / multi-query before search
- **Filtering**: Metadata filters (status, department, date, region)
- **Reranking**: Cross-encoder to re-order top candidates
- **Context quality**: Citations, deduplication, compression, parent-child / contextual chunking
- **Evaluation**: Hit@K + RAGAS metrics (Faithfulness, Answer Relevancy, Context Precision/Recall, Answer Correctness) or LLM-as-judge
- **Operational hygiene**: Stable chunk IDs, SHA256 dedup, batch upserts, namespaces, monitoring

**Full guide:** See [PRODUCTION-RAG-GUIDE.md](PRODUCTION-RAG-GUIDE.md) for the complete progression, patterns, and interview framing.

**Handbook extract:** Clean technical overview of hybrid RRF, parent-child chunking, RAGAS, GraphRAG, and related topics is in the companion agentic path: [PYTHON-FOR-GENAI-CONCEPTS.md](https://github.com/yash9614/agentic-ai-learning-path/blob/main/reference/PYTHON-FOR-GENAI-CONCEPTS.md).

## New: Qdrant RAG & Async Queued RAG
**[QDRANT-RAG-AND-ASYNC-QUEUE.md](QDRANT-RAG-AND-ASYNC-QUEUE.md)** — adapted from the `full-stack-ai-with-python/rag` and `rag_queue` reference:
- Two-phase RAG: offline indexing (`PyPDFLoader` → `RecursiveCharacterTextSplitter` → embeddings → Qdrant) and online querying with page-number citations
- Serving RAG through FastAPI, then moving heavy work to background workers with **RQ + Redis/Valkey** (`POST /chat` → `job_id`, `GET /job-status`)
- Reference-code gotchas (`async def` RQ jobs, missing job-status checks) and sync vs async vs queue trade-offs

**Important questions:** [IMPORTANT-QUESTIONS.md → RAG](../IMPORTANT-QUESTIONS.md#3-rag-systems--queued-rag)

## New: Vector Stores, LlamaIndex & RAG Apps
**[VECTOR-STORES-LLAMAINDEX-AND-RAG-APPS.md](VECTOR-STORES-LLAMAINDEX-AND-RAG-APPS.md)** — adapted from the `generative-ai-mastery/Materials` reference (Chroma, Pinecone and Weaviate demos, website chatbot, RAG demos, LlamaIndex notebooks):
- The common RAG skeleton and a comparison of FAISS, Chroma, Qdrant, Pinecone, Weaviate
- Persistence, retrievers and `k`, returning sources
- Modern LCEL RAG (`create_retrieval_chain` + `create_stuff_documents_chain`), swapping to Gemini
- Custom chatbot for any website (URL loader + FAISS)
- LlamaIndex basics, persistence, local Mistral, financial news analysis project pattern
- Streamlit RAG UIs and `st.cache_resource`

**Important questions:** [IMPORTANT-QUESTIONS.md → Vector stores & RAG apps](../IMPORTANT-QUESTIONS.md#10-vector-stores-llamaindex--rag-apps)

## Deep Dive (Iteration 2): Vector DB Operations & LlamaIndex Internals
**[VECTOR-DB-AND-LLAMAINDEX-DEEP-DIVE.md](VECTOR-DB-AND-LLAMAINDEX-DEEP-DIVE.md)** — lessons from the reference outputs (embedding dimension 1536, Chroma persistence files, irrelevant top-k sources, LlamaIndex `source_nodes`), similarity scores and thresholds, MMR, metadata filtering, Pinecone dimensions/namespaces, Weaviate collections and destructive-call risks, Chroma duplicate indexing, FAISS loading safety, LlamaIndex Documents → Nodes → Index, `Settings`, query engine vs chat engine, and response modes.

## External Resources
- **Query transformations**: [d-hackmt/query-transformations](https://github.com/d-hackmt/query-transformations)
- **RAGAS evaluation**: [divesh-sse/RAGAS](https://github.com/divesh-sse/RAGAS)
- **Production toolkit**: [laxmimerit/RAGWire](https://github.com/laxmimerit/RAGWire)
- **Local agentic RAG**: [laxmimerit/Agentic-RAG-with-LangGraph-and-Ollama](https://github.com/laxmimerit/Agentic-RAG-with-LangGraph-and-Ollama)

Full summary also lives in the companion agentic path: `reference/EXTERNAL-RAG-RESOURCES.md`.

## Variations to explore
- Conversational RAG (with chat history)
- Hybrid search (dense + BM25 + RRF)
- Metadata filtering + reranking
- PDF / multimodal (tables & charts as text)
- Query transformation + citations
- Evaluation harness (RAGAS or simple)
- GraphRAG (multi-hop over knowledge graphs)

## Recommended practice
Implement a small RAG system over your own documents, then upgrade it step-by-step to production quality (query transform → hybrid → rerank → eval).

**Next:** `04-Agents-and-LangGraph`.

## Iteration 3: Starters, Diagrams & Project Details
- [Starter 01 — LCEL RAG with Chroma persistence & citations](../starter-templates/01_rag_chroma_citations.py)
- [Starter 05 — LlamaIndex persisted query engine](../starter-templates/05_llamaindex_persisted_query_engine.py)
- [Architecture diagrams: RAG ingestion vs query, LlamaIndex flow](../ARCHITECTURE-DIAGRAMS.md#1-rag-ingestion-vs-query)
- [Financial news metadata, boilerplate filtering, OpenAI vs Gemini RAG](../05-Advanced-Projects/MATERIALS-PROJECT-DEEP-DIVE.md#1-financial-news-analysis-with-llamaindex)
- [Mock Interview Track B](../MOCK-INTERVIEWS-AND-RUBRICS.md#track-b--rag--agents-systems-design-45-min)

## LangChain Cross-Repo: Retrieval Patterns

[LANGCHAIN-RETRIEVAL-PATTERNS.md](LANGCHAIN-RETRIEVAL-PATTERNS.md) — vector stores and FAISS `allow_dangerous_deserialization`, external retrievers (arXiv, Wikipedia, Tavily), multi-source RAG with `RunnableParallel`, fusion retrieval (score-based vs RRF), LLM vs cross-encoder reranking, query transformations (rewriting, step-back, decomposition, multi-query, HyDE), local RAG with Ollama, and RAGAS faithfulness vs answer relevancy.

Sources: [sourangshupal/genai-langchain-tutorials](https://github.com/sourangshupal/genai-langchain-tutorials) (Sourangshu Pal, Krish Naik Academy), [telusko-aliens/agentic-ai-engineering-with-python](https://github.com/telusko-aliens/agentic-ai-engineering-with-python) (Telusko), and [yash9614/agentic-ai-learning-path](https://github.com/yash9614/agentic-ai-learning-path). Interview questions: [IMPORTANT-QUESTIONS.md §16](../IMPORTANT-QUESTIONS.md#16-langchain-10-runnables-retrieval--agents-cross-repo).

## RAG Bootcamp: Ingestion, Multimodal RAG & Alternatives

- [RAG-BOOTCAMP-INGESTION-MULTIMODAL-AND-ALTERNATIVES.md](RAG-BOOTCAMP-INGESTION-MULTIMODAL-AND-ALTERNATIVES.md) — data ingestion and parsing across file types, threshold semantic chunking, CLIP-based multimodal RAG, PageIndex vectorless RAG, Cache-Augmented Generation and semantic caching, and Neo4j graph database Q&A.
- [LangGraph RAG Architectures & LangSmith Evaluation](../04-Agents-and-LangGraph/LANGGRAPH-RAG-ARCHITECTURES-AND-LANGSMITH-EVAL.md) — agentic, Corrective and Adaptive RAG, reflection, iterative retrieval, query planning, multi-source synthesis, memory, multi-agent RAG, guardrails and LangSmith evaluation.
- Source: [yash9614/Ultimate-gar-Bootcamp-Using-angchain-angGraph-Lngsmith](https://github.com/yash9614/Ultimate-gar-Bootcamp-Using-angchain-angGraph-Lngsmith) (RAG bootcamp course dump). Questions: [IMPORTANT-QUESTIONS.md §18](../IMPORTANT-QUESTIONS.md#18-rag-bootcamp-important-rag-concepts-langgraph-rag--langsmith-answered).

## Review Additions: RAG Learning Path, pgvector & Evaluation
- **[RAG-LEARNING-PATH.md](RAG-LEARNING-PATH.md)** — one ordered route through all RAG guides, with overlaps marked.
- **[PGVECTOR-GUIDE.md](PGVECTOR-GUIDE.md)** — pgvector with `langchain-postgres`, HNSW/IVFFlat indexes, metadata filters, hybrid search with `tsvector`.
- **[LANGSMITH-AND-RAGAS-EVALUATION.md](LANGSMITH-AND-RAGAS-EVALUATION.md)** — tracing, datasets, offline/online evaluation, prompt hub, RAGAS metrics.
- **[PRODUCTION-RAG-GUIDE.md §6–11](PRODUCTION-RAG-GUIDE.md#6-chunking-in-production)** — chunking, citations, caching, evaluation gates, failure modes, checklist.

## Bootcamp-Inspired Parsing, Memory and Evaluation Starters

Original starters, linked to Sunny Savita's [Full-Stack GenAI Bootcamp](https://github.com/sunnysavita10/Full-Stack-GenAI-Bootcamp-1.0) (no license; reference only):

- [Starter 09 — memory-augmented RAG](../starter-templates/09_memory_augmented_rag.py), from [Assignment-06](https://github.com/sunnysavita10/Full-Stack-GenAI-Bootcamp-1.0/tree/main/Assignment-06-memory_augmented_rag_assignment).
- [Starter 11 — DeepEval for RAG and agents](../starter-templates/11_deepeval_rag_and_agent_eval.py), from [Class 58](https://github.com/sunnysavita10/Full-Stack-GenAI-Bootcamp-1.0/tree/main/Class-58-14-Nov-2026-Evaluation) and [Class 59](https://github.com/sunnysavita10/Full-Stack-GenAI-Bootcamp-1.0/tree/main/Class-59-15-Nov-2026-Evaluation-part-2-deepeval). See [DeepEval §7](LANGSMITH-AND-RAGAS-EVALUATION.md#7-deepeval-for-rag-and-agent-evaluation).
- [Starter 12 — PDF parsing](../starter-templates/12_pdf_parsing_for_rag.py), from [Class 30](https://github.com/sunnysavita10/Full-Stack-GenAI-Bootcamp-1.0/tree/main/Class-30-Data-Parsing-for-RAG) and [Class 32](https://github.com/sunnysavita10/Full-Stack-GenAI-Bootcamp-1.0/tree/main/Class-32-18-July-2026-Data-Parsing-Extended). See [ingestion §12](PRODUCTION-RAG-GUIDE.md#12-ingestion-and-parsing-before-retrieval).
- [Starter 14 — multimodal Qdrant RAG](../starter-templates/14_multimodal_qdrant_rag.py), from [Class 39](https://github.com/sunnysavita10/Full-Stack-GenAI-Bootcamp-1.0/tree/main/Class-39-16-Aug-2026-MM-RAG-Project-Final) and [Assignment-05](https://github.com/sunnysavita10/Full-Stack-GenAI-Bootcamp-1.0/tree/main/Assignment-05-RAG-MMRAG).
- Overlap topics, link only: [Class 36 retrievers](https://github.com/sunnysavita10/Full-Stack-GenAI-Bootcamp-1.0/tree/main/Class-36-29-July-5-Aug-2026-Retriever) and [Class 37 advanced retrievers](https://github.com/sunnysavita10/Full-Stack-GenAI-Bootcamp-1.0/tree/main/Class-37-08-Aug-2026-prompting-advance-retriever).

## Contextual Retrieval and Late Chunking
**[CONTEXTUAL-RETRIEVAL-AND-LATE-CHUNKING.md](CONTEXTUAL-RETRIEVAL-AND-LATE-CHUNKING.md)** — preserving document context in RAG chunks, with cost trade-offs.  
**Important questions:** [IMPORTANT-QUESTIONS.md](../IMPORTANT-QUESTIONS.md#contextual-retrieval-and-late-chunking)
