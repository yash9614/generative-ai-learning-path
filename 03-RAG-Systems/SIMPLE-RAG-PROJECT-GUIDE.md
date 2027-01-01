# Simple End-to-End RAG Project Guide

A clean, practical RAG project you can build, explain, and show in interviews.

Written for someone transitioning from a non-technical background into Python / GenAI roles.

---

## What this project does

You give it a PDF (for example, a company policy document or product manual).  
You ask a question in plain English.  
It finds the relevant parts of the PDF and answers using only that information, with page citations.

**Example:**  
Question: “What is the return policy for damaged items?”  
Answer: “According to page 4, damaged items can be returned within 30 days with the original receipt.”

---

## Core concepts (short and clear)

### 1. Chunking
A long PDF is split into smaller pieces (chunks) so the system can search them efficiently.

- Too small → the answer might get cut in half
- Too large → the search becomes less precise
- Overlap between chunks helps avoid losing information at the edges

**Interview line:**  
“Chunking breaks documents into smaller pieces so we can retrieve only the relevant parts instead of the entire document.”

### 2. Embeddings
An embedding is a list of numbers that represents the meaning of a piece of text.

Similar meanings get similar numbers.  
This lets the system find chunks that are about the same topic as the question, even if they don’t use the exact same words.

**Interview line:**  
“Embeddings turn text into numbers so we can measure how similar a question is to different parts of the document.”

### 3. Retrieval
When a user asks a question, the system:
1. Converts the question into an embedding
2. Finds the most similar chunks in the database
3. Sends those chunks to the language model

**Interview line:**  
“Retrieval finds the most relevant pieces of the document before the model generates an answer.”

### 4. Citations
Each chunk keeps metadata (like the page number).  
The model is instructed to mention the page when it answers.

**Interview line:**  
“Citations show which part of the document the answer came from, so the user can verify it.”

### 5. Hallucination
A hallucination is when the model makes up information that is not in the retrieved chunks.

Ways to reduce it:
- Tell the model: “Answer only from the provided context. If the answer is not there, say you don’t know.”
- Ask for citations
- Check the answer against the retrieved chunks

**Interview line:**  
“Hallucination means the model invents information. In RAG we reduce it by forcing the model to answer only from the retrieved context and by asking for citations.”

---

## The simple pipeline

```text
1. Load PDF
2. Split into chunks (with overlap)
3. Create embeddings and store them
4. When user asks a question:
   - Embed the question
   - Retrieve the most similar chunks
   - Send chunks + question to the LLM
   - Ask the LLM to answer with page citations
```

---

## Complete code example

```python
import os
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

load_dotenv()  # expects OPENAI_API_KEY in .env

OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-6-luna")

# ---------- 1. Load and split ----------
loader = PyPDFLoader("policy.pdf")
docs = loader.load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)
chunks = splitter.split_documents(docs)

# ---------- 2. Embed and store ----------
embeddings = OpenAIEmbeddings()
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="./chroma_db"  # optional: save to disk
)

retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

# ---------- 3. Prompt that asks for citations ----------
prompt = ChatPromptTemplate.from_template("""
Answer the question using only the context below.
If the answer is not in the context, say "I don't know".
Mention the page number(s) from the metadata when possible.

Context:
{context}

Question: {question}
""")

llm = ChatOpenAI(model=OPENAI_MODEL, temperature=0, reasoning_effort="none")

def format_docs(docs):
    return "\n\n".join(
        f"Page {doc.metadata.get('page', '?')}: {doc.page_content}"
        for doc in docs
    )

# ---------- 4. RAG chain ----------
rag_chain = (
    {
        "context": retriever | format_docs,
        "question": RunnablePassthrough()
    }
    | prompt
    | llm
    | StrOutputParser()
)

# ---------- 5. Ask a question ----------
question = "What is the return policy for damaged items?"
answer = rag_chain.invoke(question)
print(answer)
```

### What the code does (step by step)

1. **Load** the PDF and keep page numbers in metadata.
2. **Split** into chunks of ~1000 characters with 200-character overlap.
3. **Embed** the chunks and store them in Chroma.
4. **Retrieve** the 4 most similar chunks for a question.
5. **Format** the chunks so the model sees the page number.
6. **Prompt** the model to answer only from the context and cite pages.
7. **Generate** the final answer.

---

## Smaller pieces you can test separately

**Just load and split:**
```python
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

loader = PyPDFLoader("policy.pdf")
docs = loader.load()
print(f"Loaded {len(docs)} pages")

splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_documents(docs)
print(f"Created {len(chunks)} chunks")
print(chunks[0].page_content[:200])
print(chunks[0].metadata)
```

**Just retrieve (no LLM yet):**
```python
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
results = retriever.invoke("return policy")
for doc in results:
    print(doc.metadata.get("page"), doc.page_content[:150])
```

---

## How to explain this project in an interview (30–45 seconds)

“I built a simple RAG system over a PDF. It splits the document into chunks, creates embeddings, and stores them in a vector database. When a user asks a question, it retrieves the most relevant chunks and asks the language model to answer only from those chunks, with page citations. This reduces hallucinations and makes the answer traceable.”

---

## Common interview questions and short answers

**Q: What is RAG?**  
A: Retrieval-Augmented Generation. Instead of relying only on the model’s training data, we first retrieve relevant information from our own documents and then generate the answer from that information.

**Q: Why do we need chunking?**  
A: Documents are too long to search effectively as one piece. Chunking lets us retrieve only the relevant parts.

**Q: Why embeddings?**  
A: So we can find text that is similar in meaning, not just matching exact keywords.

**Q: How do you reduce hallucinations in RAG?**  
A: By retrieving good context, instructing the model to answer only from that context, and requiring citations.

**Q: What is the difference between RAG and fine-tuning?**  
A: RAG pulls in external knowledge at query time and can be updated easily. Fine-tuning changes the model’s behavior or style, but it is not a good way to add frequently changing facts.

---

## What to build next (optional)

Once this simple version works, you can improve it step by step:
1. Add hybrid search (keywords + embeddings)
2. Add a reranker
3. Add better evaluation (check if the answer is supported by the chunks)

But the simple version above is already enough to talk about confidently in most junior or transition interviews.

---

**Related files in this repo:**
- [KRISH-NAIK-RAG-BOOTCAMP-GUIDE.md](KRISH-NAIK-RAG-BOOTCAMP-GUIDE.md)
- [PRODUCTION-RAG-GUIDE.md](PRODUCTION-RAG-GUIDE.md)
- [RAG-BOOTCAMP-INGESTION-MULTIMODAL-AND-ALTERNATIVES.md](RAG-BOOTCAMP-INGESTION-MULTIMODAL-AND-ALTERNATIVES.md)
