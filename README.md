# 📒 Hellobooks AI — Accounting Q&A Assistant

> An AI-powered bookkeeping assistant built with RAG (Retrieval-Augmented Generation), FAISS vector search, local sentence embeddings, and Anthropic Claude as the LLM.

---

## 🧠 Architecture Overview

```
User Question
     │
     ▼
┌─────────────────────────┐
│  Sentence Transformer   │  ← Generates query embedding (all-MiniLM-L6-v2)
│  (Local, Free, No API)  │
└─────────────────────────┘
     │  Query Vector
     ▼
┌─────────────────────────┐
│   FAISS Vector Store    │  ← Searches top-K similar document chunks
│   (IndexFlatIP)         │
└─────────────────────────┘
     │  Top-K Relevant Chunks
     ▼
┌─────────────────────────┐
│    Prompt Builder       │  ← Formats context + question into LLM prompt
└─────────────────────────┘
     │  Enriched Prompt
     ▼
┌─────────────────────────┐
│   Anthropic Claude      │  ← Generates the final answer
│   (claude-sonnet)       │
└─────────────────────────┘
     │
     ▼
   Answer + Sources
```

---

## 📁 Project Structure

```
hellobooks/
├── knowledge_base/                  # Task 1: Knowledge base documents
│   ├── 01_bookkeeping.md
│   ├── 02_invoices.md
│   ├── 03_profit_and_loss.md
│   ├── 04_balance_sheet.md
│   ├── 05_cash_flow.md
│   ├── 06_accounts_payable_receivable.md
│   ├── 07_taxes_compliance.md
│   └── 08_financial_ratios.md
├── src/                             # Task 2: RAG system modules
│   ├── knowledge_base.py            #   Document loader & chunker
│   ├── vector_store.py              #   FAISS embeddings & retrieval
│   └── rag_engine.py                #   RAG orchestration + Claude API
├── main.py                          # CLI entry point
├── requirements.txt                 # Python dependencies
├── Dockerfile                       # Task 3: Container definition
├── .env.example                     # Environment variable template
├── .gitignore
└── README.md
```

---

## 🗂️ Knowledge Base Topics

| File | Topic |
|------|-------|
| `01_bookkeeping.md` | What is bookkeeping, double-entry system, cash vs accrual |
| `02_invoices.md` | Invoice types, components, payment terms, AR vs AP |
| `03_profit_and_loss.md` | P&L structure, gross/net profit, margins |
| `04_balance_sheet.md` | Assets, liabilities, equity, accounting equation |
| `05_cash_flow.md` | Operating/investing/financing activities, free cash flow |
| `06_accounts_payable_receivable.md` | AP/AR workflows, DSO, DPO, working capital |
| `07_taxes_compliance.md` | GST, income tax, payroll tax, filing deadlines |
| `08_financial_ratios.md` | Liquidity, profitability, efficiency, leverage ratios |

---

## ⚙️ Tech Stack

| Component | Technology |
|-----------|-----------|
| Language | Python 3.11 |
| Embeddings | `sentence-transformers` — `all-MiniLM-L6-v2` (local, free) |
| Vector Store | `FAISS` (IndexFlatIP with L2-normalized vectors = cosine similarity) |
| LLM | Anthropic Claude (`claude-sonnet-4-20250514`) |
| CLI UI | `rich` |
| Container | Docker |

---

## 🚀 Setup & Running

### Prerequisites
- Python 3.11+
- An [Anthropic API key](https://console.anthropic.com/)
- (Optional) Docker

---

### Option 1: Run Locally (Python)

**1. Clone the repository**
```bash
git clone https://github.com/YOUR_USERNAME/hellobooks-ai.git
cd hellobooks-ai
```

**2. Create and activate a virtual environment**
```bash
python -m venv venv
source venv/bin/activate        # macOS/Linux
venv\Scripts\activate           # Windows
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

**4. Set your API key**
```bash
cp .env.example .env
# Open .env and replace with your actual key:
# ANTHROPIC_API_KEY=sk-ant-...
```

**5. Run the assistant**
```bash
python main.py
```

---

### Option 2: Run with Docker

**1. Build the image**
```bash
docker build -t hellobooks-ai .
```

**2. Run the container** (pass API key as environment variable)
```bash
docker run -it \
  -e ANTHROPIC_API_KEY=your_key_here \
  hellobooks-ai
```

> The `-it` flag is required for the interactive CLI.

---

## 💬 Usage

Once running, you'll see an interactive prompt:

```
You: What is the difference between accounts payable and accounts receivable?

📚 Hellobooks AI Answer
────────────────────────────────────────
Accounts Payable (AP) represents money your business OWES to suppliers...
Accounts Receivable (AR) represents money owed TO your business by customers...
```

### CLI Commands

| Input | Action |
|-------|--------|
| Any question | Get an AI-powered answer |
| `examples` | Show sample accounting questions |
| `sources` | Toggle display of retrieved document chunks |
| `quit` / `exit` / `q` | Exit the application |

---

## 🏗️ How the RAG Pipeline Works

1. **Document Loading** (`src/knowledge_base.py`): Markdown files are loaded and split into chunks at H2 section boundaries for fine-grained retrieval.

2. **Embedding Generation** (`src/vector_store.py`): Each chunk is embedded using `sentence-transformers/all-MiniLM-L6-v2` — a fast, accurate model that runs entirely locally with no API costs.

3. **FAISS Indexing**: Embeddings are stored in a FAISS `IndexFlatIP` (inner product) index. Vectors are L2-normalized so inner product equals cosine similarity. The index is cached to disk after the first run.

4. **Retrieval**: At query time, the question is embedded with the same model. FAISS returns the top-3 most similar chunks using approximate nearest neighbor search.

5. **Prompt Construction** (`src/rag_engine.py`): Retrieved chunks are formatted with their source labels and combined with the user's question into a structured prompt.

6. **LLM Generation**: The prompt is sent to Claude via the Anthropic API. Claude is instructed to answer only from the provided context and to acknowledge gaps in its knowledge base honestly.

---

## 🧪 Example Questions to Try

- What is double-entry bookkeeping?
- How do I read a balance sheet?
- What is free cash flow and how is it calculated?
- Explain the difference between gross profit and net profit.
- What are the payment terms on an invoice?
- What is Days Sales Outstanding?
- How does the current ratio measure liquidity?
- What taxes does a business need to file?

---

## 📈 Extending the Project

- **Add more documents**: Drop additional `.md` files into `knowledge_base/` and delete `.cache/` to trigger a rebuild.
- **Swap the LLM**: Change `CLAUDE_MODEL` in `src/rag_engine.py` or replace with OpenAI/Gemini client.
- **Add a web UI**: Wrap `rag_engine.py` in a FastAPI or Streamlit app.
- **Use a persistent vector DB**: Replace FAISS with ChromaDB or Pinecone for cloud-scale retrieval.
- **Add re-ranking**: Use a cross-encoder model to re-rank retrieved chunks before sending to the LLM.

---

## 📄 License

MIT License — free to use, modify, and distribute.

---

*Built for Hellobooks internship assignment — demonstrating RAG, embeddings, FAISS, and LLM integration.*
