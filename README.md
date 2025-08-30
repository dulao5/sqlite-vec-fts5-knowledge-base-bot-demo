# SQLite Hybrid Search Q&A Agent

This project provides a lightweight, yet powerful, Question-Answering (Q&A) system using a hybrid retrieval approach over a SQLite database. It's designed to be a "lean and beautiful" solution for small to medium-sized enterprise knowledge bases.

The system combines vector similarity search (VSS) and keyword-based full-text search (FTS5) to retrieve relevant document chunks, re-ranks them, and then uses a Large Language Model (LLM) to generate a natural language answer with source attribution.

## ✨ Features

- **Hybrid Retrieval**: Combines semantic search (via OpenAI Embeddings) and keyword search (SQLite FTS5) for robust and accurate retrieval.
- **Cross-Modal Weighting**: Boosts the relevance of documents containing specific numbers or proper nouns found in the query, identified using spaCy.
- **Re-ranking**: Uses Reciprocal Rank Fusion (RRF) to merge and rank candidates from both retrieval methods.
- **Source Attribution**: The final answer explicitly cites the source documents it's based on, enhancing explainability.
- **Commercially Viable**: Built entirely on open-source software with commercial-friendly licenses (MIT, Apache 2.0) and OpenAI's commercial APIs.
- **Simple Deployment**: Easily deployable as a single container using Docker Compose.
- **Efficient & Scalable**: Leverages the power of SQLite with its VSS and FTS5 extensions, suitable for knowledge bases with 100k to 5M entries on a single machine.

## ⚙️ Tech Stack

| Component              | Tool / Library                                       | License              |
| ---------------------- | ---------------------------------------------------- | -------------------- |
| **Web UI**             | Streamlit                                            | Apache 2.0           |
| **Orchestration**      | LangChain                                            | MIT                  |
| **LLM & Embeddings**   | OpenAI (GPT-4o, text-embedding-3-small)              | Commercial           |
| **Database & Search**  | SQLite with `vss` and `fts5` extensions              | Public Domain / MIT  |
| **Keyword Extraction** | KeyBERT                                              | MIT                  |
| **NER for Weighting**  | spaCy                                                | MIT                  |
| **Deployment**         | Docker                                               | Apache 2.0           |

## 🚀 Getting Started

### Prerequisites

- Docker and Docker Compose
- An OpenAI API Key

### 1. Clone the Repository

```bash
git clone <repository-url>
cd sqlite_hybrid_search_agent
```

### 2. Configure Environment

Copy the example environment file and add your OpenAI API key.

```bash
cp .env.example .env
```

Now, edit `.env` and insert your key:

```
OPENAI_API_KEY="sk-..."
```

### 3. Add Your Documents

Place your text-based documents (`.txt`, `.md`) into the `./docs` directory. A sample file is included.

### 4. Build and Run the Services

The first time you run this, Docker will build the image, which includes downloading all Python packages and the spaCy model.

```bash
docker-compose up --build
```

The web application will be available at `http://localhost:8501`.

### 5. Load Data into SQLite

Before you can ask questions, you need to process your documents and load them into the SQLite database.

Open a **new terminal** and run the following command:

```bash
docker-compose exec agent python tool/load_docs_to_sqlite_vss_fts5.py
```

This script will:
1. Read all documents from the `./docs` folder.
2. Generate embeddings for each document chunk using the OpenAI API.
3. Create and populate the SQLite database (`knowledge_base.db`) with content, FTS indexes, and vector embeddings.

### 6. Start Asking Questions!

Refresh the Streamlit web page. You can now ask questions about the content of your documents.

## 📁 Project Structure

```
/
├── app/
│   └── main.py             # Streamlit web application
├── lib/
│   ├── config.py           # Centralized configuration
│   └── retriever.py        # Core hybrid retrieval and Q&A logic
├── tool/
│   └── load_docs_to_sqlite_vss_fts5.py # Data ingestion script
├── unittest/
│   └── test_retriever.py   # Unit tests for the retriever
├── docs/                   # Place your documents here
├── sqlite_db/              # Stores the generated SQLite database
├── .env.example            # Environment variable template
├── .gitignore
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

## ⚖️ License

This project is licensed under the MIT License. See the `LICENSE` file for details.
