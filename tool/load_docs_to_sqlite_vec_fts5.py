import os
import sqlite3
import glob
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
import sys
import numpy as np

# Add project root to sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lib.config import DB_PATH, DOCS_DIR, EMBEDDING_MODEL, OPENAI_API_KEY
from lib.text_processing import preprocess_for_indexing

# Load environment variables from .env file
load_dotenv()

# --- Database Functions ---

def get_db_connection():
    """Establishes a connection to the SQLite database and loads the vec extension."""
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.enable_load_extension(True)
    try:
        conn.load_extension('/usr/local/lib/vec0')
        print("sqlite-vec extension loaded successfully.")
    except Exception as e:
        print(f"Error loading sqlite-vec extension: {e}")
        sys.exit(1)
    conn.enable_load_extension(False)
    return conn

def create_tables(conn):
    """Creates the necessary tables (documents, FTS, vec) in the database."""
    cursor = conn.cursor()
    
    cursor.execute("DROP TABLE IF EXISTS documents")
    cursor.execute("DROP TABLE IF EXISTS documents_fts")
    cursor.execute("DROP TABLE IF EXISTS documents_vec")

    cursor.execute("""
    CREATE TABLE documents (
        id INTEGER PRIMARY KEY,
        source TEXT NOT NULL,
        chunk_num INTEGER NOT NULL,
        content TEXT NOT NULL,
        content_fts TEXT,
        UNIQUE(source, chunk_num, content)
    )
    """)
    
    cursor.execute("""
    CREATE VIRTUAL TABLE documents_fts USING fts5(
        content_fts,
        content='documents',
        content_rowid='id'
    )
    """)
    
    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL, openai_api_key=OPENAI_API_KEY)
    try:
        embedding_dim = len(embeddings.embed_query("test"))
    except Exception as e:
        print(f"Failed to get embedding dimension from OpenAI: {e}")
        sys.exit(1)

    cursor.execute(f"""
    CREATE VIRTUAL TABLE documents_vec USING vec0(
        embedding float[{embedding_dim}]
    )
    """)
    
    cursor.executescript("""
    CREATE TRIGGER documents_after_insert AFTER INSERT ON documents
    BEGIN
        INSERT INTO documents_fts(rowid, content_fts) VALUES (new.id, new.content_fts);
    END;
    """)
    
    conn.commit()
    print(f"Database tables created for embedding dimension: {embedding_dim}")

def load_documents():
    """Loads and chunks documents from the DOCS_DIR using a text splitter."""
    docs = []
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    for ext in ["*.txt", "*.md"]:
        for file_path in glob.glob(os.path.join(DOCS_DIR, ext)):
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
                chunks = text_splitter.split_text(content)
                for i, chunk in enumerate(chunks):
                    docs.append({"source": os.path.basename(file_path), "content": chunk, "chunk_num": i + 1})
    return docs

def main():
    """Main function to build the database."""
    if not OPENAI_API_KEY or len(OPENAI_API_KEY) < 10:
        print("Error: OPENAI_API_KEY environment variable not set or invalid.")
        sys.exit(1)

    conn = get_db_connection()
    create_tables(conn)
    
    docs = load_documents()
    if not docs:
        print(f"No documents found in {DOCS_DIR}. Please add some text files.")
        conn.close()
        return

    print(f"Found {len(docs)} document chunks to process.")
    
    # Preprocess content for FTS
    print("Preprocessing text for Full-Text Search...")
    for doc in docs:
        doc['content_fts'] = preprocess_for_indexing(doc['content'])

    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL, openai_api_key=OPENAI_API_KEY)
    cursor = conn.cursor()
    
    contents = [doc['content'] for doc in docs]
    print("Generating embeddings... This may take a moment.")
    try:
        doc_embeddings = embeddings.embed_documents(contents)
    except Exception as e:
        print(f"Failed to generate embeddings from OpenAI: {e}")
        conn.close()
        sys.exit(1)
    print("Embeddings generated.")

    print("Inserting data into database...")
    for i, doc in enumerate(docs):
        # Insert into main table
        cursor.execute("INSERT INTO documents (source, chunk_num, content, content_fts) VALUES (?, ?, ?, ?)", 
                       (doc['source'], doc['chunk_num'], doc['content'], doc['content_fts']))
        row_id = cursor.lastrowid
        
        embedding = np.array(doc_embeddings[i], dtype=np.float32).tobytes()
        cursor.execute("INSERT INTO documents_vec (rowid, embedding) VALUES (?, ?)", (row_id, embedding))

    conn.commit()
    conn.close()
    
    print(f"Successfully loaded {len(docs)} document chunks into the database.")

if __name__ == "__main__":
    main()
