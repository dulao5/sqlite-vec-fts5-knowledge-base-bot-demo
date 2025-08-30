import streamlit as st
import os
import sys
from dotenv import load_dotenv
import traceback

# Add project root to sys.path to allow importing from lib
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Load environment variables from .env file
load_dotenv()

# Now we can import our modules
try:
    from lib.retriever import HybridRetriever, QASystem
    from lib.config import DB_PATH
except ImportError as e:
    st.error(f"Failed to import modules. Ensure all dependencies are installed and paths are correct. Error: {e}")
    st.stop()

st.set_page_config(page_title="SQLite RAG Agent", layout="wide")

st.title("SQLite Hybrid Search Q&A Agent (小而美方案)")
st.markdown("This agent uses a hybrid retrieval system (Vector Search + Full-Text Search) on a SQLite database to answer questions based on documents in the `./docs` directory.")

# Check for prerequisites
if not os.getenv("OPENAI_API_KEY"):
    st.error("OPENAI_API_KEY is not set. Please create a `.env` file with your key.")
    st.stop()

if not os.path.exists(DB_PATH):
    st.warning(f"Database not found at {DB_PATH}. Please run the data loading script first:")
    st.code("docker-compose exec agent python tool/load_docs_to_sqlite_vss_fts5.py")
    st.stop()

@st.cache_resource
def load_qa_system():
    """Loads the Q&A system, caching it for performance."""
    try:
        retriever = HybridRetriever()
        return QASystem(retriever)
    except Exception as e:
        st.error(f"Failed to initialize the Q&A system: {e}")
        return None

qa_system = load_qa_system()

def main():
    try:
        if qa_system:
            # Initialize session state for chat history
            if "messages" not in st.session_state:
                st.session_state.messages = []

            # Display chat messages from history on app rerun
            for message in st.session_state.messages:
                with st.chat_message(message["role"]):
                    st.markdown(message["content"])

            # React to user input
            if prompt := st.chat_input("Ask a question about the documents..."):
                # Display user message in chat message container
                st.chat_message("user").markdown(prompt)
                # Add user message to chat history
                st.session_state.messages.append({"role": "user", "content": prompt})

                with st.chat_message("assistant"):
                    with st.spinner("Thinking... (Performing hybrid search and generating answer)"):
                        try:
                            answer, details = qa_system.answer(prompt)
                            
                            # Display keywords that were used for the search
                            if details.get('keywords'):
                                st.info(f"🔍 Searched for keywords: `{', '.join(details['keywords'])}`")
                            
                            st.markdown(answer)
                            
                            with st.expander("View Debug Information"):
                                st.subheader("Vector Search Results (Top 5)")
                                if details.get('vss_results'):
                                    for res in details['vss_results'][:5]:
                                        st.code(f"Source: {res.get('source', 'N/A')} (Chunk #{res.get('chunk_num', 'N/A')})\nDistance: {res.get('distance', 0.0):.4f}\nContent: {res.get('content', '')[:100]}...", language=None)
                                else:
                                    st.warning("No vector search results.")

                                st.subheader("Full-Text Search Results (Top 5)")
                                if details.get('fts_results'):
                                    for res in details['fts_results'][:5]:
                                        st.code(f"Source: {res.get('source', 'N/A')} (Chunk #{res.get('chunk_num', 'N/A')})\nBM25 Rank: {res.get('rank', 0.0):.4f}\nContent: {res.get('content', '')[:100]}...", language=None)
                                else:
                                    st.warning("No full-text search results.")

                                st.subheader("Re-ranked Final Results")
                                if details.get('final_results'):
                                    for res in details['final_results']:
                                        st.code(f"Source: {res.get('source', 'N/A')} (Chunk #{res.get('chunk_num', 'N/A')})\nFinal Score: {res.get('score', 0.0):.4f}\nContent: {res.get('content', '')[:100]}...", language=None)
                                else:
                                    st.warning("No final results.")

                            # Add assistant response to chat history
                            st.session_state.messages.append({"role": "assistant", "content": answer})

                        except Exception as e:
                            # Log the full error to the console for detailed diagnosis
                            print("--- ERROR --- A critical error occurred in the Streamlit app ---")
                            traceback.print_exc()
                            print("-----------------------------------------------------------------")

                            # Display a more informative error in the Streamlit UI
                            st.error(f"An error occurred: **{type(e).__name__}**")
                            st.write(e)
                            
                            # Show the full traceback in an expander for technical users
                            with st.expander("View Full Error Traceback"):
                                st.code(traceback.format_exc())

                            # Also add a simplified error to the chat history
                            error_message_for_history = f"Error: {type(e).__name__}"
                            st.session_state.messages.append({"role": "assistant", "content": error_message_for_history})
        else:
            st.error("Q&A System could not be loaded. Please check the logs for errors.")
    except Exception as e:
        st.error(f"Error: {str(e)}")
        traceback.print_exc()

if __name__ == "__main__":
    main()
