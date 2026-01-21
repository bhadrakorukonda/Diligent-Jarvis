"""
Streamlit UI for Enterprise Jarvis.
Interactive chatbot interface with document upload.
"""

import streamlit as st
import requests
from pathlib import Path
from typing import List, Dict, Any
import logging

from config.settings import settings

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# API Configuration
API_URL = f"http://{settings.api.host}:{settings.api.port}"


def initialize_session_state():
    """Initialize Streamlit session state."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    if "api_healthy" not in st.session_state:
        st.session_state.api_healthy = False


def check_api_health() -> bool:
    """Check if API is healthy."""
    try:
        response = requests.get(f"{API_URL}/health", timeout=5)
        if response.status_code == 200:
            data = response.json()
            return data.get("status") == "healthy"
        return False
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return False


def upload_document(file) -> Dict[str, Any]:
    """Upload document to API."""
    try:
        files = {"file": (file.name, file, file.type)}
        response = requests.post(
            f"{API_URL}/ingest",
            files=files,
            timeout=60
        )
        response.raise_for_status()
        return response.json()
    except Exception as e:
        logger.error(f"Upload failed: {e}")
        return {"error": str(e)}


def query_api(query: str, temperature: float = 0.7) -> Dict[str, Any]:
    """Query the API."""
    try:
        response = requests.post(
            f"{API_URL}/query",
            json={
                "query": query,
                "temperature": temperature,
                "max_tokens": 500
            },
            timeout=30
        )
        response.raise_for_status()
        return response.json()
    except Exception as e:
        logger.error(f"Query failed: {e}")
        return {"error": str(e)}


def get_stats() -> Dict[str, Any]:
    """Get database statistics."""
    try:
        response = requests.get(f"{API_URL}/stats", timeout=5)
        response.raise_for_status()
        return response.json()
    except Exception as e:
        logger.error(f"Failed to get stats: {e}")
        return {}


def render_sidebar():
    """Render sidebar with settings and document upload."""
    with st.sidebar:
        st.title("⚙️ Settings")
        
        # API Health Status
        st.subheader("System Status")
        if st.button("Check Health", key="health_check"):
            st.session_state.api_healthy = check_api_health()
        
        if st.session_state.api_healthy:
            st.success("✅ API Healthy")
        else:
            st.error("❌ API Unavailable")
            st.info(f"Ensure API is running at: {API_URL}")
        
        st.divider()
        
        # Document Upload
        st.subheader("📄 Upload Documents")
        uploaded_file = st.file_uploader(
            "Upload a document",
            type=["txt", "pdf", "docx", "md"],
            help="Upload documents to add them to the knowledge base"
        )
        
        if uploaded_file is not None:
            if st.button("Process Document", key="upload_btn"):
                with st.spinner("Processing document..."):
                    result = upload_document(uploaded_file)
                    
                    if "error" in result:
                        st.error(f"Error: {result['error']}")
                    else:
                        st.success(
                            f"✅ Processed: {result['filename']}\n\n"
                            f"Chunks created: {result['chunks']}"
                        )
        
        st.divider()
        
        # Temperature control
        st.subheader("🎛️ Generation Settings")
        temperature = st.slider(
            "Temperature",
            min_value=0.0,
            max_value=2.0,
            value=0.7,
            step=0.1,
            help="Higher values make output more creative, lower values more focused"
        )
        
        st.session_state.temperature = temperature
        
        st.divider()
        
        # Database stats
        st.subheader("📊 Knowledge Base")
        if st.button("Refresh Stats", key="stats_btn"):
            stats = get_stats()
            if stats:
                st.metric("Total Documents", stats.get("total_vectors", 0))
                st.metric("Dimension", stats.get("dimension", 0))
        
        st.divider()
        
        # Clear chat
        if st.button("🗑️ Clear Chat", key="clear_chat"):
            st.session_state.messages = []
            st.rerun()


def render_chat():
    """Render chat interface."""
    st.title(f"{settings.ui.page_icon} {settings.ui.title}")
    st.markdown(f"*{settings.ui.subtitle}*")
    
    # Display chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            
            # Show sources for assistant messages
            if message["role"] == "assistant" and "sources" in message:
                with st.expander("📚 Sources"):
                    for i, source in enumerate(message["sources"], 1):
                        st.markdown(
                            f"**Source {i}** (Relevance: {source['score']:.2f})\n\n"
                            f"{source['text'][:200]}..."
                        )
    
    # Chat input
    if prompt := st.chat_input("Ask me anything..."):
        # Check API health first
        if not st.session_state.api_healthy:
            st.error("⚠️ API is not available. Please check the connection.")
            return
        
        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Get response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                response = query_api(
                    prompt,
                    temperature=st.session_state.get("temperature", 0.7)
                )
                
                if "error" in response:
                    error_msg = f"⚠️ Error: {response['error']}"
                    st.error(error_msg)
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": error_msg
                    })
                else:
                    answer = response["answer"]
                    st.markdown(answer)
                    
                    # Show sources
                    if response.get("sources"):
                        with st.expander("📚 Sources"):
                            for i, source in enumerate(response["sources"], 1):
                                st.markdown(
                                    f"**Source {i}** (Relevance: {source['score']:.2f})\n\n"
                                    f"{source['text'][:200]}..."
                                )
                    
                    # Add to message history
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": response.get("sources", [])
                    })


def main():
    """Main Streamlit app."""
    # Page config
    st.set_page_config(
        page_title=settings.ui.title,
        page_icon=settings.ui.page_icon,
        layout=settings.ui.layout,
        initial_sidebar_state="expanded"
    )
    
    # Initialize
    initialize_session_state()
    
    # Check API health on startup
    if not st.session_state.get("health_checked", False):
        st.session_state.api_healthy = check_api_health()
        st.session_state.health_checked = True
    
    # Render UI
    render_sidebar()
    render_chat()
    
    # Footer
    st.markdown("---")
    st.markdown(
        "<div style='text-align: center; color: gray;'>"
        "Enterprise Jarvis v1.0 | Built with ❤️ for Production"
        "</div>",
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    main()
