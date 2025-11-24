import os
from haystack import Pipeline, Document, component
from haystack.document_stores.in_memory import InMemoryDocumentStore
from haystack.components.converters import PyPDFToDocument
from haystack.components.preprocessors import DocumentCleaner, DocumentSplitter
from haystack.components.writers import DocumentWriter
from haystack.components.retrievers.in_memory import InMemoryEmbeddingRetriever
from haystack.components.builders import PromptBuilder
from haystack.dataclasses import ChatMessage
from haystack.utils import Secret

# Google GenAI Integration Imports
from haystack_integrations.components.embedders.google_genai import GoogleGenAIDocumentEmbedder, GoogleGenAITextEmbedder
from haystack_integrations.components.generators.google_genai import GoogleGenAIChatGenerator
# Serpex Integration Import
from haystack_integrations.components.websearch.serpex import SerpexWebSearch

# Environment Variables for API Keys
from dotenv import load_dotenv
from pydantic_settings import BaseSettings

load_dotenv("./.env", override=True)

class APIConfig(BaseSettings):

    GEMINI_API_KEY: str
    GEMINI_MODEL_NAME: str
    GEMINI_EMBEDDING_MODEL_NAME: str

    SERPEX_API_KEY: str

config = APIConfig()

# Helper component to convert prompt string to ChatMessage
@component
class PromptToChatMessage:
    """Converts a string prompt to ChatMessage format for GoogleGenAIChatGenerator."""
    @component.output_types(messages=list[ChatMessage])
    def run(self, prompt: str):
        return {"messages": [ChatMessage.from_user(prompt)]}

@component
class ChatMessageToString:
    """Extracts text content from ChatMessage replies."""
    @component.output_types(query=str)
    def run(self, replies: list[ChatMessage]):
        print("========================================================")
        print(replies[0].text.strip())
        print("========================================================")
        return {"query": replies[0].text.strip()}

# --- 1. Initialize Document Store ---
document_store = InMemoryDocumentStore()

# --- 2. Create Indexing Pipeline (For Local PDFs) ---
indexing_pipeline = Pipeline()
indexing_pipeline.add_component("converter", PyPDFToDocument())
indexing_pipeline.add_component("cleaner", DocumentCleaner())
indexing_pipeline.add_component("splitter", DocumentSplitter(split_by="sentence", split_length=5))
indexing_pipeline.add_component("embedder", GoogleGenAIDocumentEmbedder(
    model=config.GEMINI_EMBEDDING_MODEL_NAME,
    api_key=Secret.from_token(config.GEMINI_API_KEY)
))
indexing_pipeline.add_component("writer", DocumentWriter(document_store=document_store))

indexing_pipeline.connect("converter", "cleaner")
indexing_pipeline.connect("cleaner", "splitter")
indexing_pipeline.connect("splitter", "embedder")
indexing_pipeline.connect("embedder", "writer")

# --- Simulation: Run Indexing on a dummy "Our Product" Document ---
dummy_internal_data = Document(content="""
    Internal Product: MyCRM
    Pricing: MyCRM costs $25 per user/month for the Starter plan and $45 for the Pro plan.
    Features: Unlimited contacts, email marketing integration, and 24/7 support included in all plans.
    Target Audience: Small to medium businesses.
""")

# Manually embedding and writing
doc_embedder = GoogleGenAIDocumentEmbedder(model=config.GEMINI_EMBEDDING_MODEL_NAME, api_key=Secret.from_token(config.GEMINI_API_KEY))
docs_with_embeddings = doc_embedder.run(documents=[dummy_internal_data])["documents"]
document_store.write_documents(docs_with_embeddings)
print(f"✅ Local internal product data indexed using {config.GEMINI_EMBEDDING_MODEL_NAME}.")

# --- 3. Create Hybrid RAG Pipeline (Web + Local) ---

template = """
You are a Competitor Analysis AI.
Answer the user's question by comparing our internal product data with the external competitor data found on the web.

--- INTERNAL PRODUCT KNOWLEDGE ---
{% for doc in local_docs %}
    {{ doc.content }}
{% endfor %}

--- LIVE COMPETITOR WEB SEARCH DATA ---
{% for doc in web_docs %}
    {{ doc.content }}
{% endfor %}

---
Question: {{ query }}
Detailed Analysis:
"""

tplt = """
You are Google Search Query Generator.
Given the user's query, generate an effective search query to find relevant competitor information on the web.
User Query: {{ query }}
Search Query:
"""

rag_pipeline = Pipeline()

# Component A: Local Retrieval Branch (Google GenAI Embedder)
rag_pipeline.add_component("text_embedder", GoogleGenAITextEmbedder(
    model=config.GEMINI_EMBEDDING_MODEL_NAME,
    api_key=Secret.from_token(config.GEMINI_API_KEY)
))
rag_pipeline.add_component("local_retriever", InMemoryEmbeddingRetriever(document_store=document_store, top_k=3))

rag_pipeline.add_component("query_prompt_builder", PromptBuilder(template=tplt))
rag_pipeline.add_component("query_message_converter", PromptToChatMessage())
rag_pipeline.add_component("query_generator", GoogleGenAIChatGenerator(
    model=config.GEMINI_MODEL_NAME,
    api_key=Secret.from_token(config.GEMINI_API_KEY)
))
rag_pipeline.add_component("query_extractor", ChatMessageToString())

# Component B: Web Retrieval Branch (Serpex)
rag_pipeline.add_component("web_search", SerpexWebSearch(
    api_key=Secret.from_token(config.SERPEX_API_KEY),
    engine="google" # Serpex supports 'google', 'bing', 'duckduckgo', etc.
))

# Component C: Generation (Google GenAI Generator)
rag_pipeline.add_component("prompt_builder", PromptBuilder(template=template))
rag_pipeline.add_component("message_converter", PromptToChatMessage())
rag_pipeline.add_component("llm", GoogleGenAIChatGenerator(
    model=config.GEMINI_MODEL_NAME,
    api_key=Secret.from_token(config.GEMINI_API_KEY)
))

# Connect query generation pipeline
rag_pipeline.connect("query_prompt_builder.prompt", "query_message_converter.prompt")
rag_pipeline.connect("query_message_converter.messages", "query_generator.messages")
rag_pipeline.connect("query_generator.replies", "query_extractor.replies")
rag_pipeline.connect("query_extractor.query", "web_search.query")

# Wiring
rag_pipeline.connect("text_embedder.embedding", "local_retriever.query_embedding")
rag_pipeline.connect("local_retriever", "prompt_builder.local_docs")
rag_pipeline.connect("web_search.documents", "prompt_builder.web_docs")
rag_pipeline.connect("prompt_builder.prompt", "message_converter.prompt")
rag_pipeline.connect("message_converter.messages", "llm.messages")

# --- 4. Run the Agent ---
def analyze_competitor(user_query):
    print(f"\n🔎 Analyzing: {user_query}...")
    
    result = rag_pipeline.run({
        "text_embedder": {"text": user_query},
        "local_retriever": {},
        "query_prompt_builder": {"query": user_query},
        "prompt_builder": {"query": user_query}
    })
    
    print(f"\n🤖 Analysis Result (via Serpex + Google {config.GEMINI_MODEL_NAME}):\n")
    print(result["llm"]["replies"][0].text)

if __name__ == "__main__":
    # Example: Compare prices against Zoho
    analyze_competitor("How does our MyCRM pricing compare with Zoho CRM for 50 seats?")