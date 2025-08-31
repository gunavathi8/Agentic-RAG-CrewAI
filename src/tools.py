from crewai.tools import BaseTool
from langchain_openai import OpenAIEmbeddings
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams, PointStruct
from pypdf import PdfReader
import requests
from bs4 import BeautifulSoup
import os
import uuid
from dotenv import load_dotenv
from pydantic import BaseModel, Field

# ---------- Schemas ----------
class DocumentInput(BaseModel):
    input_data: str = Field(..., description="Path to a PDF file or a web URL (http/https)")

class VectorSearchInput(BaseModel):
    query: str = Field(..., description="The search query to find relevant content in the vector database")

class WebScraperInput(BaseModel):
    url: str = Field(..., description="Web URL to scrape and store")

# ---------- Helpers ----------
def _chunk_text(text: str, chunk_size=1000, overlap=200):
    chunks = []
    start = 0
    n = len(text)
    while start < n:
        end  = min(start + chunk_size, n)
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return [c for c in chunks if c.strip()]


# ---------- Base Qdrant mixin ----------
class _QdrantMixin:
    def _init_qdrant(self):
        load_dotenv()
        self._client = QdrantClient(
            url=os.getenv("QDRANT_CLUSTER_URL"),
            api_key=os.getenv("QDRANT_API_KEY")
        )
        self._collection_name = "document_data"
        # Create collection if it is absent
        try:
            self._client.get_collection(self._collection_name)
        except:
            self._client.create_collection(
                collection_name=self._collection_name,
                vectors_config=VectorParams(size=1536, distance=Distance.COSINE)
            )
        self._embeddings = OpenAIEmbeddings(
            model="text-embedding-3-small",
            api_key=os.getenv("OPENAI_API_KEY")
        )


# ---------- Tools ----------
class DocumentProcessorTool(BaseTool):
    name: str = "DocumentProcessorTool"
    description: str = "Extracts text from a PDF file or web URL and stores it in a Qdrant Cloud vector database."
    args_schema: type = DocumentInput

    def __init__(self):
        super().__init__()
        self._init_qdrant()

    def _run(self, input_data: str) -> str:
        # Decide PDF vs URL
        is_pdf = input_data.lower().endswith(".pdf") and os.path.exists(input_data)
        text = ""
        source_meta = {"source": input_data}

        if is_pdf:
            try:
                with open(input_data, "rb") as f:
                    reader = PdfReader(f)
                    for i, page in enumerate(reader.pages):
                        page_text = page.extract_text() or ""
                        if page_text.strip():
                            text += f"\n[PAGE {i+1}]\n{page_text}"
            except Exception as e:
                return f"Error processing PDF: {e}"
        else:
            try:
                if not input_data.startswith("http"):
                    return "Error: Provide a valid PDF path or an http(s) URL."
                resp = requests.get(input_data, timeout=15)
                resp.raise_for_status()
                soup = BeautifulSoup(resp.content, "html.parser")
                # remove script/style
                for tag in soup(["script", "style", "noscript"]):
                    tag.decompose()
                text = soup.get_text(separator=" ", strip=True)
                source_meta["url"] = input_data
            except Exception as e:
                return f"Error scraping web URL: {e}"

        if not text.strip():
            return "No text extracted."

        chunks = _chunk_text(text, chunk_size=1000, overlap=100)
        vectors = self._embeddings.embed_documents(chunks)

        points = []
        for chunk, vec in zip(chunks, vectors):
            points.append(
                PointStruct(
                    id=str(uuid.uuid4()),
                    vector=vec,
                    payload={**source_meta, "text": chunk}
                )
            )
        self._client.upsert(collection_name=self._collection_name, points=points)
        return f"Stored {len(points)} chunks into Qdrant."

    #    load_dotenv()
    #    self._client = QdrantClient(
    #        url=os.getenv("QDRANT_CLUSTER_URL"),
    #        api_key=os.getenv("QDRANT_API_KEY")
    #    )
    #    self._collection_name = "document_data"
    #    # Create collection if it doesn't exist (only once)
    #    self._initialize_collection()
    #    self._embeddings = OpenAIEmbeddings()


    # def _initialize_collection(self):
    #     try:
    #         self._client.get_collection(self._collection_name)
    #     except:
    #         self._client.create_collection(
    #             collection_name=self._collection_name,
    #             vectors_config=VectorParams(size=1536, distance=Distance.COSINE)
    #         )   

    # def _run(self, input_data: str) -> str:
    #     if input_data.endswith('.pdf'):
    #         try:
    #             with open(input_data, 'rb') as file:
    #                 reader = PdfReader(file)
    #                 text = ""
    #                 for page in reader.pages:
    #                     text += page.extract_text() + "\n"
    #         except Exception as e:
    #             return f"Error processing PDF: {str(e)}"
    #     else:
    #         try:
    #             response = requests.get(input_data)
    #             soup = BeautifulSoup(response.content, 'html.parser')
    #             text = soup.get_text(separator=' ', strip=True)
    #         except Exception as e:
    #             return f"Error scraping web URL: {str(e)}"
        
    #     # Split the text into chunks and generate embeddings
    #     chunks = [text[i:i+1000] for i in range(0, len(text), 1000)]
    #     embeddings = self._embeddings.embed_documents(chunks)

    #     # Store in Qdrant Vector Store
    #     points = [
    #         PointStruct(
    #             id=str(uuid.uuid4()),
    #             vector=embedding,
    #             payload={"text": chunk}
    #         )
    #         for chunk, embedding in zip(chunks, embeddings)
    #     ]
    #     self._client.upsert(
    #         collection_name=self._collection_name,
    #         points=points
    #     )
    #     return "PDF content processed and stored in Qdrant vector store."
    
class WebScraperTool(BaseTool, _QdrantMixin):
    name: str = "WebScraperTool"
    description: str = "Scrapes text from a web URL and stores it in Qdrant."
    args_schema: type = WebScraperInput

    def __init__(self):
        super().__init__()
        self._init_qdrant()

    def _run(self, url: str) -> str:
        try:
            resp = requests.get(url, timeout=15)
            resp.raise_for_status()
            soup = BeautifulSoup(resp.content, "html.parser")
            for tag in soup(["script", "style", "noscript"]):
                tag.decompose()
            text = soup.get_text(separator=" ", strip=True)
            if not text.strip():
                return "No text extracted from URL."
            chunks = _chunk_text(text, chunk_size=1000, overlap=100)
            vectors = self._embeddings.embed_documents(chunks)
            points = [
                PointStruct(id=str(uuid.uuid4()), vector=v, payload={"url": url, "text": c})
                for c, v in zip(chunks, vectors)
            ]
            self._client.upsert(collection_name=self._collection_name, points=points)
            return f"Stored {len(points)} chunks from URL."
        except Exception as e:
            return f"Error scraping web URL: {e}"

class VectorSearchTool(BaseTool, _QdrantMixin):
    name: str = "VectorSearchTool"
    description: str = "Semantic search on Qdrant over ingested document/web content."
    args_schema: type = VectorSearchInput

    def __init__(self):
        super().__init__()
        self._init_qdrant()

    def _run(self, query: str) -> str:
        if not query or not query.strip():
            return ""
        qvec = self._embeddings.embed_query(query)
        hits = self._client.search(
            collection_name=self._collection_name,
            query_vector=qvec,
            limit=5
        )
        # Return joined snippets with light formatting
        snippets = []
        for h in hits:
            payload = h.payload or {}
            t = payload.get("text", "")
            origin = payload.get("url") or payload.get("source") or "unknown"
            snippets.append(f"[From: {origin}]\n{t}")
        return "\n\n---\n\n".join(snippets)

    
       
       