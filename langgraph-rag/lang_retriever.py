from enum import Enum

from langchain_core.documents import Document
from langchain_core.vectorstores import (
    InMemoryVectorStore,
    VectorStoreRetriever,
)
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi

class BM25:
    def __init__(self, chunks: list[Document]):
        self.chunks = chunks
        tokenized_chunks = [
            chunk.page_content.lower().split()
            for chunk in chunks
            ] 
        self.bm25 = BM25Okapi(tokenized_chunks)


    def get_top_k(self, q, k: int = 5):
        tokenized_query = q.lower().split()
        top = self.bm25.get_top_n(
            tokenized_query,
            self.chunks,
            n=k
        )

        return top

class RetrievalMode(str, Enum):
    DENSE = "dense"
    BM25 = "bm25"
    HYBRID = "hybrid"


class HybridRetriever:
    def __init__(self, dense_retriever: VectorStoreRetriever,
                 bm25_retriever: BM25,
                 mode: RetrievalMode = RetrievalMode.DENSE):
        self.dense_retriever = dense_retriever
        self.bm25_retriever = bm25_retriever
        self.mode = RetrievalMode(mode)

    def dense_top_k(self, q: str, k: int = 5) -> list[Document]:
        return self.dense_retriever.vectorstore.similarity_search(q, k=k)

    def bm25_top_k(self, q: str, k: int = 5) -> list[Document]:
        return self.bm25_retriever.get_top_k(q, k)

    def hybrid_top_k(self, q: str, k: int = 3) -> list[Document]:
        dense_top = self.dense_top_k(q, 10)
        bm25_top = self.bm25_top_k(q, 10)
        return self.rrf(dense_top, bm25_top)[:k]

    def rrf(
        self, dense_top: list[Document], bm25_top: list[Document]
    ) -> list[Document]:
        rrf = {}
        chunks_by_key = {}

        seen = set()
        for i, chunk in enumerate(dense_top):
            key = (chunk.metadata["document_id"], chunk.metadata["chunk_id"])
            if key in seen:
                continue
            seen.add(key)

            rrf[key] = rrf.get(key, 0) + 1 / (60 + (i + 1))
            chunks_by_key[key] = chunk

        seen = set()
        for i, chunk in enumerate(bm25_top):
            key = (chunk.metadata["document_id"], chunk.metadata["chunk_id"])
            if key in seen:
                continue
            seen.add(key)

            rrf[key] = rrf.get(key, 0) + 1 / (60 + (i + 1))
            if key not in chunks_by_key:
                chunks_by_key[key] = chunk

        rrf_items = list(rrf.items())
        # Higher score first; equal scores are ordered by chunk key.
        rrf_items.sort(key=lambda x: (-x[1], x[0]))

        rrf_ids = [key for key, score in rrf_items]
        rrf_chunks = [chunks_by_key[key] for key in rrf_ids]
        return rrf_chunks
        

    def search(self, q: str, k: int = 3) -> list[Document]:
        if self.mode == RetrievalMode.DENSE:
            return self.dense_top_k(q, k)
        
        if self.mode == RetrievalMode.BM25:
            return self.bm25_top_k(q, k)
        
        return self.hybrid_top_k(q, k)



def build_retriever(docs: list[Document], 
                    model_name: str,
                    chunk_size: int = 200,
                    overlap: int = 30,
                    k: int = 5,
                    mode: RetrievalMode = RetrievalMode.DENSE) -> HybridRetriever:

    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size,
                                               chunk_overlap=overlap, 
                                               add_start_index=True
                                            )
    chunks = []
    for doc in docs:
        document_chunks = splitter.split_documents([doc])
        for chunk_id, chunk in enumerate(document_chunks):
            chunk.metadata["chunk_id"] = chunk_id
        chunks.extend(document_chunks)

    embeddings = HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

    d_retriever = InMemoryVectorStore(
        embedding=embeddings
        )

    d_retriever.add_documents(chunks)

    d_retriever = d_retriever.as_retriever(search_type='similarity', 
                                       search_kwargs={'k' : k}
                                    )

    bm25_retriever = BM25(chunks)

    return HybridRetriever(d_retriever, bm25_retriever, mode=mode)
