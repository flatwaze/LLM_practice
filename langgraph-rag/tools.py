from langchain_core.documents import Document
from lang_retriever import HybridRetriever, RetrievalMode

class Tools:
    def __init__(self, retriever: HybridRetriever, documents: list[Document],
                 mode: str = "dense"):
        self.retriever = retriever
        self.mode = RetrievalMode(mode)
        self.docs = {
            doc.metadata["document_id"]: doc
            for doc in documents
        }

    def search_docs(self, q: str, top_k: int = 3) -> str:
        """Search for relevant chunks among all avaliable documents."""
        
        if self.mode == RetrievalMode.DENSE:
            chunks = self.retriever.dense_top_k(q, k=top_k)
        elif self.mode == RetrievalMode.BM25:
            chunks = self.retriever.bm25_top_k(q, k=top_k)
        else:
            chunks = self.retriever.hybrid_top_k(q, k=top_k)
        
        res = []
        for chunk in chunks:
            res.append(
                f"[{chunk.metadata['document_id']}:{chunk.metadata['chunk_id']}]\n"
                f"Document ID: {chunk.metadata['document_id']}\n"
                f"Source: {chunk.metadata['source']}\n"
                f"Content: {chunk.page_content}"
            )

        return '\n\n'.join(res)

    def get_document(self, document_id: str) -> str:
        """Retrieve a complete document by its document ID."""

        document = self.docs.get(document_id)

        if document is None:
            return f"Invalid document ID: {document_id}."

        return (
            f"Document ID: {document_id}\n"
            f"Source: {document.metadata['source']}\n"
            f"Content: {document.page_content}"
        )

    
