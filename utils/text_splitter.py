from typing import List
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from utils.helpers import logger

class DocumentSplitter:
    """
    Splits LangChain Document objects into smaller chunks using RecursiveCharacterTextSplitter.
    """
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            add_start_index=True
        )

    def split_documents(self, documents: List[Document]) -> List[Document]:
        """
        Splits a list of documents into chunks.
        """
        if not documents:
            logger.warning("Empty document list passed for splitting.")
            return []
        
        logger.info(f"Chunking {len(documents)} document(s) with chunk_size={self.chunk_size}, overlap={self.chunk_overlap}.")
        try:
            chunks = self.splitter.split_documents(documents)
            logger.info(f"Documents Chunked Successfully. Created {len(chunks)} chunks.")
            return chunks
        except Exception as e:
            logger.error(f"Failed to split documents: {str(e)}")
            raise e
