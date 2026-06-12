import os
from typing import List
from langchain_core.documents import Document
from langchain_chroma import Chroma
from utils.helpers import logger, clean_directory

class VectorStoreManager:
    """
    Manages vector storage operations using ChromaDB.
    """
    def __init__(self, persist_directory: str = "vector_db", collection_name: str = "smart_rag_collection"):
        self.persist_directory = persist_directory
        self.collection_name = collection_name

    def get_vector_store(self, embeddings) -> Chroma:
        """
        Retrieves or initializes the Chroma vector store.
        """
        try:
            # Create the directory path if it doesn't exist yet
            os.makedirs(self.persist_directory, exist_ok=True)
            db = Chroma(
                collection_name=self.collection_name,
                embedding_function=embeddings,
                persist_directory=self.persist_directory
            )
            return db
        except Exception as e:
            logger.error(f"Failed to load Chroma database: {str(e)}")
            raise e

    def add_documents(self, chunks: List[Document], embeddings) -> None:
        """
        Adds chunks to Chroma vector database.
        """
        if not chunks:
            logger.warning("No document chunks to store.")
            return

        logger.info(f"Adding {len(chunks)} chunks to vector database at '{self.persist_directory}'.")
        try:
            db = self.get_vector_store(embeddings)
            db.add_documents(chunks)
            logger.info("Successfully added chunks to vector store.")
        except Exception as e:
            logger.error(f"Failed to add documents to vector store: {str(e)}")
            raise e

    def retrieve_relevant_chunks(self, query: str, embeddings, k: int = 5) -> List[Document]:
        """
        Performs similarity search to retrieve the top k relevant chunks.
        """
        logger.info(f"Searching for relevant chunks for query: '{query}' (k={k})")
        try:
            db = self.get_vector_store(embeddings)
            results = db.similarity_search(query, k=k)
            logger.info(f"Retrieved {len(results)} chunks from ChromaDB.")
            return results
        except Exception as e:
            logger.error(f"Failed to retrieve chunks from ChromaDB: {str(e)}")
            raise e

    def clear_database(self) -> None:
        """
        Clears the persistent Chroma directory to remove stored vectors.
        """
        logger.info(f"Wiping persistent Chroma directory: {self.persist_directory}")
        try:
            # We recreate the directory to make sure it's fresh
            clean_directory(self.persist_directory)
            logger.info("Chroma vector database cleared successfully.")
        except Exception as e:
            logger.error(f"Failed to wipe Chroma database directory: {str(e)}")
            raise e
