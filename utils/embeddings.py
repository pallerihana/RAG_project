from langchain_google_genai import GoogleGenerativeAIEmbeddings
from utils.helpers import logger

class EmbeddingManager:
    """
    Manages generation of text embeddings using Google Generative AI embeddings.
    """
    @staticmethod
    def get_embeddings(api_key: str) -> GoogleGenerativeAIEmbeddings:
        """
        Returns a configured GoogleGenerativeAIEmbeddings instance using models/gemini-embedding-001.
        """
        logger.info("Initializing Google Generative AI Embeddings (models/gemini-embedding-001).")
        if not api_key:
            raise ValueError("Google Gemini API Key is required to initialize embeddings.")
        try:
            embeddings = GoogleGenerativeAIEmbeddings(
                model="models/gemini-embedding-001",
                google_api_key=api_key.strip()
            )
            return embeddings
        except Exception as e:
            logger.error(f"Failed to initialize Google Generative AI Embeddings: {str(e)}")
            raise e
