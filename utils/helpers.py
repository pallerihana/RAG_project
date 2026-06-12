import logging
import os
import shutil
import google.generativeai as genai

def setup_logging() -> logging.Logger:
    """
    Configures application-wide logging.
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[
            logging.StreamHandler()
        ]
    )
    return logging.getLogger("RAG_Application")

logger = setup_logging()

def validate_api_key(api_key: str) -> bool:
    """
    Validates Google Gemini API Key by calling list_models on the Google Generative AI client.
    Returns True if valid, False otherwise.
    """
    if not api_key or not isinstance(api_key, str) or not api_key.strip():
        logger.warning("Empty or invalid type API key provided.")
        return False
    try:
        # Re-configure the API key for the general sdk
        genai.configure(api_key=api_key.strip())
        os.environ["GOOGLE_API_KEY"] = api_key.strip()
        os.environ["GEMINI_API_KEY"] = api_key.strip()
        # Attempt to make a simple request to list models to verify API key
        # If the key is invalid, this will raise a Google API error
        _ = genai.list_models()
        logger.info("API Key validated successfully.")
        return True
    except Exception as e:
        logger.error(f"API Key validation failed: {str(e)}")
        return False

def clean_directory(dir_path: str) -> None:
    """
    Helper to clean and recreate a directory safely.
    """
    try:
        if os.path.exists(dir_path):
            shutil.rmtree(dir_path)
        os.makedirs(dir_path, exist_ok=True)
        logger.info(f"Cleaned directory: {dir_path}")
    except Exception as e:
        logger.error(f"Failed to clean directory {dir_path}: {str(e)}")
        raise e
