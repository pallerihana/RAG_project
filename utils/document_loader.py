import os
from typing import List
import docx
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader
from utils.helpers import logger

class DocumentLoader:
    """
    Loads and parses uploaded documents (PDF, DOCX, TXT) into LangChain Document objects.
    """
    @staticmethod
    def load_file(file_path: str) -> List[Document]:
        """
        Load a single file by its extension.
        """
        if not os.path.exists(file_path):
            logger.error(f"File not found during loading: {file_path}")
            raise FileNotFoundError(f"File not found: {file_path}")

        filename = os.path.basename(file_path)
        _, ext = os.path.splitext(filename)
        ext = ext.lower()

        logger.info(f"Extracting text from: {filename} ({ext})")

        try:
            if ext == ".pdf":
                loader = PyPDFLoader(file_path)
                docs = loader.load()
                # Clean or overwrite metadata sources to simple filenames for UI readability
                for doc in docs:
                    doc.metadata["source"] = filename
                logger.info(f"Successfully loaded PDF {filename} with {len(docs)} pages.")
                return docs

            elif ext == ".docx":
                doc = docx.Document(file_path)
                # Extract paragraph texts
                paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
                # Extract table texts if any
                table_texts = []
                for table in doc.tables:
                    for row in table.rows:
                        row_text = " | ".join([cell.text.strip() for cell in row.cells if cell.text.strip()])
                        if row_text:
                            table_texts.append(row_text)
                
                # Combine paragraph text and table text
                full_text = "\n\n".join(paragraphs + table_texts)
                logger.info(f"Successfully loaded DOCX {filename} with {len(full_text)} characters.")
                return [Document(page_content=full_text, metadata={"source": filename})]

            elif ext == ".txt":
                # Try reading as UTF-8, ignore errors
                with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()
                logger.info(f"Successfully loaded TXT {filename} with {len(content)} characters.")
                return [Document(page_content=content, metadata={"source": filename})]

            else:
                raise ValueError(f"Unsupported file format: {ext}")

        except Exception as e:
            logger.error(f"Error extracting text from {filename}: {str(e)}")
            raise e

    @classmethod
    def load_multiple_files(cls, file_paths: List[str]) -> List[Document]:
        """
        Load a list of files and combine their document list.
        """
        combined_documents = []
        for path in file_paths:
            try:
                docs = cls.load_file(path)
                combined_documents.extend(docs)
            except Exception as e:
                logger.error(f"Error loading {path}, skipping: {str(e)}")
                raise e
        return combined_documents
