from typing import List, Dict, Any
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.documents import Document
from utils.helpers import logger

PROMPT_TEMPLATE = """You are a helpful AI assistant.

Answer only using the provided context.

If the answer is not found in the context, say:
"I could not find this information in the uploaded documents."

Context:
{context}

Question:
{question}

Answer:"""

class RAGChainManager:
    """
    Manages prompt generation and Gemini LLM interactions for the RAG workflow.
    """
    def __init__(self, api_key: str):
        if not api_key:
            raise ValueError("Google Gemini API Key is required to initialize the RAG chain.")
        self.api_key = api_key
        # We use temperature=0.0 to prevent hallucinations and enforce grounding
        self.llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            google_api_key=api_key.strip(),
            temperature=0.0
        )
        self.prompt = PromptTemplate.from_template(PROMPT_TEMPLATE)

    def generate_answer(self, question: str, retrieved_docs: List[Document]) -> Dict[str, Any]:
        """
        Formulates the context, prompts the LLM, and retrieves the response and source attributions.
        """
        # If no documents are retrieved, return the default not-found answer immediately
        if not retrieved_docs:
            logger.warning("No context documents retrieved for the prompt.")
            return {
                "answer": "I could not find this information in the uploaded documents.",
                "sources": []
            }

        # Construct the context block and extract citation details
        context_parts = []
        sources = []
        seen_citations = set()

        for doc in retrieved_docs:
            source_name = doc.metadata.get("source", "Unknown Document")
            content = doc.page_content.strip()
            
            # Format documentation snippet for prompt context
            context_parts.append(f"[Source: {source_name}]\n{content}")
            
            # Record citation info (deduplicating by source content to keep it clean)
            citation_key = (source_name, content[:100])
            if citation_key not in seen_citations:
                seen_citations.add(citation_key)
                sources.append({
                    "source": source_name,
                    "content": content
                })

        context_str = "\n\n---\n\n".join(context_parts)
        
        # Format the system/user instruction prompt
        formatted_prompt = self.prompt.format(context=context_str, question=question)
        
        logger.info("Invoking Gemini 2.5 Flash model for answer generation.")
        try:
            response = self.llm.invoke(formatted_prompt)
            answer = response.content.strip()
            logger.info("Successfully generated response from LLM.")
            return {
                "answer": answer,
                "sources": sources
            }
        except Exception as e:
            logger.error(f"Error during Gemini LLM invocation: {str(e)}")
            raise e
