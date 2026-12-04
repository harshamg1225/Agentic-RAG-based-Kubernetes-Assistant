import logfire
from typing import List
from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunk_text(text: str, chunk_size: int = 1500) -> List[str]:
    """
    split text into chunks using RecursivecharcterTextsplitter.
    uses charcter-based chunk sizing with paragraph-aware splitting
    """
    with logfire.span("Text chunking", text_length=len(text)):
        if not text.strip():
            return []

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size, chunk_overlap=200, separators=["\n\n", "\n", " ", ""]
        )

        chunks = splitter.split_text(text)

        valid_chunk = [chunk for chunk in chunks if chunk]

        logfire.info(
            f"Generated {len(valid_chunk)} chunks",
            chunk_size=chunk_size,
            chunk_overlap=200,
        )
        return valid_chunk
