import os
import sys
import uuid
import json
import logfire
import re


from qdrant_client import QdrantClient
from qdrant_client.http import models

from app.config import settings
from app.services.retrieval.embeddings import embed_texts
from app.ingestion.loaders.html_loader import parse_html
from app.ingestion.loaders.office_loader import parse_office
from app.ingestion.loaders.pdf_loaders import parse_pdf
from app.ingestion.loaders.text_loader import parse_text
from app.ingestion.chunking.splitter import chunk_text
from app.services.retrieval.embeddings import get_embedding_dim

logfire.configure(service_name="Enterprise-ingestion-service", send_to_logfire=True)

# local folder where parsed + chunked josn metadata is saved (replace GCS processed buket)
PROCESSED_DATA_DIR = "processed_data"

# Initialize Qdrant client
qdrant_client = QdrantClient(url=settings.QDRANT_URL, api_key=settings.QDRANT_API_KEY)


def saved_processed_locally(data: dict, source_type: str, filename: str) -> str:
    """save parsed chunk metdata as json in processed_data/<source_type>/."""
    folder = os.path.join(PROCESSED_DATA_DIR, source_type)
    os.makedirs(folder, exist_ok=True)
    dest = os.path.join(folder, f"{filename}.json")
    with open(dest, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return dest


def process_file(file_path: str, filename: str, source_type: str):
    """Parse -> chunk -> save -> embed -> index."""

    with logfire.span("Processing File", file=filename, source=source_type):
        try:
            print(f"\n{'=' * 50}")
            print(f"PROCESSING: {filename}")

            # 1. Extract text
            ext = os.path.splitext(filename)[1].lower()

            print("Extension:", ext)

            if ext == ".pdf":
                full_text = parse_pdf(file_path)

            elif ext in (".html", ".htm"):
                full_text = parse_html(file_path)

            elif ext == ".txt":
                full_text = parse_text(file_path)

            elif ext in (".docx", ".pptx"):
                full_text = parse_office(file_path)

            else:
                print("Unsupported file:", filename)
                return

            print("Extracted characters:", len(full_text or ""))

            if not full_text or not full_text.strip():
                print("No text extracted. Skipping.")
                return

            # 2. Chunk text
            chunks = chunk_text(full_text)

            print("Generated chunks:", len(chunks))

            if not chunks:
                print("No chunks generated.")
                return

            # 3. Save processed data
            processed_data = {
                "filename": filename,
                "source_type": source_type,
                "chunks": chunks,
            }

            local_path = saved_processed_locally(processed_data, source_type, filename)

            print("Saved locally:", local_path)

            # 4. Generate embeddings
            embeddings = embed_texts(chunks)

            print("Generated embeddings:", len(embeddings))

            if embeddings:
                print("Embedding dimension:", len(embeddings[0]))

            if len(embeddings) != len(chunks):
                raise ValueError(
                    f"Chunk/embedding mismatch: "
                    f"{len(chunks)} chunks, {len(embeddings)} embeddings"
                )

            # 5. Create Qdrant points
            points = [
                models.PointStruct(
                    id=str(uuid.uuid4()),
                    vector=vector,
                    payload={
                        "text": chunk,
                        "source": filename,
                        "source_type": source_type,
                    },
                )
                for chunk, vector in zip(chunks, embeddings)
            ]

            print("Points prepared:", len(points))

            # 6. Upsert into Qdrant
            response = qdrant_client.upsert(
                collection_name=settings.QDRANT_COLLECTION,
                points=points,
                wait=True,
            )

            print("Qdrant response:", response)

            print(f"SUCCESS: {filename} indexed!")

        except Exception as e:
            print(f"ERROR processing {filename}: {e}")
            logfire.exception(f"Failed to process {filename}")
            raise


def process_directory(dir_path: str, source_type: str):
    """Process every file in a directory."""

    print(f"\nScanning directory: {os.path.abspath(dir_path)}")

    with logfire.span("Scanning Directory", path=dir_path, source=source_type):
        files = [
            f for f in os.listdir(dir_path) if os.path.isfile(os.path.join(dir_path, f))
        ]

        print("Total files discovered:", len(files))

        for filename in files:
            file_path = os.path.join(dir_path, filename)

            process_file(file_path, filename, source_type)

    print("Directory processing completed.")


def run_univetsal_ingestion(
    base_dir: str, explicit_source_type: str = None, wipe: bool = False
):
    """
    Scan base_dir, map sub-folders to source types,
    and ingest all supported documents.

    Pass wipe=True to delete and recreate the Qdrant collection.
    """

    with logfire.span("Universal Ingestion Started", base_directory=base_dir):
        # 1. Validate directory
        print("\n[DEBUG] Starting ingestion")
        print("[DEBUG] Base directory:", os.path.abspath(base_dir))

        if not os.path.isdir(base_dir):
            raise FileNotFoundError(f"Directory does not exist: {base_dir}")

        # 2. Wipe collection if requested
        if wipe:
            with logfire.span("Wiping collection"):
                if qdrant_client.collection_exists(settings.QDRANT_COLLECTION):
                    qdrant_client.delete_collection(settings.QDRANT_COLLECTION)

                    logfire.info(f"Collection '{settings.QDRANT_COLLECTION}' deleted")

        # 3. Create collection if it does not exist
        if not qdrant_client.collection_exists(settings.QDRANT_COLLECTION):
            dim = get_embedding_dim()

            qdrant_client.create_collection(
                collection_name=settings.QDRANT_COLLECTION,
                vectors_config=models.VectorParams(
                    size=dim, distance=models.Distance.COSINE
                ),
            )

            logfire.info(
                f"Created collection '{settings.QDRANT_COLLECTION}' "
                f"({dim}-dim, Cosine)."
            )

        print("[DEBUG] Collection setup completed")

        # 4. Discover subdirectories
        subdirs = [
            d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))
        ]

        print("[DEBUG] Subdirectories found:", subdirs)

        # 5. Process base directory if no subdirectories exist
        if not subdirs:
            if explicit_source_type:
                source_type = explicit_source_type

            else:
                base_name = os.path.basename(os.path.normpath(base_dir)).lower()

                source_type = (
                    "true"
                    if "true" in base_name
                    else "noisy"
                    if "noisy" in base_name
                    else "general"
                )

            logfire.info(f"Processing '{base_dir}' as {source_type}")

            print("[DEBUG] Processing base directory:", base_dir)

            process_directory(base_dir, source_type)

        # 6. Process every subdirectory
        else:
            for subdir in subdirs:
                folder_path = os.path.join(base_dir, subdir)

                if explicit_source_type:
                    source_type = explicit_source_type

                else:
                    folder_name = subdir.lower()

                    source_type = (
                        "true"
                        if "true" in folder_name
                        else "noisy"
                        if "noisy" in folder_name
                        else "general"
                    )

                logfire.info(
                    f"Processing folder '{folder_path}' as source type '{source_type}'"
                )

                print("[DEBUG] Processing subdirectory:", folder_path)

                process_directory(folder_path, source_type)

        # 7. Verify Qdrant indexing
        collection_info = qdrant_client.get_collection(settings.QDRANT_COLLECTION)

        print("\n[DEBUG] Ingestion completed")
        print("[DEBUG] Total vectors:", collection_info.points_count)

        logfire.info(
            "Ingestion job completed", total_vectors=collection_info.points_count
        )


if __name__ == "__main__":
    # usage:
    # python -m app.ingestion.processor DATA --wipe
    # python -m app.ingestion.processor DATA/true_data true

    wipe_requested = "--wipe" in sys.argv
    clean_args = [a for a in sys.argv if a != "--wipe"]

    target_dir = clean_args[1] if len(clean_args) > 1 else "DATA"
    explicit_type = clean_args[2] if len(clean_args) > 2 else None

    if not os.path.exists(target_dir):
        print(f"Error:path '{target_dir}' does not exist")
        sys.exit(1)

    print("Target directory:", os.path.abspath(target_dir))
    print("Directory exists:", os.path.exists(target_dir))
    print("Directory contents:", os.listdir(target_dir))

    run_univetsal_ingestion(
        target_dir, explicit_source_type=explicit_type, wipe=wipe_requested
    )
    logfire.info("Ingestion job completed")
