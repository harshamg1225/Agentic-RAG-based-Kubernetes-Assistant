import time
import logfire

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from app.config import settings

BATCH_SIZE = 50

GEMINI_DIM = 3072
FALLBACK_DIM = 768

_active_model = None
_model_type = None


# ---------------- MODEL INITIALIZATION ----------------


def _probe_gemini():
    """Check whether Gemini embedding model is accessible."""

    try:
        if not settings.GEMINI_API_KEY:
            logfire.warning("Gemini API key is missing.")
            return None

        model = GoogleGenerativeAIEmbeddings(
            model="models/gemini-embedding-2-preview",
            google_api_key=settings.GEMINI_API_KEY,
        )

        test_embedding = model.embed_query("Testing Gemini embedding")

        logfire.info(
            "Gemini embedding initialized successfully",
            model="gemini-embedding-2-preview",
            dimensions=len(test_embedding),
        )

        return model

    except Exception as e:
        logfire.warning(f"Gemini initialization failed: {e}")
        return None


def _load_fallback():
    """Load local SentenceTransformer model."""

    from sentence_transformers import SentenceTransformer

    model_name = "sentence-transformers/all-mpnet-base-v2"

    logfire.info(f"Loading fallback model: {model_name}")

    model = SentenceTransformer(model_name)

    logfire.info(
        "Fallback model loaded successfully",
        model=model_name,
        dimensions=model.get_sentence_embedding_dimension(),
    )

    return model


# ---------------- MODEL SELECTION ----------------


def _initialize_model():

    global _active_model, _model_type

    if _active_model is not None:
        return

    logfire.info("Starting embedding model initialization")

    gemini = _probe_gemini()

    if gemini is not None:
        _active_model = gemini
        _model_type = "gemini"

    else:
        _active_model = _load_fallback()
        _model_type = "fallback"

    logfire.info(
        "Active embedding model selected",
        model_type=_model_type,
        dimensions=get_embedding_dim()
        if False
        else (GEMINI_DIM if _model_type == "gemini" else FALLBACK_DIM),
    )


# ---------------- PUBLIC HELPERS ----------------


def get_active_model_info():

    _initialize_model()

    return {
        "model_type": _model_type,
        "model_name": (
            "gemini-embedding-2-preview"
            if _model_type == "gemini"
            else "sentence-transformers/all-mpnet-base-v2"
        ),
        "dimensions": get_embedding_dim(),
    }


def get_embedding_dim() -> int:

    _initialize_model()

    return GEMINI_DIM if _model_type == "gemini" else FALLBACK_DIM


# ---------------- BATCH EMBEDDING ----------------


def _embed_batch(batch: list[str]) -> list[list[float]]:

    if _model_type == "gemini":
        for attempt in range(4):
            try:
                return _active_model.embed_documents(batch)

            except Exception as e:
                err = str(e).lower()

                is_rate_limit = any(
                    x in err
                    for x in (
                        "429",
                        "rate",
                        "quota",
                        "resource_exhausted",
                    )
                )

                if is_rate_limit and attempt < 3:
                    wait = 2**attempt

                    logfire.warning(f"Gemini rate limit. Retrying in {wait}s")

                    time.sleep(wait)

                else:
                    logfire.error(f"Gemini embedding failed: {e}")
                    raise

        raise RuntimeError("Gemini retry limit exceeded")

    else:
        return _active_model.encode(batch, show_progress_bar=False).tolist()


# ---------------- QUERY EMBEDDING ----------------


def embed_query(query: str) -> list[float]:

    _initialize_model()

    if _model_type == "gemini":
        return _active_model.embed_query(query)

    return _active_model.encode([query])[0].tolist()


# ---------------- DOCUMENT EMBEDDING ----------------


def embed_texts(texts: list[str]) -> list[list[float]]:

    _initialize_model()

    all_embeddings = []

    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i : i + BATCH_SIZE]

        with logfire.span(
            "Embedding batch",
            model=_model_type,
            start=i,
            size=len(batch),
        ):
            embeddings = _embed_batch(batch)

            all_embeddings.extend(embeddings)

    logfire.info(
        "Embedding completed",
        model=_model_type,
        total_embeddings=len(all_embeddings),
    )

    return all_embeddings
