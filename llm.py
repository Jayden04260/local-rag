"""
llm.py

Thin wrapper around llama-cpp-python for local, in-process LLM
inference - no server, no API key, model loaded directly into this
Python process from a GGUF file on disk. See README "Setup" for which
model to download and where it goes.
"""

from pathlib import Path

DEFAULT_MODEL_PATH = Path("models") / "model.gguf"
DEFAULT_CONTEXT_SIZE = 4096
DEFAULT_MAX_TOKENS = 512

_llm = None
_llm_path = None


class ModelNotFoundError(RuntimeError):
    pass


def _get_llm(model_path: Path = DEFAULT_MODEL_PATH, n_ctx: int = DEFAULT_CONTEXT_SIZE):
    global _llm, _llm_path
    model_path = Path(model_path)
    if _llm is None or _llm_path != model_path:
        if not model_path.exists():
            raise ModelNotFoundError(
                f"No model found at {model_path}. See README 'Setup' for the download link "
                "and where to put the .gguf file."
            )
        from llama_cpp import Llama

        _llm = Llama(model_path=str(model_path), n_ctx=n_ctx, verbose=False)
        _llm_path = model_path
    return _llm


SYSTEM_PROMPT = (
    "You are answering questions using ONLY the context the user provides. "
    "If the answer isn't in the context, say you don't know rather than "
    "guessing. Answer concisely - a sentence or two is usually enough."
)


def build_user_message(question: str, context_chunks: list[dict]) -> str:
    """
    Build the user-turn message sent to the LLM, with each context chunk
    labelled by its source so the model's answer can be checked against
    a specific document rather than trusted blind.
    """
    context = "\n\n".join(
        f"[{i + 1}] (from {c['source']})\n{c['text']}" for i, c in enumerate(context_chunks)
    )
    return f"Context:\n{context}\n\nQuestion: {question}"


def generate_answer(
    question: str,
    context_chunks: list[dict],
    model_path: Path = DEFAULT_MODEL_PATH,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> str:
    """
    Generate an answer grounded in context_chunks (as returned by
    retrieve.VectorIndex.search). Raises ModelNotFoundError if the GGUF
    file isn't present yet.

    Uses create_chat_completion (not raw text completion) so the model's
    own chat template - embedded in the GGUF - controls turn formatting
    and end-of-turn signalling. A raw completion prompt on an instruct-
    tuned model has no reliable stopping point and tends to ramble past
    a complete answer instead of stopping cleanly.
    """
    llm = _get_llm(model_path)
    user_message = build_user_message(question, context_chunks)
    result = llm.create_chat_completion(
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        max_tokens=max_tokens,
    )
    return result["choices"][0]["message"]["content"].strip()
