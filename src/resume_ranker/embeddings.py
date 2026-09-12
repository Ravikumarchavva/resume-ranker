from sentence_transformers import SentenceTransformer


class SentenceTransformerEmbedding:
    """
    Local embedding via Sentence Transformers using Jina v5 text nano model.
    """

    def __init__(
        self,
        model: str = "jinaai/jina-embeddings-v5-text-nano",
    ) -> None:
        self._model = SentenceTransformer(model, trust_remote_code=True)
        self._max_seq = 2048
        self._model.max_seq_length = self._max_seq

    @property
    def dims(self) -> int:
        dimension = self._model.get_embedding_dimension()
        return dimension if dimension is not None else 768

    def _embed(self, texts: str | list[str], task: str = "retrieval", prompt_name: str = "document") -> list[float] | list[list[float]]:
        is_single = isinstance(texts, str)
        input_list = [texts] if is_single else texts
        resp = self._model.encode(
            input_list,
            batch_size=8,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
            task=task,
            prompt_name=prompt_name,
        )
        embeddings = [vec.tolist() for vec in resp]
        return embeddings[0] if is_single else embeddings

    def embed_document(self, texts: str | list[str]) -> list[float] | list[list[float]]:
        return self._embed(texts, task="retrieval", prompt_name="document")

    def embed_query(self, text: str) -> list[float]:
        result = self._embed(text, task="retrieval", prompt_name="query")
        assert isinstance(result, list) and not (result and isinstance(result[0], list)), "Expected a single vector representation"
        return result  # type: ignore