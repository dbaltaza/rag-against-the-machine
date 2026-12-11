"""A sparse BM25 index built on top of scipy.

The index keeps a term-frequency matrix (documents x vocabulary).  BM25
weights are derived from it at load time, which keeps the persisted file
small.
"""

from __future__ import annotations

from collections import Counter
from typing import Dict, Iterable, List, Tuple

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

from src.tokenizer import tokenize

FloatArray = NDArray[np.float32]


class BM25Index:
    """BM25 ranking over a sparse term-frequency matrix.

    Args:
        term_frequencies: CSR matrix of shape (documents, terms) with raw
            term counts.
        vocabulary: Mapping from term to column index.
        k1: Term-frequency saturation parameter.
        b: Document-length normalisation parameter.
    """

    def __init__(
        self,
        term_frequencies: sp.csr_matrix,
        vocabulary: Dict[str, int],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.term_frequencies = term_frequencies.tocsr()
        self.vocabulary = vocabulary
        self.k1 = k1
        self.b = b
        self.weights = self._compute_weights().tocsc()

    @property
    def document_count(self) -> int:
        """Number of indexed documents."""
        return int(self.term_frequencies.shape[0])

    @classmethod
    def build(
        cls,
        documents: Iterable[str],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> "BM25Index":
        """Tokenize documents and build an index from them.

        Args:
            documents: Texts to index, one per document.
            k1: BM25 saturation parameter.
            b: BM25 length normalisation parameter.

        Returns:
            The index.
        """
        matrix, vocabulary = term_frequency_matrix(documents)
        return cls(matrix, vocabulary, k1=k1, b=b)

    def _compute_weights(self) -> sp.csr_matrix:
        """Compute the BM25 weight of every (document, term) pair."""
        tf = self.term_frequencies.astype(np.float32)
        doc_count = tf.shape[0]
        if doc_count == 0 or tf.nnz == 0:
            return sp.csr_matrix(tf.shape, dtype=np.float32)
        doc_lengths = np.asarray(tf.sum(axis=1)).ravel()
        average_length = float(doc_lengths.mean()) or 1.0
        document_frequency = np.diff(tf.tocsc().indptr)
        idf = np.log(
            (doc_count - document_frequency + 0.5)
            / (document_frequency + 0.5)
            + 1.0
        ).astype(np.float32)
        coo = tf.tocoo()
        length_norm = 1.0 - self.b + self.b * doc_lengths[coo.row] / (
            average_length
        )
        saturated = (
            coo.data * (self.k1 + 1.0) / (coo.data + self.k1 * length_norm)
        )
        weights = saturated * idf[coo.col]
        return sp.csr_matrix(
            (weights.astype(np.float32), (coo.row, coo.col)), shape=tf.shape
        )

    def scores(self, query: str) -> FloatArray:
        """Score every document against a query.

        Args:
            query: The natural-language query.

        Returns:
            A dense vector of BM25 scores, one per document.
        """
        counts = Counter(tokenize(query))
        scores = np.zeros(self.document_count, dtype=np.float32)
        for term, count in counts.items():
            column = self.vocabulary.get(term)
            if column is None:
                continue
            col = self.weights.getcol(column)
            scores[col.indices] += col.data * count
        return scores

    def search(self, query: str, k: int) -> List[Tuple[int, float]]:
        """Return the ``k`` best (document index, score) pairs.

        Documents with a zero score are never returned.
        """
        return top_k(self.scores(query), k)


def top_k(scores: FloatArray, k: int) -> List[Tuple[int, float]]:
    """Return the indices and values of the ``k`` largest positive scores."""
    k = min(k, scores.shape[0])
    if k <= 0:
        return []
    candidates = np.argpartition(-scores, k - 1)[:k]
    ordered = candidates[np.argsort(-scores[candidates], kind="stable")]
    return [
        (int(index), float(scores[index]))
        for index in ordered
        if scores[index] > 0.0
    ]


def term_frequency_matrix(
    documents: Iterable[str],
) -> Tuple[sp.csr_matrix, Dict[str, int]]:
    """Tokenize documents into a CSR term-frequency matrix.

    Args:
        documents: Texts to tokenize.

    Returns:
        The (documents, terms) matrix of raw counts and the term to column
        mapping, in order of first appearance.
    """
    vocabulary: Dict[str, int] = {}
    indptr: List[int] = [0]
    indices: List[int] = []
    data: List[int] = []
    row_count = 0
    for document in documents:
        counts = Counter(tokenize(document))
        for term, count in counts.items():
            column = vocabulary.get(term)
            if column is None:
                column = len(vocabulary)
                vocabulary[term] = column
            indices.append(column)
            data.append(count)
        indptr.append(len(indices))
        row_count += 1
    matrix = sp.csr_matrix(
        (
            np.asarray(data, dtype=np.float32),
            np.asarray(indices, dtype=np.int32),
            np.asarray(indptr, dtype=np.int64),
        ),
        shape=(row_count, len(vocabulary)),
    )
    return matrix, vocabulary
