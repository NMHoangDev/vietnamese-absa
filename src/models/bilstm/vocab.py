"""Vocabulary and embedding initialization utilities for Tier-2 BiLSTM ABSA.

Supports:
- Word-level vocabulary built from segmented Vietnamese reviews (`<PAD>=0`, `<UNK>=1`)
- Character-level vocabulary for the Char-CNN subword branch (handles OOV / teencode)
- Loading pre-trained `.vec` / `.txt` embeddings (PhoW2V / FastText / GloVe format)
- Automatic in-domain embedding initialization:
  1. Pre-trained `.vec`/`.txt` file if provided
  2. In-domain `gensim` FastText / Word2Vec on the training corpus if installed
  3. Distributional SVD-PPMI co-occurrence embeddings (pure-NLP fallback via scipy/sklearn)
  4. Clean Xavier / normal initialization fallback
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
PAD_IDX = 0
UNK_IDX = 1


def tokenize_words(text: str, lowercase: bool = False) -> List[str]:
    """Split a Vietnamese (word-segmented) review into whitespace-delimited tokens.

    Preserves underscore-joined compounds produced by `pyvi.ViTokenizer`
    (e.g. ``màn_hình``, ``điện_thoại``, ``chụp_ảnh``).
    """
    if not text:
        return []
    cleaned = text.strip()
    if not cleaned:
        return []
    if lowercase:
        cleaned = cleaned.lower()
    return cleaned.split()


class WordVocab:
    """Word-level vocabulary with `<PAD>=0` and `<UNK>=1`."""

    def __init__(
        self,
        itos: Optional[List[str]] = None,
        freqs: Optional[Dict[str, int]] = None,
        min_freq: int = 2,
        lowercase: bool = True,
    ) -> None:
        self.min_freq = int(min_freq)
        self.lowercase = bool(lowercase)
        if itos is None:
            self.itos: List[str] = [PAD_TOKEN, UNK_TOKEN]
        else:
            self.itos = list(itos)
        self.stoi: Dict[str, int] = {tok: idx for idx, tok in enumerate(self.itos)}
        self.freqs: Dict[str, int] = dict(freqs or {})

    def __len__(self) -> int:
        return len(self.itos)

    def __contains__(self, token: str) -> bool:
        key = token.lower() if self.lowercase and token not in (PAD_TOKEN, UNK_TOKEN) else token
        return key in self.stoi

    @property
    def pad_idx(self) -> int:
        return PAD_IDX

    @property
    def unk_idx(self) -> int:
        return UNK_IDX

    @classmethod
    def build(
        cls,
        texts: Iterable[str],
        min_freq: int = 2,
        max_size: Optional[int] = None,
        lowercase: bool = True,
    ) -> "WordVocab":
        """Build vocabulary strictly from training split texts."""
        counter: Counter[str] = Counter()
        for text in texts:
            tokens = tokenize_words(text, lowercase=lowercase)
            counter.update(tokens)

        # Sort deterministically: highest frequency first, then lexicographically
        sorted_items = sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))
        itos = [PAD_TOKEN, UNK_TOKEN]
        kept_freqs: Dict[str, int] = {}
        for tok, freq in sorted_items:
            if freq < min_freq:
                continue
            if tok in (PAD_TOKEN, UNK_TOKEN):
                continue
            if max_size is not None and len(itos) >= max_size:
                break
            itos.append(tok)
            kept_freqs[tok] = int(freq)

        return cls(itos=itos, freqs=kept_freqs, min_freq=min_freq, lowercase=lowercase)

    def token_to_id(self, token: str) -> int:
        if token == PAD_TOKEN:
            return PAD_IDX
        if token == UNK_TOKEN:
            return UNK_IDX
        key = token.lower() if self.lowercase else token
        return self.stoi.get(key, UNK_IDX)

    def encode_tokens(
        self,
        tokens: Sequence[str],
        max_len: Optional[int] = None,
    ) -> List[int]:
        if max_len is not None:
            tokens = tokens[:max_len]
        if not tokens:
            return [UNK_IDX]
        return [self.token_to_id(tok) for tok in tokens]

    def encode_text(self, text: str, max_len: Optional[int] = None) -> List[int]:
        tokens = tokenize_words(text, lowercase=self.lowercase)
        return self.encode_tokens(tokens, max_len=max_len)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "itos": self.itos,
            "freqs": self.freqs,
            "min_freq": self.min_freq,
            "lowercase": self.lowercase,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "WordVocab":
        return cls(
            itos=data["itos"],
            freqs=data.get("freqs", {}),
            min_freq=data.get("min_freq", 2),
            lowercase=data.get("lowercase", True),
        )

    def save(self, path: Union[str, Path]) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "WordVocab":
        with Path(path).open("r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


class CharVocab:
    """Character-level vocabulary for the Char-CNN subword encoder."""

    def __init__(
        self,
        itos: Optional[List[str]] = None,
        min_freq: int = 2,
        lowercase: bool = True,
    ) -> None:
        self.min_freq = int(min_freq)
        self.lowercase = bool(lowercase)
        if itos is None:
            self.itos: List[str] = [PAD_TOKEN, UNK_TOKEN]
        else:
            self.itos = list(itos)
        self.stoi: Dict[str, int] = {ch: idx for idx, ch in enumerate(self.itos)}

    def __len__(self) -> int:
        return len(self.itos)

    @classmethod
    def build(
        cls,
        texts: Iterable[str],
        min_freq: int = 2,
        lowercase: bool = True,
    ) -> "CharVocab":
        counter: Counter[str] = Counter()
        for text in texts:
            for tok in tokenize_words(text, lowercase=lowercase):
                counter.update(tok)

        sorted_chars = sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))
        itos = [PAD_TOKEN, UNK_TOKEN]
        for ch, freq in sorted_chars:
            if freq < min_freq:
                continue
            if ch in (PAD_TOKEN, UNK_TOKEN):
                continue
            itos.append(ch)
        return cls(itos=itos, min_freq=min_freq, lowercase=lowercase)

    def encode_word(self, word: str, max_word_len: int = 16) -> List[int]:
        if not word or word == PAD_TOKEN:
            return [PAD_IDX] * max_word_len
        proc = word.lower() if self.lowercase else word
        ids = [self.stoi.get(ch, UNK_IDX) for ch in proc[:max_word_len]]
        if len(ids) < max_word_len:
            ids.extend([PAD_IDX] * (max_word_len - len(ids)))
        return ids

    def encode_tokens(
        self,
        tokens: Sequence[str],
        max_len: Optional[int] = None,
        max_word_len: int = 16,
    ) -> List[List[int]]:
        if max_len is not None:
            tokens = tokens[:max_len]
        if not tokens:
            return [[UNK_IDX] + [PAD_IDX] * (max_word_len - 1)]
        return [self.encode_word(tok, max_word_len=max_word_len) for tok in tokens]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "itos": self.itos,
            "min_freq": self.min_freq,
            "lowercase": self.lowercase,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CharVocab":
        return cls(
            itos=data["itos"],
            min_freq=data.get("min_freq", 2),
            lowercase=data.get("lowercase", True),
        )

    def save(self, path: Union[str, Path]) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "CharVocab":
        with Path(path).open("r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


def init_xavier_embeddings(
    vocab_size: int,
    embed_dim: int,
    pad_idx: int = PAD_IDX,
    seed: int = 42,
) -> np.ndarray:
    """Clean Xavier-normal embedding initializer with zeroed `<PAD>` vector."""
    rng = np.random.default_rng(seed)
    std = math.sqrt(2.0 / (vocab_size + embed_dim))
    # Ensure non-vanishing scale for typical NLP vocab sizes
    std = max(std, 0.08)
    matrix = rng.normal(loc=0.0, scale=std, size=(vocab_size, embed_dim)).astype(np.float32)
    matrix[pad_idx] = 0.0
    return matrix


def load_pretrained_embeddings(
    embedding_path: Union[str, Path],
    word_vocab: WordVocab,
    embed_dim: Optional[int] = None,
    seed: int = 42,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Load pre-trained `.vec` or `.txt` word vectors (PhoW2V / FastText / GloVe).

    Automatically detects optional header line (`num_words dim`).
    OOV vocabulary entries are initialized from a normal distribution matched to
    the loaded vector statistics; `<PAD>` is strictly zeroed.
    """
    path = Path(embedding_path)
    if not path.exists():
        raise FileNotFoundError(f"Pre-trained embedding file not found: {path}")

    loaded: Dict[str, np.ndarray] = {}
    inferred_dim = embed_dim

    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line_idx, line in enumerate(f):
            parts = line.rstrip().split(" ")
            if line_idx == 0 and len(parts) == 2:
                try:
                    _ = int(parts[0])
                    header_dim = int(parts[1])
                    if inferred_dim is None:
                        inferred_dim = header_dim
                    continue
                except ValueError:
                    pass
            if len(parts) < 3:
                continue
            word = parts[0]
            key = word.lower() if word_vocab.lowercase else word
            if key not in word_vocab.stoi:
                continue
            try:
                vec = np.asarray(parts[1:], dtype=np.float32)
            except ValueError:
                continue
            if inferred_dim is None:
                inferred_dim = int(vec.shape[0])
            if vec.shape[0] != inferred_dim:
                continue
            if key not in loaded:
                loaded[key] = vec

    if inferred_dim is None:
        raise ValueError(f"Could not infer embedding dimension from {path}")

    vocab_size = len(word_vocab)
    if loaded:
        stacked = np.stack(list(loaded.values()), axis=0)
        mean = float(stacked.mean())
        std = max(float(stacked.std()), 0.05)
    else:
        mean, std = 0.0, 0.1

    rng = np.random.default_rng(seed)
    matrix = rng.normal(loc=mean, scale=std, size=(vocab_size, inferred_dim)).astype(np.float32)

    matched = 0
    for token, idx in word_vocab.stoi.items():
        if idx == PAD_IDX:
            continue
        vec = loaded.get(token)
        if vec is not None:
            matrix[idx] = vec
            matched += 1

    matrix[PAD_IDX] = 0.0
    non_special = max(vocab_size - 2, 1)
    info = {
        "method": "pretrained_file",
        "path": str(path),
        "embed_dim": int(inferred_dim),
        "matched_tokens": int(matched),
        "vocab_size": int(vocab_size),
        "coverage": round(matched / non_special, 4),
    }
    return matrix, info


def train_gensim_embeddings(
    tokenized_texts: Sequence[Sequence[str]],
    word_vocab: WordVocab,
    embed_dim: int = 200,
    method: str = "fasttext",
    window: int = 5,
    min_count: int = 1,
    epochs: int = 15,
    seed: int = 42,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Train in-domain FastText or Word2Vec embeddings via gensim on UIT-ViSFD."""
    from gensim.models import FastText, Word2Vec  # type: ignore

    sentences = [list(toks) for toks in tokenized_texts if toks]
    method_norm = method.lower().strip()
    if method_norm == "fasttext":
        model = FastText(
            sentences=sentences,
            vector_size=embed_dim,
            window=window,
            min_count=min_count,
            sg=1,
            negative=5,
            min_n=2,
            max_n=5,
            workers=4,
            epochs=epochs,
            seed=seed,
        )
    else:
        model = Word2Vec(
            sentences=sentences,
            vector_size=embed_dim,
            window=window,
            min_count=min_count,
            sg=1,
            negative=5,
            workers=4,
            epochs=epochs,
            seed=seed,
        )

    vocab_size = len(word_vocab)
    matrix = init_xavier_embeddings(vocab_size, embed_dim, pad_idx=PAD_IDX, seed=seed)
    matched = 0
    for token, idx in word_vocab.stoi.items():
        if idx in (PAD_IDX, UNK_IDX):
            continue
        if token in model.wv:
            matrix[idx] = model.wv[token].astype(np.float32)
            matched += 1
        elif method_norm == "fasttext":
            # FastText synthesizes subword vector even for OOV tokens
            matrix[idx] = model.wv[token].astype(np.float32)
            matched += 1

    # Normalize overall std to ~0.2 for stable BiLSTM training
    active = matrix[2:]
    if active.size > 0:
        cur_std = float(active.std())
        if cur_std > 1e-6:
            matrix[2:] = active * (0.2 / cur_std)
    matrix[PAD_IDX] = 0.0

    non_special = max(vocab_size - 2, 1)
    info = {
        "method": f"gensim_{method_norm}",
        "embed_dim": int(embed_dim),
        "epochs": int(epochs),
        "window": int(window),
        "matched_tokens": int(matched),
        "vocab_size": int(vocab_size),
        "coverage": round(matched / non_special, 4),
    }
    return matrix, info


def build_svd_ppmi_embeddings(
    tokenized_texts: Sequence[Sequence[str]],
    word_vocab: WordVocab,
    embed_dim: int = 200,
    window: int = 4,
    seed: int = 42,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Build in-domain distributional embeddings using Shifted PPMI + Truncated SVD.

    Pure-NLP distributional semantics initializer that runs in ~1 second without
    requiring `gensim`, capturing domain co-occurrence (e.g., ``pin``-``trâu``,
    ``màn_hình``-``sắc_nét``, ``camera``-``chụp_đêm``).
    """
    from scipy import sparse
    from sklearn.decomposition import TruncatedSVD

    vocab_size = len(word_vocab)
    cooc: Dict[Tuple[int, int], float] = {}
    word_counts = np.zeros(vocab_size, dtype=np.float64)

    for tokens in tokenized_texts:
        ids = [word_vocab.token_to_id(t) for t in tokens]
        n = len(ids)
        for i, wi in enumerate(ids):
            if wi <= UNK_IDX:
                continue
            word_counts[wi] += 1.0
            left = max(0, i - window)
            right = min(n, i + window + 1)
            for j in range(left, right):
                if i == j:
                    continue
                wj = ids[j]
                if wj <= UNK_IDX:
                    continue
                weight = 1.0 / abs(i - j)
                key = (wi, wj)
                cooc[key] = cooc.get(key, 0.0) + weight

    if not cooc or vocab_size <= 4:
        matrix = init_xavier_embeddings(vocab_size, embed_dim, pad_idx=PAD_IDX, seed=seed)
        return matrix, {"method": "xavier_fallback", "embed_dim": int(embed_dim)}

    total_cooc = sum(cooc.values())
    rows: List[int] = []
    cols: List[int] = []
    vals: List[float] = []

    row_sums = np.zeros(vocab_size, dtype=np.float64)
    for (i, _), v in cooc.items():
        row_sums[i] += v

    # Positive PMI with slight context smoothing (alpha=0.75)
    col_sums = np.power(np.maximum(row_sums, 1e-12), 0.75)
    col_total = float(col_sums.sum())

    for (i, j), cij in cooc.items():
        denom = (row_sums[i] / total_cooc) * (col_sums[j] / col_total)
        if denom <= 0.0:
            continue
        pmi = math.log((cij / total_cooc) / denom + 1e-12)
        if pmi > 0.0:
            rows.append(i)
            cols.append(j)
            vals.append(pmi)

    ppmi = sparse.csr_matrix((vals, (rows, cols)), shape=(vocab_size, vocab_size), dtype=np.float32)
    eff_dim = min(embed_dim, max(vocab_size - 2, 1))
    svd = TruncatedSVD(n_components=eff_dim, n_iter=7, random_state=seed)
    reduced = svd.fit_transform(ppmi).astype(np.float32)
    # Weight by sqrt of singular values (Levy et al., 2015)
    s = np.sqrt(np.maximum(svd.singular_values_.astype(np.float32), 1e-8))
    reduced = reduced * (s / np.maximum(s.mean(), 1e-6))

    matrix = init_xavier_embeddings(vocab_size, embed_dim, pad_idx=PAD_IDX, seed=seed)
    norms = np.linalg.norm(reduced, axis=1, keepdims=True)
    valid_mask = (norms[:, 0] > 1e-6)
    valid_mask[PAD_IDX] = False
    valid_mask[UNK_IDX] = False

    # L2-normalize then scale to unit-like variance ~0.2
    normalized = np.zeros_like(reduced)
    normalized[valid_mask] = reduced[valid_mask] / norms[valid_mask]
    matrix[valid_mask, :eff_dim] = normalized[valid_mask] * math.sqrt(eff_dim) * 0.15
    matrix[PAD_IDX] = 0.0

    matched = int(valid_mask.sum())
    non_special = max(vocab_size - 2, 1)
    info = {
        "method": "svd_ppmi",
        "embed_dim": int(embed_dim),
        "window": int(window),
        "matched_tokens": matched,
        "vocab_size": int(vocab_size),
        "coverage": round(matched / non_special, 4),
    }
    return matrix, info


def build_embedding_matrix(
    word_vocab: WordVocab,
    tokenized_texts: Optional[Sequence[Sequence[str]]] = None,
    embed_dim: int = 200,
    pretrained_path: Optional[Union[str, Path]] = None,
    init_method: str = "auto",
    seed: int = 42,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Unified entry point to construct the word embedding matrix.

    Args:
        word_vocab: Built `WordVocab` instance.
        tokenized_texts: Tokenized training split sentences (for in-domain init).
        embed_dim: Target embedding dimension (overridden if `pretrained_path` has its own dim).
        pretrained_path: Optional path to PhoW2V / FastText `.vec` or `.txt` file.
        init_method: One of ``"auto"``, ``"pretrained"``, ``"fasttext"``,
            ``"word2vec"``, ``"svd_ppmi"``, ``"xavier"``.
        seed: Random seed.
    """
    method = init_method.lower().strip()

    if pretrained_path is not None and Path(pretrained_path).exists():
        return load_pretrained_embeddings(pretrained_path, word_vocab, embed_dim=None, seed=seed)

    if method == "pretrained":
        raise FileNotFoundError(f"Requested pretrained embeddings not found: {pretrained_path}")

    if method in ("auto", "fasttext", "word2vec") and tokenized_texts:
        gensim_algo = "word2vec" if method == "word2vec" else "fasttext"
        try:
            return train_gensim_embeddings(
                tokenized_texts=tokenized_texts,
                word_vocab=word_vocab,
                embed_dim=embed_dim,
                method=gensim_algo,
                seed=seed,
            )
        except ImportError:
            if method in ("fasttext", "word2vec"):
                pass  # fall through gracefully to SVD-PPMI / Xavier

    if method in ("auto", "svd_ppmi", "fasttext", "word2vec") and tokenized_texts:
        try:
            return build_svd_ppmi_embeddings(
                tokenized_texts=tokenized_texts,
                word_vocab=word_vocab,
                embed_dim=embed_dim,
                seed=seed,
            )
        except ImportError:
            pass

    matrix = init_xavier_embeddings(len(word_vocab), embed_dim, pad_idx=PAD_IDX, seed=seed)
    return matrix, {
        "method": "xavier",
        "embed_dim": int(embed_dim),
        "vocab_size": len(word_vocab),
        "matched_tokens": 0,
        "coverage": 0.0,
    }
