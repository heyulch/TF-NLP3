#!/usr/bin/env python3
"""Funciones puras para RAG NLP3: tokenizacion BM25, RRF y metricas IR.

No importa modelos ni abre la base de datos al cargarse.
"""
from __future__ import annotations

import math
import re
import unicodedata
from collections import defaultdict

TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenizar(texto: str) -> list[str]:
    """Normaliza minusculas/tildes y separa identificadores tecnicos (YOLO11, ROS2)."""
    texto = unicodedata.normalize('NFKD', (texto or '').casefold())
    texto = ''.join(ch for ch in texto if not unicodedata.combining(ch))
    return TOKEN_RE.findall(texto)


def fusion_rrf(listas: list[list[str]], k: int = 60) -> dict[str, float]:
    """Fusion por rangos; deduplica IDs dentro de cada lista, no entre listas."""
    if k < 1:
        raise ValueError('RRF k debe ser >= 1')
    puntuaciones: dict[str, float] = defaultdict(float)
    for items in listas:
        vistos: set[str] = set()
        rango = 0
        for item in items:
            if item in vistos:
                continue
            vistos.add(item)
            rango += 1
            puntuaciones[item] += 1.0 / (k + rango)
    return dict(puntuaciones)


def precision_k(ranking: list[str], relevantes: dict[str, int], k: int) -> float:
    if k < 1:
        raise ValueError('k invalido')
    return sum(relevantes.get(doc_id, 0) > 0 for doc_id in ranking[:k]) / k


def recall_k_pool(ranking: list[str], relevantes: dict[str, int], k: int) -> float | None:
    """Recall respecto al conjunto etiquetado; NO recall exhaustivo de todo el repositorio."""
    total = sum(v > 0 for v in relevantes.values())
    if total == 0:
        return None
    return sum(relevantes.get(doc_id, 0) > 0 for doc_id in ranking[:k]) / total


def mrr_k(ranking: list[str], relevantes: dict[str, int], k: int) -> float:
    for rank, doc_id in enumerate(ranking[:k], start=1):
        if relevantes.get(doc_id, 0) > 0:
            return 1.0 / rank
    return 0.0


def ndcg_k(ranking: list[str], relevantes: dict[str, int], k: int) -> float | None:
    ganancias = lambda r: (2 ** int(r) - 1)  # 0,1,2 -> 0,1,3
    dcg = sum(ganancias(relevantes.get(doc_id, 0)) / math.log2(pos + 2)
              for pos, doc_id in enumerate(ranking[:k]))
    ideal = sorted(relevantes.values(), reverse=True)[:k]
    idcg = sum(ganancias(r) / math.log2(pos + 2) for pos, r in enumerate(ideal))
    return dcg / idcg if idcg > 0 else None
