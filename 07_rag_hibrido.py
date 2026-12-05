#!/usr/bin/env python3
"""Compara dos recuperadores RAG sobre el MISMO corpus, modelo y reranker.

RAG-A baseline: FAISS -> CrossEncoder
RAG-B hibrido: (FAISS + BM25) -> RRF -> CrossEncoder

Una fila = un documento (sin abstracts ni chunks); se conserva el indice FAISS
ya construido por 06_indice_y_busqueda_rag.py. No se entrena ningun modelo.

Ejemplos:
    python 07_rag_hibrido.py search --modo ambos --pregunta "vision computacional agricultura"
    python 07_rag_hibrido.py lote --consultas evaluacion/consultas_ejemplo.csv --max-consultas 3
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import statistics
import sys
import time
from typing import Any

from rag_hibrido_core import tokenizar, fusion_rrf

DEFAULT_EMBEDDING = 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'
DEFAULT_RERANK = 'cross-encoder/mmarco-mMiniLMv2-L12-H384-v1'


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    os.replace(tmp, path)


def write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        for row in rows:
            out = {}
            for field in columns:
                value = row.get(field, '')
                if isinstance(value, (dict, list)):
                    value = json.dumps(value, ensure_ascii=False)
                if isinstance(value, str) and value.lstrip().startswith(('=', '+', '-', '@')):
                    value = "'" + value
                out[field] = value
            writer.writerow(out)
    os.replace(tmp, path)


def legacy_functions():
    """Reutiliza validacion y detalles SQL del script 06 sin modificarlo."""
    path = Path(__file__).with_name('06_indice_y_busqueda_rag.py')
    if not path.is_file():
        raise SystemExit('Falta 06_indice_y_busqueda_rag.py junto al script 07.')
    spec = importlib.util.spec_from_file_location('nlp3_rag06_legacy', path)
    if spec is None or spec.loader is None:
        raise SystemExit('No se puede cargar 06_indice_y_busqueda_rag.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class RAGEngine:
    def __init__(self, args):
        import faiss
        import numpy as np
        from sentence_transformers import SentenceTransformer, CrossEncoder

        self.args = args
        self.np = np
        self.legacy = legacy_functions()
        self.docs = self.legacy.load_corpus(args.corpus)
        manifest_file = self.legacy.manifest_path(args.index_dir)
        index_file = self.legacy.faiss_path(args.index_dir)
        if not manifest_file.is_file() or not index_file.is_file():
            raise SystemExit('Falta el indice FAISS. Ejecuta primero: python 06_indice_y_busqueda_rag.py index')
        self.manifest = json.loads(manifest_file.read_text(encoding='utf-8'))
        self.index = faiss.read_index(str(index_file))
        rows = self.manifest.get('documentos', {})
        if self.index.ntotal != len(rows) or set(self.docs) != set(rows) or any(
            self.legacy.fingerprint(doc) != rows[doc_id]['hash_texto']
            for doc_id, doc in self.docs.items()
        ):
            raise SystemExit('El corpus y FAISS no coinciden. Vuelve a ejecutar: 06_indice_y_busqueda_rag.py index')
        self.reverse_faiss_ids = {r['faiss_id']: did for did, r in rows.items()}
        if len(self.reverse_faiss_ids) != len(rows):
            raise SystemExit('Colision de IDs en FAISS; reconstruye el indice.')
        print('Cargando modelo de embeddings (una sola vez)...')
        self.embedder = SentenceTransformer(self.manifest['modelo'], device=args.dispositivo)
        if self.embedder.get_sentence_embedding_dimension() != self.index.d:
            raise SystemExit('Dimension del modelo incompatible con indice FAISS.')
        self.reranker = None
        if not args.sin_rerank:
            print('Cargando Cross-Encoder (una sola vez)...')
            self.reranker = CrossEncoder(args.modelo_rerank, device=args.dispositivo)
        self.bm25 = None
        self.doc_order: list[str] = []
        self.bm25_cache_info: dict[str, Any] = {}
        if args.modo in ('hibrido', 'ambos'):
            self._prepare_bm25_cache()
        self.cx = self.legacy.connect_read_only(args.db) if args.db else None

    def close(self):
        if self.cx is not None:
            self.cx.close()

    def _prepare_bm25_cache(self):
        """Tokeniza solo registros nuevos/modificados; evita pickle no confiable."""
        from rank_bm25 import BM25Okapi
        cache = self.args.bm25_cache
        prior: dict[str, dict] = {}
        if cache.is_file():
            try:
                with cache.open('r', encoding='utf-8') as f:
                    for line in f:
                        if line.strip():
                            item = json.loads(line)
                            if {'id', 'hash_texto', 'tokens'} <= item.keys():
                                prior[item['id']] = item
            except (ValueError, OSError, KeyError, TypeError):
                prior = {}
        self.doc_order = sorted(self.docs)
        saved = []
        new_count = 0
        for did in self.doc_order:
            doc = self.docs[did]
            fp = self.legacy.fingerprint(doc)
            old = prior.get(did)
            if old is not None and old['hash_texto'] == fp and isinstance(old['tokens'], list):
                tokens = old['tokens']
            else:
                tokens = tokenizar(doc['texto'])
                new_count += 1
            saved.append({'id': did, 'hash_texto': fp, 'tokens': tokens})
        cache.parent.mkdir(parents=True, exist_ok=True)
        if new_count or len(prior) != len(saved) or not cache.exists():
            temp = cache.with_suffix(cache.suffix + '.tmp')
            with temp.open('w', encoding='utf-8') as f:
                for item in saved:
                    f.write(json.dumps(item, ensure_ascii=False) + '\n')
            os.replace(temp, cache)
        self.bm25 = BM25Okapi([rec['tokens'] for rec in saved])
        self.bm25_cache_info = {
            'total': len(saved), 'nuevos_o_modificados': new_count,
            'eliminados': len(set(prior) - set(self.docs)), 'cache': str(cache)
        }
        print(f"BM25: {len(saved)} documentos, {new_count} tokenizaciones nuevas/cambiadas.")

    def faiss_hits(self, vector, tipo: str, cuantos: int):
        if tipo == 'todos':
            size = min(self.index.ntotal, cuantos)
        else:
            # Filtro posterior: la busqueda exhaustiva por tipo garantiza recuperar top-k de ese tipo.
            size = self.index.ntotal
        start = time.perf_counter()
        values, ids = self.index.search(vector, size)
        duration = time.perf_counter() - start
        hits = []
        for cosine, fid in zip(values[0].tolist(), ids[0].tolist()):
            did = self.reverse_faiss_ids.get(fid)
            if did and (tipo == 'todos' or self.docs[did]['tipo'] == tipo):
                hits.append({'id': did, 'similitud_coseno': float(cosine)})
            if len(hits) == cuantos:
                break
        return hits, duration

    def bm25_hits(self, pregunta: str, tipo: str, cuantos: int):
        if self.bm25 is None:
            raise RuntimeError('BM25 no esta disponible en modo baseline.')
        inicio = time.perf_counter()
        query_tokens = tokenizar(pregunta)
        if not query_tokens:
            return [], time.perf_counter() - inicio
        scores = self.bm25.get_scores(query_tokens)
        # No rellenar ranking con resultados de puntuacion 0 y sin coincidencia lexical.
        ranks = sorted((i for i, score in enumerate(scores)
                        if score > 0 and (tipo == 'todos' or self.docs[self.doc_order[i]]['tipo'] == tipo)),
                       key=lambda idx: (-float(scores[idx]), self.doc_order[idx]))
        hits = [{'id': self.doc_order[i], 'score_bm25': float(scores[i])}
                for i in ranks[:cuantos]]
        return hits, time.perf_counter() - inicio

    def _ranker(self, pregunta: str, candidatos: list[dict]) -> tuple[list[dict], float]:
        inicio = time.perf_counter()
        if not candidatos or self.reranker is None:
            return candidatos, 0.0
        pairs = [(pregunta, self.docs[item['id']]['texto']) for item in candidatos]
        raw_scores = self.reranker.predict(pairs, batch_size=self.args.batch_rerank,
                                           show_progress_bar=False)
        scores = self.np.asarray(raw_scores, dtype=self.np.float64).reshape(-1)
        if len(scores) != len(candidatos):
            raise RuntimeError('El reranker devolvio un numero inesperado de scores.')
        result = [dict(item, score_rerank=float(score)) for item, score in zip(candidatos, scores)]
        result.sort(key=lambda item: (-item['score_rerank'], item['id']))
        return result, time.perf_counter() - inicio

    def buscar(self, pregunta: str, tipo: str = 'todos', modos: str | None = None) -> dict:
        """La carga inicial de modelos NO entra en tiempos; mismos candidatos y modelos."""
        modos = modos or self.args.modo
        if not pregunta or not pregunta.strip():
            raise ValueError('Consulta vacia')
        t0 = time.perf_counter()
        ini = time.perf_counter()
        vec = self.np.asarray(self.embedder.encode([pregunta], normalize_embeddings=True),
                              dtype=self.np.float32)
        embedding_s = time.perf_counter() - ini
        n = self.args.candidatos
        # Compartimos el retriever vectorial; cada alternativa rerankea sus propios candidatos.
        hits_faiss, faiss_s = self.faiss_hits(vec, tipo, n)
        faiss_map = {row['id']: (row, rank) for rank, row in enumerate(hits_faiss, 1)}
        results: dict[str, dict] = {}

        if modos in ('baseline', 'ambos'):
            candidatos = [dict(h, rango_faiss=i) for i, h in enumerate(hits_faiss, 1)]
            ranked, rerank_s = self._ranker(pregunta, candidatos)
            results['baseline'] = {
                'resultados': self._render(ranked[:self.args.top_k]),
                'latencia_s': round(embedding_s + faiss_s + rerank_s, 5),
                'etapas_s': {'embedding': round(embedding_s, 5), 'faiss': round(faiss_s, 5),
                             'bm25': 0, 'rrf': 0, 'rerank': round(rerank_s, 5)},
                'candidatos_rerank': len(candidatos)
            }

        if modos in ('hibrido', 'ambos'):
            hits_bm25, bm25_s = self.bm25_hits(pregunta, tipo, n)
            ini = time.perf_counter()
            bm25_map = {h['id']: (h, i) for i, h in enumerate(hits_bm25, 1)}
            combined = fusion_rrf([[h['id'] for h in hits_faiss],
                                   [h['id'] for h in hits_bm25]], self.args.rrf_k)
            ordered = sorted(combined, key=lambda did:
                             (-combined[did], faiss_map.get(did, ({}, 10**9))[1],
                              bm25_map.get(did, ({}, 10**9))[1], did))[:n]
            candidatos = []
            for did in ordered:
                row = {'id': did, 'score_rrf': round(combined[did], 9)}
                if did in faiss_map:
                    row.update(faiss_map[did][0])
                    row['rango_faiss'] = faiss_map[did][1]
                if did in bm25_map:
                    row['score_bm25'] = bm25_map[did][0]['score_bm25']
                    row['rango_bm25'] = bm25_map[did][1]
                candidatos.append(row)
            rrf_s = time.perf_counter() - ini
            ranked, rerank_s = self._ranker(pregunta, candidatos)
            results['hibrido'] = {
                'resultados': self._render(ranked[:self.args.top_k]),
                'latencia_s': round(embedding_s + faiss_s + bm25_s + rrf_s + rerank_s, 5),
                'etapas_s': {'embedding': round(embedding_s, 5), 'faiss': round(faiss_s, 5),
                             'bm25': round(bm25_s, 5), 'rrf': round(rrf_s, 5),
                             'rerank': round(rerank_s, 5)},
                'candidatos_rerank': len(candidatos)
            }
        return {'consulta': pregunta, 'tipo_filtrado': tipo, 'fecha_utc': utc_now(),
                'modelo_embeddings': self.manifest['modelo'],
                'modelo_reranker': None if self.reranker is None else self.args.modelo_rerank,
                'configuracion': {'candidatos_por_retriever': n,
                                  'candidatos_al_reranker': n, 'top_k': self.args.top_k,
                                  'rrf_k': self.args.rrf_k},
                'modos': results,
                'tiempo_total_compartido_s': round(time.perf_counter()-t0, 5),
                'nota': 'Las latencias de cada modo excluyen carga de modelos. '
                        'Si se ejecutan ambos, comparten embedding y FAISS, '
                        'pero realizan reranking por separado. No es un benchmark de concurrencia.'}

    def _render(self, hits: list[dict]) -> list[dict]:
        records = []
        for position, h in enumerate(hits, 1):
            doc = self.docs[h['id']]
            item = {key: value for key, value in doc.items() if key != 'texto'}
            item['posicion'] = position
            for score_key in ['similitud_coseno', 'score_bm25', 'score_rrf', 'score_rerank']:
                item[score_key] = round(h[score_key], 6) if h.get(score_key) is not None else None
            item['rango_faiss'] = h.get('rango_faiss')
            item['rango_bm25'] = h.get('rango_bm25')
            item.update(self.legacy.details_of_document(self.cx, doc))
            records.append(item)
        return records


def parse_questions(path: Path, n_max: int | None = None) -> list[dict]:
    if not path.is_file():
        raise SystemExit(f'No existe el archivo de consultas: {path}')
    questions: list[dict] = []
    seen = set()
    with path.open('r', encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or not {'query_id', 'pregunta'} <= set(reader.fieldnames):
            raise SystemExit('El CSV de consultas necesita columnas query_id,pregunta (y tipo opcional).')
        for row in reader:
            qid = (row['query_id'] or '').strip()
            query = (row['pregunta'] or '').strip()
            tipo = (row.get('tipo') or 'todos').strip()
            if not qid or not query or qid in seen or tipo not in {'todos','tesis','publicacion','proyecto'}:
                raise SystemExit(f'Consulta duplicada/invalida en {path}: {row}')
            seen.add(qid)
            questions.append({'query_id': qid, 'pregunta': query, 'tipo': tipo})
            if n_max and len(questions) == n_max:
                break
    if not questions:
        raise SystemExit('No hay consultas en el archivo.')
    return questions


def command_search(args):
    eng = RAGEngine(args)
    try:
        result = eng.buscar(args.pregunta, args.tipo)
        write_json(args.output, result)
        print('\nPREGUNTA:', args.pregunta)
        for mode, group in result['modos'].items():
            print(f'\n== {mode.upper()} ==   {group["latencia_s"]:.3f} s (sin carga de modelos)')
            for d in group['resultados']:
                score = f"rerank={d['score_rerank']:.4f}" if d['score_rerank'] is not None else 'sin rerank'
                print(f"{d['posicion']}. {d['titulo']} [{d['tipo']}] ({score})")
                print('   ', d['url'])
        print('\nResultado JSON:', args.output)
    finally:
        eng.close()


def command_batch(args):
    questions = parse_questions(args.consultas, args.max_consultas)
    if args.top_k < args.pool_k:
        # Procesar el mayor k para poder anotar Recall@10 y Precision@5.
        args.top_k = args.pool_k
    engine = RAGEngine(args)
    records: list[dict] = []
    latencies: list[dict] = []
    pool: dict[tuple[str, str], dict] = {}
    try:
        for num, q in enumerate(questions, 1):
            output = engine.buscar(q['pregunta'], q['tipo'])
            print(f'[{num}/{len(questions)}] {q["query_id"]}: {q["pregunta"][:70]}')
            for mode, group in output['modos'].items():
                latencies.append({'query_id': q['query_id'], 'modo': mode,
                                  'latencia_s': group['latencia_s'],
                                  **{name + '_s': val for name, val in group['etapas_s'].items()},
                                  'candidatos_rerank': group['candidatos_rerank']})
                for item in group['resultados']:
                    row = {
                        'query_id': q['query_id'], 'pregunta': q['pregunta'], 'tipo_consulta': q['tipo'],
                        'modo': mode, 'posicion': item['posicion'], 'doc_id': item['id'],
                        'tipo_documento': item['tipo'], 'titulo': item['titulo'],
                        'url': item['url'], 'fuente': item['fuente'],
                        'similitud_coseno': item['similitud_coseno'],
                        'score_bm25': item['score_bm25'], 'score_rrf': item['score_rrf'],
                        'score_rerank': item['score_rerank'],
                    }
                    records.append(row)
                    key = (q['query_id'], item['id'])
                    if item['posicion'] <= args.pool_k and key not in pool:
                        pool[key] = {'query_id': q['query_id'], 'pregunta': q['pregunta'],
                                     'doc_id': item['id'], 'tipo_documento': item['tipo'],
                                     'titulo': item['titulo'], 'url': item['url'],
                                     'fuente': item['fuente'], 'relevancia': '', 'comentario': ''}
    finally:
        engine.close()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cols_resultados = ['query_id', 'pregunta', 'tipo_consulta', 'modo', 'posicion', 'doc_id',
                       'tipo_documento', 'titulo', 'fuente', 'url', 'similitud_coseno',
                       'score_bm25', 'score_rrf', 'score_rerank']
    write_csv(args.out_dir/'resultados_por_consulta.csv', records, cols_resultados)
    cols_latencias = ['query_id','modo','latencia_s','embedding_s','faiss_s',
                      'bm25_s','rrf_s','rerank_s','candidatos_rerank']
    write_csv(args.out_dir/'latencias_por_consulta.csv', latencies, cols_latencias)
    cols_pool = ['query_id','pregunta','doc_id','tipo_documento','titulo','fuente','url',
                 'relevancia','comentario']
    write_csv(args.out_dir/'juicios_para_etiquetar.csv',
              sorted(pool.values(), key=lambda r: (r['query_id'], r['titulo'])), cols_pool)
    summary: dict[str, dict] = {}
    for mode in ['baseline','hibrido']:
        times = [float(r['latencia_s']) for r in latencies if r['modo'] == mode]
        if times:
            summary[mode] = {'consultas': len(times), 'media_s': round(statistics.mean(times), 4),
                             'mediana_s': round(statistics.median(times), 4),
                             'max_s': round(max(times), 4)}
    write_json(args.out_dir/'resumen_lote.json', {
        'fecha_utc': utc_now(), 'consultas': len(questions),
        'configuracion': {'modo': args.modo, 'candidatos_por_retriever': args.candidatos,
                          'top_k_exportados': args.top_k, 'pool_k': args.pool_k,
                          'rrf_k': args.rrf_k, 'sin_rerank': args.sin_rerank},
        'modelo_embeddings': engine.manifest['modelo'],
        'modelo_rerank': None if args.sin_rerank else args.modelo_rerank,
        'cache_bm25': engine.bm25_cache_info,
        'latencias': summary,
        'evaluacion_relevancia': 'PENDIENTE: completar juicios_para_etiquetar.csv con 0, 1 o 2.'
    })
    print('\nResultados:', args.out_dir.resolve())
    print('Etiqueta cada fila de juicios_para_etiquetar.csv (0, 1 o 2).')
    print('Despues ejecuta: python 08_evaluar_rag.py --dir', args.out_dir)


def make_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest='accion', required=True)
    for action in ('search', 'lote'):
        p = sp.add_parser(action)
        p.add_argument('--corpus', type=Path, default=Path('rag_data/documentos_rag.jsonl'))
        p.add_argument('--index-dir', type=Path, default=Path('rag_data/indice'))
        p.add_argument('--bm25-cache', type=Path, default=Path('rag_data/bm25_tokens.jsonl'))
        p.add_argument('--db', type=Path, default=Path('catalogo_cris/nlp3_catalogo.sqlite3'))
        p.add_argument('--modo', choices=['baseline','hibrido','ambos'], default='ambos')
        p.add_argument('--tipo', choices=['todos','tesis','publicacion','proyecto'], default='todos')
        p.add_argument('--candidatos', type=int, default=15)
        p.add_argument('--top-k', type=int, default=5)
        p.add_argument('--rrf-k', type=int, default=60)
        p.add_argument('--batch-rerank', type=int, default=8)
        p.add_argument('--modelo-rerank', default=DEFAULT_RERANK)
        p.add_argument('--sin-rerank', action='store_true')
        p.add_argument('--dispositivo', choices=['cpu','cuda'], default='cpu')
        if action == 'search':
            p.add_argument('--pregunta', required=True)
            p.add_argument('--output', type=Path, default=Path('rag_data/comparacion_ultima.json'))
            p.set_defaults(func=command_search)
        else:
            p.add_argument('--consultas', type=Path, default=Path('evaluacion/consultas_ejemplo.csv'))
            p.add_argument('--max-consultas', type=int)
            p.add_argument('--pool-k', type=int, default=10)
            p.add_argument('--out-dir', type=Path, default=Path('evaluacion/resultados'))
            p.set_defaults(func=command_batch)
    return ap


def main():
    ap = make_parser()
    args = ap.parse_args()
    if args.candidatos < 1 or args.top_k < 1 or args.rrf_k < 1 or args.batch_rerank < 1:
        ap.error('candidatos, top-k, rrf-k y batch-rerank deben ser positivos')
    if args.candidatos < args.top_k:
        ap.error('--candidatos debe ser >= --top-k')
    if args.accion == 'lote':
        if args.pool_k < 1 or args.candidatos < args.pool_k:
            ap.error('--pool-k debe estar entre 1 y --candidatos')
        if args.max_consultas is not None and args.max_consultas < 1:
            ap.error('--max-consultas debe ser positivo')
    args.func(args)


if __name__ == '__main__':
    main()
