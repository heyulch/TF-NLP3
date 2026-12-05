#!/usr/bin/env python3
"""Indexa un corpus JSONL con FAISS, y recupera antecedentes con reranking opcional.

Acciones:
  python 06_indice_y_busqueda_rag.py index --corpus rag_data/documentos_rag.jsonl
  python 06_indice_y_busqueda_rag.py search --corpus rag_data/documentos_rag.jsonl \
      --db catalogo_cris/nlp3_catalogo.sqlite3 --pregunta "robótica médica"

Solo lectura de SQLite; no genera texto con LLM. Indexacion incremental:
recalcula embeddings exclusivamente de documentos nuevos o cuyo texto cambio.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import time

DEFAULT_MODEL = 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'
DEFAULT_RERANKER = 'cross-encoder/mmarco-mMiniLMv2-L12-H384-v1'


def stamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def load_corpus(path: Path) -> dict[str, dict]:
    if not path.is_file():
        raise SystemExit(f'No existe el corpus: {path}. Ejecuta primero 05_preparar_corpus_rag.py.')
    rows = {}
    with path.open('r', encoding='utf-8-sig') as f:
        for line_number, line in enumerate(f, 1):
            if not line.strip():
                continue
            d = json.loads(line)
            if not d.get('id') or not d.get('texto'):
                raise ValueError(f'Registro invalido en linea {line_number}')
            if d['id'] in rows:
                raise ValueError(f'ID duplicado en corpus: {d["id"]}')
            rows[d['id']] = d
    if not rows:
        raise SystemExit('El corpus esta vacio. Nada que indexar.')
    return rows


def stable_faiss_id(document_id: str) -> int:
    # ID positivo estable en un int64. Colisiones se comprueban antes de indexar.
    raw = hashlib.sha256(document_id.encode('utf-8')).digest()
    value = int.from_bytes(raw[:8], 'little') & ((1 << 63) - 1)
    return value if value else 1


def fingerprint(doc: dict) -> str:
    return hashlib.sha256(doc['texto'].encode('utf-8')).hexdigest()


def manifest_path(index_dir: Path) -> Path:
    return index_dir / 'manifest.json'


def faiss_path(index_dir: Path) -> Path:
    return index_dir / 'indice.faiss'


def atomic_json(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    os.replace(tmp, path)


def index_cmd(args) -> None:
    import faiss
    import numpy as np
    from sentence_transformers import SentenceTransformer

    docs = load_corpus(args.corpus)
    args.index_dir.mkdir(parents=True, exist_ok=True)
    existing = None
    index = None
    if not args.reconstruir and manifest_path(args.index_dir).is_file() and faiss_path(args.index_dir).is_file():
        existing = json.loads(manifest_path(args.index_dir).read_text(encoding='utf-8'))
        if existing.get('modelo') != args.modelo:
            print('Modelo de embeddings cambiado; se reconstruira el indice.')
            existing = None
        else:
            index = faiss.read_index(str(faiss_path(args.index_dir)))
            if index.ntotal != len(existing.get('documentos', {})):
                print('Indice y manifiesto no coinciden; se reconstruira el indice.')
                existing, index = None, None

    model = SentenceTransformer(args.modelo, device=args.dispositivo)
    dim = model.get_sentence_embedding_dimension()
    if not isinstance(dim, int) or dim < 1:
        raise RuntimeError('El modelo de embeddings no informo una dimension valida.')
    if index is None or index.d != dim:
        index = faiss.IndexIDMap2(faiss.IndexFlatIP(dim))
        existing = None
    old = existing.get('documentos', {}) if existing else {}
    new_manifest_rows = {}
    used_faiss_ids = set()
    for doc_id in docs:
        vid = stable_faiss_id(doc_id)
        if vid in used_faiss_ids:
            raise RuntimeError('Colision en identificadores FAISS; abortado sin escribir.')
        used_faiss_ids.add(vid)
        new_manifest_rows[doc_id] = {'faiss_id': vid, 'hash_texto': fingerprint(docs[doc_id])}

    removed = [doc_id for doc_id in old if doc_id not in new_manifest_rows]
    changed = [doc_id for doc_id in new_manifest_rows
               if doc_id not in old or old[doc_id] != new_manifest_rows[doc_id]]
    to_remove = [old[doc_id]['faiss_id'] for doc_id in set(removed) | (set(changed) & set(old))]
    if to_remove:
        index.remove_ids(np.asarray(to_remove, dtype=np.int64))

    t0 = time.perf_counter()
    for start in range(0, len(changed), args.batch):
        batch_ids = changed[start:start + args.batch]
        texts = [docs[doc_id]['texto'] for doc_id in batch_ids]
        vectors = np.asarray(model.encode(texts, batch_size=args.batch, show_progress_bar=False,
                                          normalize_embeddings=True), dtype=np.float32)
        ids = np.asarray([new_manifest_rows[k]['faiss_id'] for k in batch_ids], dtype=np.int64)
        index.add_with_ids(vectors, ids)
        print(f'Embeddings procesados: {min(start + args.batch, len(changed))}/{len(changed)}', end='\r')
    if changed:
        print('')
    if index.ntotal != len(new_manifest_rows):
        raise RuntimeError('Inconsistencia: el indice no contiene el total esperado de documentos.')

    manifest = {'version': 1, 'modelo': args.modelo, 'dimension': dim,
                'total': len(new_manifest_rows), 'fecha_utc': stamp(),
                'documentos': new_manifest_rows}
    tmp_index = faiss_path(args.index_dir).with_suffix('.faiss.tmp')
    faiss.write_index(index, str(tmp_index))
    os.replace(tmp_index, faiss_path(args.index_dir))
    atomic_json(manifest_path(args.index_dir), manifest)
    print(json.dumps({'indice': str(faiss_path(args.index_dir)),
                      'documentos_totales': len(docs), 'nuevos_o_modificados': len(changed),
                      'eliminados': len(removed), 'sin_cambios': len(docs)-len(changed),
                      'modelo': args.modelo, 'segundos': round(time.perf_counter()-t0, 2)},
                     ensure_ascii=False, indent=2))


def connect_read_only(path: Path) -> sqlite3.Connection | None:
    if path is None:
        return None
    if not path.is_file():
        raise SystemExit('No existe SQLite para las relaciones de autores/asesores: ' + str(path))
    cx = sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)
    cx.row_factory = sqlite3.Row
    return cx


def has_table(cx: sqlite3.Connection, name: str) -> bool:
    return cx.execute("SELECT 1 FROM sqlite_master WHERE type IN ('table','view') AND name=?", (name,)).fetchone() is not None


def details_of_document(cx: sqlite3.Connection | None, doc: dict) -> dict:
    result = {'autores': [], 'asesores': [], 'investigadores_relacionados': []}
    if cx is None:
        return result
    if doc['tipo'] == 'tesis':
        if has_table(cx, 'tesis_personas'):
            rows = cx.execute('''SELECT tp.rol,tp.nombre_dspace,tp.estado_vinculo,tp.validado,
                         p.nombre AS nombre_cris,p.correo_publico,p.url_publica AS url_cris
                         FROM tesis_personas tp
                         LEFT JOIN personas p ON tp.persona_id=p.id AND tp.validado=1
                         WHERE tp.tesis_id=? ORDER BY tp.rol,tp.posicion''', (doc['id'],))
            for r in rows:
                name = r['nombre_dspace']
                item = {'nombre': name, 'evidencia': 'metadato de tesis DSpace'}
                if r['validado'] and r['nombre_cris']:
                    item['perfil_cris_validado'] = r['nombre_cris']
                    if r['correo_publico']:
                        item['correo_publico'] = r['correo_publico']
                    if r['url_cris']:
                        item['perfil_url'] = r['url_cris']
                key = 'asesores' if r['rol'] == 'asesor' else 'autores'
                result[key].append(item)
        else:
            row = cx.execute('SELECT autores,asesores FROM tesis WHERE id=?', (doc['id'],)).fetchone()
            if row:
                for column, key in [('autores', 'autores'), ('asesores', 'asesores')]:
                    for name in (row[column] or '').replace('|', ';').split(';'):
                        name = name.strip()
                        if name:
                            result[key].append({'nombre': name, 'evidencia': 'metadato de tesis DSpace'})
    elif doc['tipo'] == 'publicacion' and has_table(cx, 'autores_publicacion'):
        rows = cx.execute('''SELECT a.nombre,a.persona_id,a.estado_vinculo,
                       p.nombre AS nombre_cris,p.unidad
                       FROM autores_publicacion a
                       LEFT JOIN personas p ON p.id=a.persona_id
                       WHERE a.publicacion_id=? ORDER BY a.posicion''', (doc['id'],))
        for row in rows:
            result['autores'].append({'nombre': row['nombre'],
                                      'evidencia': 'autor de la publicacion'})
            if row['persona_id'] and row['nombre_cris']:
                result['investigadores_relacionados'].append({
                    'nombre': row['nombre_cris'], 'unidad': row['unidad'],
                    'estado': 'coincidencia por nombre, NO validada como identidad ni como asesor'
                })
    return result


def rerank_search(args) -> None:
    import faiss
    import numpy as np
    from sentence_transformers import SentenceTransformer

    t0 = time.perf_counter()
    corpus = load_corpus(args.corpus)
    if not (faiss_path(args.index_dir).is_file() and manifest_path(args.index_dir).is_file()):
        raise SystemExit('Indice inexistente. Ejecuta antes la accion index.')
    manifest = json.loads(manifest_path(args.index_dir).read_text(encoding='utf-8'))
    index = faiss.read_index(str(faiss_path(args.index_dir)))
    if len(manifest.get('documentos', {})) != index.ntotal:
        raise SystemExit('Indice inconsistente. Vuelve a indexar el corpus.')
    # Evita servir metadatos nuevos sobre embeddings antiguos.
    if set(corpus) != set(manifest['documentos']) or any(
        fingerprint(doc) != manifest['documentos'][doc_id]['hash_texto']
        for doc_id, doc in corpus.items()
    ):
        raise SystemExit('El corpus cambio despues de indexar. Ejecuta de nuevo la accion index.')
    model = SentenceTransformer(manifest['modelo'], device=args.dispositivo)
    vector = np.asarray(model.encode([args.pregunta], normalize_embeddings=True), dtype=np.float32)
    number = index.ntotal if args.tipo != 'todos' else min(index.ntotal, max(args.candidatos, args.top_k))
    scores, ids = index.search(vector, number)
    inverse = {r['faiss_id']: doc_id for doc_id, r in manifest['documentos'].items()}
    candidates = []
    for cosine, number_id in zip(scores[0].tolist(), ids[0].tolist()):
        doc_id = inverse.get(number_id)
        if not doc_id:
            continue
        doc = corpus[doc_id]
        if args.tipo != 'todos' and doc['tipo'] != args.tipo:
            continue
        candidates.append((doc, float(cosine)))
        if len(candidates) >= args.candidatos:
            break

    ranked = []
    if candidates and not args.sin_rerank:
        from sentence_transformers import CrossEncoder
        ranker = CrossEncoder(args.modelo_rerank, device=args.dispositivo)
        logits = np.asarray(ranker.predict([(args.pregunta, d['texto']) for d, _ in candidates],
                                          batch_size=8, show_progress_bar=False), dtype=np.float64).reshape(-1)
        ranked = [(d, cosine, float(score)) for (d, cosine), score in zip(candidates, logits)]
        ranked.sort(key=lambda x: x[2], reverse=True)
    else:
        ranked = [(d, cosine, None) for d, cosine in candidates]

    cx = connect_read_only(args.db)
    try:
        results = []
        for d, cosine, rerank_score in ranked[:args.top_k]:
            record = {k: v for k, v in d.items() if k != 'texto'}
            record['similitud_coseno'] = round(cosine, 5)
            record['score_rerank'] = round(rerank_score, 5) if rerank_score is not None else None
            record.update(details_of_document(cx, d))
            results.append(record)
    finally:
        if cx is not None:
            cx.close()
    payload = {'consulta': args.pregunta, 'tipo_filtrado': args.tipo,
               'modelo_embeddings': manifest['modelo'],
               'modelo_rerank': None if args.sin_rerank else args.modelo_rerank,
               'duracion_segundos': round(time.perf_counter() - t0, 3),
               'resultados': results,
               'advertencia': ('Autores y asesores proceden del trabajo recuperado. '
                               'Un autor no equivale a profesor. Las coincidencias nominales '
                               'con CRIS no prueban identidad; contactos solo con vinculo validado.')}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(args.output, payload)
    print('\nCONSULTA:', args.pregunta)
    print('Resultados:', len(results), '| Tiempo (incluida carga de modelos):',
          payload['duracion_segundos'], 's')
    for i, d in enumerate(results, 1):
        print(f'\n{i}. [{d["tipo"]}] {d["titulo"]}')
        print('   Fuente:', d['fuente'], '| Año:', d.get('anio') or 's/d',
              '| Coseno:', d['similitud_coseno'])
        if d['score_rerank'] is not None:
            print('   Score re-ranker:', d['score_rerank'])
        print('   URL:', d['url'])
        for label, key in [('Asesores de tesis', 'asesores'), ('Autores', 'autores')]:
            if d.get(key):
                print('   ' + label + ':', '; '.join(p['nombre'] for p in d[key][:15]))
        if d.get('investigadores_relacionados'):
            print('   CRIS (coincidencia nominal por revisar):',
                  '; '.join(p['nombre'] for p in d['investigadores_relacionados'][:10]))
    if args.output:
        print('\nResultado JSON:', args.output.resolve())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='accion', required=True)
    p1 = sub.add_parser('index', help='Construir o actualizar el indice FAISS')
    p1.add_argument('--corpus', type=Path, default=Path('rag_data/documentos_rag.jsonl'))
    p1.add_argument('--index-dir', type=Path, default=Path('rag_data/indice'))
    p1.add_argument('--modelo', default=DEFAULT_MODEL)
    p1.add_argument('--dispositivo', default='cpu', choices=['cpu', 'cuda'])
    p1.add_argument('--batch', type=int, default=32)
    p1.add_argument('--reconstruir', action='store_true')
    p1.set_defaults(func=index_cmd)
    p2 = sub.add_parser('search', help='Buscar tesis y publicaciones con retriever-reranker')
    p2.add_argument('--corpus', type=Path, default=Path('rag_data/documentos_rag.jsonl'))
    p2.add_argument('--index-dir', type=Path, default=Path('rag_data/indice'))
    p2.add_argument('--db', type=Path)
    p2.add_argument('--pregunta', required=True)
    p2.add_argument('--tipo', choices=['todos', 'publicacion', 'tesis', 'proyecto'], default='todos')
    p2.add_argument('--candidatos', type=int, default=15)
    p2.add_argument('--top-k', type=int, default=5)
    p2.add_argument('--sin-rerank', action='store_true')
    p2.add_argument('--modelo-rerank', default=DEFAULT_RERANKER)
    p2.add_argument('--dispositivo', default='cpu', choices=['cpu', 'cuda'])
    p2.add_argument('--output', type=Path, default=Path('rag_data/ultimo_resultado.json'))
    p2.set_defaults(func=rerank_search)
    args = ap.parse_args()
    if args.accion == 'index' and args.batch < 1:
        ap.error('--batch debe ser al menos 1')
    if args.accion == 'search' and (args.candidatos < 1 or args.top_k < 1):
        ap.error('--candidatos y --top-k deben ser positivos')
    args.func(args)


if __name__ == '__main__':
    main()
