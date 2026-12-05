"""Conservative grouping of similar metadata; never merge database records."""
import re
import unicodedata
from collections.abc import Callable


def norm(s: str) -> str:
    s = unicodedata.normalize('NFKD', str(s or '').casefold())
    return ' '.join(re.findall(r'\w+', ''.join(c for c in s if not unicodedata.combining(c))))


def tokens(s: str) -> set[str]:
    stop = {'de','del','la','el','los','las','un','una','para','por','con','en','y','of','the','a','an','for','and','in','with','using','based','on','to','development','desarrollo','diseno','design','sistema','system'}
    return {t for t in norm(s).split() if t not in stop and len(t) > 2}


def jaccard(a: str,b: str) -> float:
    x,y=tokens(a),tokens(b)
    return len(x & y)/len(x | y) if x or y else 0.


def group_sources(docs: list[dict], encode: Callable, max_context: int, cosine: float, overlap: float):
    """Same title, or high semantic similarity AND lexical overlap, forms a context group.
    This is heuristic metadata redundancy, not evidence of a shared thesis/article identity.
    """
    if not docs:
        return [], []
    titles = [str(d['titulo']) for d in docs]
    vectors = encode(titles) if len(docs)>1 else None
    groups = []
    for i, doc in enumerate(docs):
        match = None
        for g in groups:
            j = g['index']
            sim = float(vectors[i] @ vectors[j]) if vectors is not None else 0.
            exact = norm(titles[i]) == norm(titles[j]) and bool(norm(titles[i]))
            if exact or (sim >= cosine and jaccard(titles[i],titles[j]) >= overlap):
                match = g
                g['miembros'].append({'id': doc['id'], 'titulo': doc['titulo'], 'url': doc['url'], 'tipo': doc.get('tipo'), 'similitud_titulo': round(sim,5), 'criterio': 'titulo_equivalente' if exact else 'similitud_semantica_y_lexica'})
                break
        if match is None:
            groups.append({'index':i, 'representante': {'id':doc['id'],'titulo':doc['titulo'],'url':doc['url'],'tipo':doc.get('tipo')}, 'miembros':[]})
    chosen = [docs[g['index']] for g in groups[:max_context]]
    result = [{k:v for k,v in g.items() if k!='index'} | {'en_contexto': idx<max_context} for idx,g in enumerate(groups)]
    return chosen, result
