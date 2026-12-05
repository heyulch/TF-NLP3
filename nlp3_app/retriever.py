 
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace


class AcademicRetriever:
    def __init__(self, project_dir: Path, corpus: Path, index_dir: Path,
                 database: Path, top_k: int = 5, candidates: int = 15,
                 device: str = 'cpu'):
        project_dir = project_dir.resolve()
        rag_script = project_dir / '07_rag_hibrido.py'
        for required in (rag_script, project_dir / '06_indice_y_busqueda_rag.py',
                         project_dir / 'rag_hibrido_core.py', corpus, database,
                         index_dir / 'indice.faiss', index_dir / 'manifest.json'):
            if not required.is_file():
                raise FileNotFoundError(f'No existe {required}. Verifica tu RAG de la fase anterior.')
        if str(project_dir) not in sys.path:
            sys.path.insert(0, str(project_dir))
        spec = importlib.util.spec_from_file_location('nlp3_agente1_rag07', rag_script)
        if spec is None or spec.loader is None:
            raise RuntimeError(f'No fue posible importar el RAG: {rag_script}')
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        args = SimpleNamespace(
            corpus=corpus, index_dir=index_dir, db=database,
            modo='baseline', dispositivo=device, sin_rerank=False,
            candidatos=candidates, top_k=top_k, rrf_k=60,
            batch_rerank=8, modelo_rerank=mod.DEFAULT_RERANK,
        )
        self.engine = mod.RAGEngine(args)
        self.embedding_model = self.engine.manifest['modelo']
        self.reranker_model = mod.DEFAULT_RERANK

    def buscar_antecedentes(self, consulta: str) -> tuple[list[dict], dict]:
        result = self.engine.buscar(consulta, tipo='todos', modos='baseline')
        part = result['modos']['baseline']
        return part['resultados'], {
            'consulta': consulta, 'latencia_s': part['latencia_s'],
            'etapas_s': part['etapas_s'], 'candidatos_rerank': part['candidatos_rerank'],
        }

    def close(self) -> None:
        self.engine.close()

    def __enter__(self):
        return self

    def __exit__(self, _type, _value, _trace):
        self.close()
