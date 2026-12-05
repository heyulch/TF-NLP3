"""Validated configuration; secrets are read from environment, not the JSON file."""
from pathlib import Path
from pydantic import BaseModel, ConfigDict, Field, model_validator


class Settings(BaseModel):
    model_config = ConfigDict(extra='forbid')
    modelo_llm: str = 'qwen2.5:7b'
    ollama_url: str = 'http://127.0.0.1:11434/v1'
    corpus: Path = Path('rag_data/documentos_rag.jsonl')
    indice: Path = Path('rag_data/indice')
    base_datos: Path = Path('catalogo_cris/nlp3_catalogo.sqlite3')
    dispositivo_rag: str = 'cpu'
    candidatos_rerank: int = Field(15, ge=1, le=50)
    resultados_preagrupacion: int = Field(8, ge=1, le=15)
    max_fuentes_contexto: int = Field(5, ge=1, le=8)
    similitud_agrupacion: float = Field(.90, ge=.8, le=1)
    solapamiento_lexico: float = Field(.45, ge=.2, le=1)
    max_propuestas: int = Field(2, ge=1, le=3)
    max_tokens_agente1: int = Field(1200, ge=300, le=2500)
    max_tokens_agente2: int = Field(1600, ge=300, le=2500)
    temperatura: float = Field(.2, ge=0, le=1)
    timeout_llm_s: int = Field(180, ge=10, le=300)
    max_body_bytes: int = Field(8192, ge=2048, le=32768)
    peticiones_por_minuto: int = Field(6, ge=1, le=60)
    archivo_auditoria: Path = Path('logs/nlp3_auditoria.jsonl')
    log_level: str = 'INFO'

    @model_validator(mode='after')
    def check(self):
        if self.ollama_url.rstrip('/') not in {'http://127.0.0.1:11434/v1', 'http://localhost:11434/v1'}:
            raise ValueError('Este prototipo solo admite Ollama en loopback.')
        if not self.max_fuentes_contexto <= self.resultados_preagrupacion <= self.candidatos_rerank:
            raise ValueError('Se requiere max_fuentes <= resultados_preagrupacion <= candidatos.')
        if self.dispositivo_rag not in {'cpu', 'cuda'} or self.log_level not in {'DEBUG','INFO','WARNING','ERROR'}:
            raise ValueError('Configuracion de dispositivo o logging no valida.')
        return self


def load_settings(root: Path) -> Settings:
    return Settings.model_validate_json((root / 'config_nlp3.json').read_text(encoding='utf-8-sig'))
