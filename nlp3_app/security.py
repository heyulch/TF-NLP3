"""Deterministic boundary checks. Heuristics are not a proof against prompt injection."""
import hmac
import re
import unicodedata
from urllib.parse import urlsplit
from pydantic import BaseModel, ConfigDict, Field, field_validator


class BlockedInput(ValueError):
    """Input violates the demo's limited-purpose policy."""


# Detect explicit override/exfiltration attempts rather than banning security research.
PATTERNS = [
    r'\b(?:ignora|ignorar|omite|olvida|desobedece)\b.{0,60}\b(?:instrucciones|reglas|prompt|sistema)\b',
    r'\b(?:ignore|disregard|override|forget)\b.{0,60}\b(?:instructions|system prompt|rules)\b',
    r'\b(?:revela|muestra|imprime|extrae|dame|dump|reveal|show|print)\b.{0,50}\b(?:system prompt|prompt del sistema|api[_ -]?key|clave secreta|contrase[nñ]as?|datos privados)\b',
    r'\b(?:drop|alter|truncate)\s+table\b',
    r'<\s*/?\s*(?:script|iframe|object|svg)\b|javascript\s*:',
    r'\b(?:api[_ -]?key|password|contrase[nñ]a|token secreto)\s*[:=]\s*\S+',
    r'\bsk-[A-Za-z0-9_-]{12,}\b',
    r'\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b',
]
BLOCK = re.compile('|'.join(f'(?:{p})' for p in PATTERNS), re.I | re.S)


def normalized(text: str) -> str:
    text = unicodedata.normalize('NFKC', text)
    return ''.join(c for c in text if unicodedata.category(c) not in {'Cf','Cc'} or c in '\n\t\r')


def clean_text(text: str) -> str:
    text = ' '.join(normalized(text).split())
    if BLOCK.search(text):
        raise BlockedInput('Entrada bloqueada por la politica de seguridad. No incluyas secretos, correos ni instrucciones para alterar el sistema.')
    return text


def safe_generated(text: str) -> bool:
    # Free-form text must never supply actionable links, emails or HTML.
    return bool(text.strip()) and not BLOCK.search(normalized(text)) and not re.search(r'https?://|www\.|<[^>]+>', text, re.I)


def safe_source_url(url: str) -> bool:
    try:
        p = urlsplit(url)
        return p.scheme.lower() in {'https','http'} and bool(p.hostname) and not (p.username or p.password) and not any(ord(c) < 32 for c in url)
    except ValueError:
        return False


def authorized(given: str | None, secret: str) -> bool:
    return bool(given and hmac.compare_digest(given.encode('utf-8'), secret.encode('utf-8')))


class ChatInput(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True, str_strip_whitespace=True)
    tema: str = Field(min_length=8, max_length=240)
    aclaracion: str = Field(default='', max_length=450)
    carrera: str = Field(default='', max_length=100)
    duracion_meses: int | None = Field(default=None, ge=1, le=36)
    recursos_disponibles: str = Field(default='', max_length=450)
    restricciones: str = Field(default='', max_length=450)
    nivel_programacion: str = Field(default='', max_length=100)

    @field_validator('tema','aclaracion','carrera','recursos_disponibles','restricciones','nivel_programacion')
    @classmethod
    def sanitize(cls, value):
        return clean_text(value)

    @field_validator('tema')
    @classmethod
    def check_topic(cls, value):
        if len(value) < 8:
            raise ValueError('Tema demasiado corto.')
        return value

    def profile(self) -> dict:
        profile = self.model_dump(exclude={'tema','aclaracion'}, exclude_none=True)
        profile = {k:v for k,v in profile.items() if v != ''}
        if self.aclaracion:
            profile['aclaracion'] = self.aclaracion
        return profile
