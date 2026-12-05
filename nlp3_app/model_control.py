"""Explicit local Ollama warm-up and unloading, without changing inference prompts."""
import httpx
from .config import Settings


def control_ollama(settings: Settings, load: bool) -> None:
    """Load or unload the configured model using the documented native API.

    A finite keep-alive avoids pinning VRAM forever. Subsequent chat requests
    follow the Ollama server's configured retention policy.
    """
    base = settings.ollama_url.rstrip('/').removesuffix('/v1')
    with httpx.Client(base_url=base, timeout=settings.timeout_llm_s, trust_env=False) as client:
        response = client.post('/api/generate', json={
            'model': settings.modelo_llm, 'prompt': '', 'stream': False,
            'keep_alive': '5m' if load else 0,
        })
        response.raise_for_status()
        if response.json().get('done') is not True:
            raise RuntimeError('Ollama no confirmo la operacion de memoria.')
