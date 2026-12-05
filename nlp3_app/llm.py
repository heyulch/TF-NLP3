"""One bounded local Ollama request per role using its OpenAI-compatible API."""
import json
import time
import httpx
from .config import Settings


class LocalLLM:
    def __init__(self, settings: Settings):
        self.settings = settings
        # Explicitly ignore proxies from the environment for local inference.
        self.client = httpx.Client(base_url=settings.ollama_url.rstrip('/')+'/',timeout=settings.timeout_llm_s,trust_env=False)
        self.usage = []

    def call(self, stage: str, system: str, payload: dict, schema: dict, max_tokens: int) -> dict:
        start = time.perf_counter()
        try:
            response = self.client.post('chat/completions',json={
                'model':self.settings.modelo_llm,
                'messages':[{'role':'system','content':system},{'role':'user','content':json.dumps(payload,ensure_ascii=False)}],
                'response_format':{'type':'json_schema','json_schema':{'name':stage,'strict':True,'schema':schema}},
                'max_tokens':max_tokens,'temperature':self.settings.temperatura,
            })
            response.raise_for_status()
            data=response.json()
            u=data.get('usage') or {}; choice=data['choices'][0]
        except (httpx.HTTPError,ValueError,KeyError,IndexError,TypeError) as exc:
            self.usage.append({'agente':stage,'latencia_s':round(time.perf_counter()-start,5),
                               'tokens_entrada':0,'tokens_salida':0,'finish_reason':'error','tokens_reportados':False})
            raise RuntimeError('Error en la llamada al modelo local.') from exc
        self.usage.append({'agente':stage,'latencia_s':round(time.perf_counter()-start,5),
                           'tokens_entrada':u.get('prompt_tokens') or 0,'tokens_salida':u.get('completion_tokens') or 0,
                           'finish_reason':choice.get('finish_reason'),'tokens_reportados':bool(u)})
        if choice.get('finish_reason')!='stop' or not choice.get('message',{}).get('content'):
            raise ValueError('Generacion incompleta.')
        parsed=json.loads(choice['message']['content'])
        if not isinstance(parsed,dict): raise ValueError('Salida no estructurada.')
        return parsed
