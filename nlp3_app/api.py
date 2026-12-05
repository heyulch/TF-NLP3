"""FastAPI local demo: token auth, bounded input, single GPU job, privacy-aware auditing."""
from __future__ import annotations
import asyncio
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import json
import gc
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import time
from uuid import uuid4
from fastapi import FastAPI, Request, HTTPException, Depends
from fastapi.responses import FileResponse, JSONResponse
from fastapi.security import APIKeyHeader
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware
from pydantic import ValidationError
from .config import Settings,load_settings
from .security import ChatInput,authorized
from .pipeline import AcademicPipeline
from .model_control import control_ollama
from .views import public_response, audit_snapshot

ROOT=Path(__file__).resolve().parent.parent
STATIC=Path(__file__).resolve().parent/'static'
KEY=APIKeyHeader(name='X-NLP3-Token',auto_error=False)


def audit_logger(path:Path,level:str):
    path.parent.mkdir(parents=True,exist_ok=True)
    log=logging.getLogger('nlp3.audit.'+str(path.resolve()))
    log.setLevel(getattr(logging,level)); log.propagate=False
    if not log.handlers:
        handler=RotatingFileHandler(path,maxBytes=2_000_000,backupCount=3,encoding='utf-8')
        handler.setFormatter(logging.Formatter('%(message)s')); log.addHandler(handler)
    return log


def create_app(root:Path=ROOT,settings:Settings|None=None,pipeline_factory=AcademicPipeline,secret_override:str|None=None,model_control=control_ollama):
    cfg=settings or load_settings(root)
    def ensure_pipeline(app):
        if app.state.pipeline is None:
            app.state.pipeline=pipeline_factory(root,cfg)
        return app.state.pipeline

    def release_pipeline(app):
        # Same worker thread as construction and inference (SQLite ownership).
        instance=app.state.pipeline
        app.state.pipeline=None
        try:
            if instance is not None:
                instance.close()
        finally:
            del instance
            gc.collect()
            # PyTorch allocator cache, only if a CUDA RAG was actually initialized.
            if cfg.dispositivo_rag=='cuda':
                import sys
                torch=sys.modules.get('torch')
                if torch is not None and torch.cuda.is_initialized():
                    torch.cuda.empty_cache()

    @asynccontextmanager
    async def lifespan(app):
        secret=secret_override if secret_override is not None else os.environ.get('NLP3_ACCESS_TOKEN','')
        if len(secret)<16:
            raise RuntimeError('Define NLP3_ACCESS_TOKEN con al menos 16 caracteres aleatorios antes de iniciar.')
        app.state.secret=secret
        app.state.audit=audit_logger(root/cfg.archivo_auditoria,cfg.log_level)
        app.state.pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix='nlp3-worker')
        app.state.pipeline=None; app.state.busy=False; app.state.requests=deque()
        app.state.audit.info(json.dumps({'evento':'inicio','utc':datetime.now(timezone.utc).isoformat(),'modelo':cfg.modelo_llm}))
        try:
            yield
        finally:
            try:
                await asyncio.get_running_loop().run_in_executor(app.state.pool,release_pipeline,app)
            finally:
                app.state.pool.shutdown(wait=True,cancel_futures=True)

    app=FastAPI(title='NLP3 | Orientacion de tesis',version='1.2.0',lifespan=lifespan,redoc_url=None)
    app.add_middleware(TrustedHostMiddleware,allowed_hosts=['localhost','127.0.0.1','testserver'])
    app.mount('/static',StaticFiles(directory=STATIC),name='static')

    def audit(event,request_id,**extra):
        # Intentionally no raw prompts, profiles, tokens, full LLM outputs, or secrets.
        app.state.audit.info(json.dumps({'utc':datetime.now(timezone.utc).isoformat(),'evento':event,'request_id':request_id,**extra},ensure_ascii=False))

    @app.middleware('http')
    async def headers(request,call_next):
        response=await call_next(request)
        response.headers['X-Content-Type-Options']='nosniff'
        response.headers['X-Frame-Options']='DENY'
        response.headers['Referrer-Policy']='no-referrer'
        response.headers['Cache-Control']='no-store'
        if request.url.path not in {'/docs','/openapi.json','/docs/oauth2-redirect'}:
            response.headers['Content-Security-Policy']="default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'"
        return response

    @app.get('/',include_in_schema=False)
    async def index():
        return FileResponse(STATIC/'index.html')

    @app.get('/admin',include_in_schema=False)
    async def admin():
        # Static shell only; all operational data/actions require the admin token.
        return FileResponse(STATIC/'admin.html')

    @app.get('/health')
    async def health():
        return {'estado':'disponible'}

    def require_admin(token:str|None=Depends(KEY)):
        if not authorized(token,app.state.secret):
            audit('acceso_denegado',str(uuid4()))
            raise HTTPException(401,'Token administrativo requerido o incorrecto.')

    @app.get('/api/admin/estado',dependencies=[Depends(require_admin)])
    async def admin_status():
        return {'estado':'disponible','modelos_cargados':app.state.pipeline is not None,
                'ocupado':app.state.busy,'modelo_llm':cfg.modelo_llm,'dispositivo_rag':cfg.dispositivo_rag}

    @app.get('/api/admin/auditoria',dependencies=[Depends(require_admin)])
    async def admin_audit():
        return await asyncio.to_thread(audit_snapshot,root/cfg.archivo_auditoria)


    def worker(data):
        return ensure_pipeline(app).run(data)

    def schedule(job,*args):
        # Chat and lifecycle operations share one exclusive worker.
        app.state.busy=True
        try:
            future=asyncio.get_running_loop().run_in_executor(app.state.pool,job,*args)
        except BaseException:
            app.state.busy=False
            raise
        def completed(f):
            app.state.busy=False
            try: f.exception()
            except (asyncio.CancelledError,Exception): pass
        future.add_done_callback(completed)
        return future

    def change_models(load):
        if load:
            ensure_pipeline(app)
            model_control(cfg,True)
        else:
            # Release RAG even if Ollama is not reachable.
            try:
                model_control(cfg,False)
            finally:
                release_pipeline(app)
        return {'estado':'cargados' if load else 'descargados',
                'rag_cargado':app.state.pipeline is not None,
                'modelo_llm':cfg.modelo_llm}

    async def manage_models(load,token):
        request_id=str(uuid4()); start=time.perf_counter()
        if not authorized(token,app.state.secret):
            audit('acceso_denegado',request_id)
            raise HTTPException(401,'Token de acceso requerido o incorrecto.')
        if app.state.busy:
            audit('modelos_ocupados',request_id)
            raise HTTPException(429,'Espera a que termine la operacion en curso.')
        future=schedule(change_models,load)
        try:
            result=await asyncio.shield(future)
        except asyncio.CancelledError:
            audit('cliente_desconectado',request_id)
            raise
        except Exception as exc:
            audit('error_modelos',request_id,cargar=load,tipo_error=type(exc).__name__,rag_cargado=app.state.pipeline is not None)
            raise HTTPException(503,'No se pudo completar la operacion. Comprueba Ollama y las rutas del RAG; /health indica el estado del RAG.') from None
        result['latencia_s']=round(time.perf_counter()-start,5)
        audit('modelos_cargados' if load else 'modelos_descargados',request_id,latencia_s=result['latencia_s'])
        return result

    @app.post('/api/modelos/cargar')
    async def load_models(token:str|None=Depends(KEY)):
        return await manage_models(True,token)

    @app.post('/api/modelos/descargar')
    async def unload_models(token:str|None=Depends(KEY)):
        return await manage_models(False,token)

    async def handle_chat(request:Request,public:bool):
        request_id=str(uuid4()); start=time.perf_counter()
        origin=request.headers.get('origin')
        if origin and origin != str(request.base_url).rstrip('/'):
            audit('origen_rechazado',request_id)
            raise HTTPException(403,'Origen no permitido.')
        if request.headers.get('content-type','').split(';',1)[0].strip().lower()!='application/json':
            audit('tipo_entrada_rechazado',request_id)
            raise HTTPException(415,'Envia application/json.')
        size=0; chunks=[]
        async for chunk in request.stream():
            size+=len(chunk)
            if size>cfg.max_body_bytes:
                audit('limite_entrada',request_id)
                raise HTTPException(413,'Solicitud demasiado grande.')
            chunks.append(chunk)
        try:
            data=ChatInput.model_validate_json(b''.join(chunks))
        except (ValidationError,ValueError):
            audit('entrada_rechazada',request_id)
            raise HTTPException(422,'Entrada invalida o bloqueada. Revisa longitud, campos y politica de seguridad; no incluyas datos personales ni instrucciones de sistema.') from None
        # One global budget shared by public and diagnostic requests; reject rather than queue work.
        now=time.monotonic(); queue=app.state.requests
        while queue and queue[0]<=now-60: queue.popleft()
        if len(queue)>=cfg.peticiones_por_minuto or app.state.busy:
            audit('limite_inferencia',request_id)
            raise HTTPException(429,'Servicio ocupado o limite de solicitudes alcanzado. Intenta nuevamente.')
        queue.append(now)
        future=schedule(worker,data)
        try:
            result=await asyncio.shield(future)
        except asyncio.CancelledError:
            audit('cliente_desconectado',request_id)
            raise
        except Exception as exc:
            audit('error_pipeline',request_id,tipo_error=type(exc).__name__,latencia_s=round(time.perf_counter()-start,5))
            raise HTTPException(503,'El servicio no está disponible temporalmente. Intenta nuevamente.' if public else 'No se pudo completar la consulta. Comprueba Ollama, el modelo y las rutas del RAG.') from None
        result['request_id']=request_id
        result['metricas']['tiempo_api_s']=round(time.perf_counter()-start,5)
        audit('respuesta',request_id,estado=result['estado'],metricas=result['metricas'],canal='publico' if public else 'evaluacion')
        return JSONResponse(public_response(result) if public else result)

    chat_schema={'requestBody':{'required':True,'content':{'application/json':{'schema':ChatInput.model_json_schema()}}}}

    @app.post('/api/public/chat',openapi_extra=chat_schema)
    async def public_chat(request:Request):
        return await handle_chat(request,True)

    @app.post('/api/chat',dependencies=[Depends(require_admin)],openapi_extra=chat_schema)
    async def chat(request:Request):
        # Retain full diagnostics for the existing benchmark script only.
        return await handle_chat(request,False)
    return app


app=create_app()
