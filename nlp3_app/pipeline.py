"""Bounded RAG -> advisor -> verifier pipeline; reusable from HTTP and evaluation."""
from __future__ import annotations
import logging
import time
from pathlib import Path
from .config import Settings
from .retriever import AcademicRetriever
from .llm import LocalLLM
from .agents import draft, verify, final_people, pending_drafts
from .diversity import group_sources, jaccard, norm
from .security import ChatInput, safe_source_url, clean_text, BlockedInput

LOG=logging.getLogger('nlp3.pipeline')


def _public_document(doc):
    """Allow only usable public metadata from the already public RAG corpus."""
    if not isinstance(doc,dict) or not isinstance(doc.get('id'),str) or doc.get('tipo') not in {'tesis','publicacion'}:
        return None
    if not isinstance(doc.get('titulo'),str) or not doc['titulo'].strip():
        return None
    if not isinstance(doc.get('url'),str) or not safe_source_url(doc['url']):
        return None
    try:
        title=clean_text(doc['titulo'])
        keywords=clean_text(str(doc.get('palabras_clave') or ''))
    except BlockedInput:
        return None
    return {**doc,'titulo':title,'palabras_clave':keywords}


class AcademicPipeline:
    """Owns one loaded retriever. Instantiate/use/close on the same worker thread."""
    def __init__(self,root:Path,settings:Settings,retriever=None,llm=None):
        self.settings=settings
        self.root=root
        start=time.perf_counter()
        if retriever is None:
            try:
                retriever=AcademicRetriever(root,root/settings.corpus,root/settings.indice,root/settings.base_datos,
                    top_k=settings.resultados_preagrupacion,candidates=settings.candidatos_rerank,device=settings.dispositivo_rag)
            except SystemExit as exc:
                raise RuntimeError('No se pudo inicializar el RAG; revisa corpus e indice.') from exc
        self.retriever=retriever
        self.llm=llm if llm is not None else LocalLLM(settings)
        self.initialization_s=round(time.perf_counter()-start,5)

    def encode(self,texts):
        return self.retriever.engine.embedder.encode(texts,normalize_embeddings=True,show_progress_bar=False)

    def run(self,request:ChatInput):
        start=time.perf_counter()
        cfg=self.settings
        self.llm.usage.clear()
        profile=request.profile()
        warnings=[]
        query=request.tema
        # Aclaracion supplements the topic in prompts; keep the RAG query short and topical.
        hits,rag_timing=self.retriever.buscar_antecedentes(query)
        docs=[]; seen=set()
        for hit in hits:
            doc=_public_document(hit)
            if doc is not None and doc['id'] not in seen:
                docs.append(doc); seen.add(doc['id'])
        omitted=len(hits)-len(docs)
        if omitted:
            warnings.append(f'Se omitieron {omitted} registros repetidos o con metadatos no permitidos.')
        group_start=time.perf_counter()
        chosen,groups=group_sources(docs,self.encode,cfg.max_fuentes_contexto,cfg.similitud_agrupacion,cfg.solapamiento_lexico)
        grouping_s=round(time.perf_counter()-group_start,5)
        drafts=[]; final=[]; decisions=[]; question=''; status='sin_evidencia'; d_errors=[]; v_errors=[]
        if chosen:
            try:
                drafts,d_errors,question=draft(self.llm,cfg,request.tema,profile,chosen)
                status='sin_propuestas' if not drafts else 'pendiente_verificacion'
            except (ValueError,RuntimeError) as exc:
                LOG.warning('agente1_salida_invalida tipo=%s',type(exc).__name__)
                d_errors=['El orientador no produjo una salida valida.']
                status='salida_invalida'
            warnings.extend(d_errors)
            if drafts:
                try:
                    final,decisions,v_errors,q2=verify(self.llm,cfg,request.tema,profile,chosen,drafts)
                    question=q2 or question
                    status='revisado' if final else 'sin_propuestas_finales'
                except (ValueError,RuntimeError) as exc:
                    LOG.warning('agente2_salida_invalida tipo=%s',type(exc).__name__)
                    v_errors=['El verificador no produjo una salida valida; los borradores pendientes no se consideran propuestas finales.']
                    status='salida_invalida'
                warnings.extend(v_errors)
        # Keep valid reviewed ideas first; pending drafts never count as reviewed.
        complete=bool(drafts) and len(decisions)==len(drafts)
        unreviewed=len(drafts)-len(decisions)
        pending=pending_drafts(chosen,drafts,decisions) if unreviewed else []
        reviewed_ids={p['id_origen'] for p in final}
        combined=final+pending
        titles={norm(d['titulo']) for d in docs}
        unique=[]; duplicate_ids=set(); duplicate_reasons={}
        texts=[p['titulo']+' '+p['objetivo']+' '+p['metodologia'] for p in combined]
        vectors=self.encode(texts) if len(combined)>1 else None
        for i,p in enumerate(combined):
            replica=norm(p['titulo']) in titles
            duplicate=any(norm(p['titulo'])==norm(combined[j]['titulo']) or (float(vectors[i] @ vectors[j])>=.94 and jaccard(texts[i],texts[j])>=.65) for j in unique) if vectors is not None else False
            if replica or duplicate:
                if p['id_origen'] in reviewed_ids:
                    duplicate_ids.add(p['id_origen'])
                    duplicate_reasons[p['id_origen']]='Titulo equivalente a antecedente recuperado.' if replica else 'Titulo equivalente o alta similitud con otra propuesta final.'
            else:
                unique.append(i)
        final=[combined[i] for i in unique if combined[i]['id_origen'] in reviewed_ids]
        pending=[combined[i] for i in unique if combined[i]['id_origen'] not in reviewed_ids]
        for d in decisions:
            if d['id'] in duplicate_ids:
                d.update(accion='descartar',motivo=duplicate_reasons[d['id']])
        if duplicate_ids:
            warnings.append('Se descartaron propuestas finales redundantes por control determinista.')
        if unreviewed:
            warnings.append(f'Revision incompleta: {unreviewed} borrador(es) sin decision validada. Los borradores pendientes no estan verificados por el Agente 2 y no cuentan como propuestas finales.')
            status='revision_parcial' if final else 'pendiente_verificacion'
        elif drafts:
            status='revisado' if final else 'sin_propuestas_finales'
        if not question and not final:
            question='Indica los recursos y datos disponibles, o precisa la tecnica que te interesa investigar.'
        people=final_people(chosen,final) if final else []
        # Avoid exposing contact details unless inherited from documented, verified public links.
        cited={r['doc_id'] for p in final for r in p['referencias']}
        usage=list(self.llm.usage)
        metrics={
            'tiempo_pipeline_s':round(time.perf_counter()-start,5),
            'tiempo_rag_s':rag_timing.get('latencia_s'), 'etapas_rag_s':rag_timing.get('etapas_s',{}),
            'tiempo_agrupacion_s':grouping_s, 'llamadas_llm':len(usage),
            'tokens_entrada':sum(x.get('tokens_entrada',0) for x in usage),
            'tokens_salida':sum(x.get('tokens_salida',0) for x in usage), 'uso_llm':usage,
            'recuperados':len(hits),'fuentes_contexto':len(chosen),
            'antecedentes_agrupados':sum(len(g['miembros']) for g in groups),
            'borradores_validos':len(drafts),'propuestas_finales':len(final),
            'propuestas_ajustadas':sum(d['accion']=='ajustar' for d in decisions),
            'propuestas_descartadas':sum(d['accion']=='descartar' for d in decisions),
            'descartes_redundancia_determinista':len(duplicate_ids),
            'decisiones_completas':complete,
            'borradores_sin_revision':unreviewed,'borradores_pendientes_mostrados':len(pending),
            'borradores_pendientes_filtrados':unreviewed-len(pending),
            'fuentes_citadas':len(cited),
            'proporcion_fuentes_citadas':round(len(cited)/len(chosen),5) if chosen else None,
        }
        warnings.append('Ideas preliminares basadas en metadatos; no acreditan novedad, viabilidad definitiva ni publicabilidad.')
        return {'version':'nlp3-api-v1.1','estado':status,'tema':request.tema,'modelo':cfg.modelo_llm,
                'propuestas':final,'borradores_pendientes':pending,'borradores_agente1':drafts,'decisiones_agente2':decisions,
                'antecedentes':[{'ref':f'F{i}','doc_id':d['id'],'tipo':d['tipo'],'titulo':d['titulo'],'url':d['url'],'anio':d.get('anio')} for i,d in enumerate(chosen,1)],
                'grupos_antecedentes':groups,'personas_sugeridas':people,'pregunta_de_seguimiento':question,
                'advertencias':list(dict.fromkeys(warnings)),'metricas':metrics}

    def close(self):
        self.retriever.close()
        client=getattr(self.llm,'client',None)
        if client is not None:
            client.close()
