"""Presentation boundary: public academic data only, private operational summaries."""
from __future__ import annotations
import json
from pathlib import Path
from .security import safe_source_url

PROPOSAL_FIELDS = ('titulo','problema','objetivo','metodologia','contribucion_potencial','viabilidad','tipo_contribucion_potencial')
METRIC_FIELDS = ('tiempo_api_s','tiempo_pipeline_s','tiempo_rag_s','llamadas_llm','tokens_entrada','tokens_salida','recuperados','fuentes_contexto','antecedentes_agrupados','borradores_validos','propuestas_finales','propuestas_ajustadas','propuestas_descartadas','descartes_redundancia_determinista','decisiones_completas','borradores_sin_revision')


def source_view(source):
    if not isinstance(source, dict) or not safe_source_url(source.get('url') or ''):
        return None
    return {'titulo': source.get('titulo',''), 'url': source['url']}


def public_response(result: dict) -> dict:
    """Build an explicit allowlist; never return raw drafts, metrics, prompts or decisions."""
    ideas=[]
    for proposal in result.get('propuestas', []):
        idea={k:proposal[k] for k in PROPOSAL_FIELDS if k in proposal}
        idea['referencias']=[s for r in proposal.get('referencias',[]) if (s:=source_view(r))]
        ideas.append(idea)
    people=[]
    for item in result.get('personas_sugeridas', []):
        person=item['persona']
        role='Asesor registrado en una tesis previa' if person.get('tipo')=='asesor_registrado_en_tesis' else 'Investigador relacionado por coincidencia nominal (por verificar)'
        people.append({'nombre':person['nombre'],'relacion':role,'fuentes':[s for r in person.get('evidencias',[]) if (s:=source_view(r))]})
    pending=result.get('estado') in ('revision_parcial','pendiente_verificacion','salida_invalida')
    if ideas:
        message='Estas son algunas ideas que puedes explorar. Cada una requiere confirmar sus fuentes y recursos.'
        if pending: message+=' Otras ideas no pudieron completarse; solo se muestran las revisadas.'
    elif pending:
        message='No pude completar la revisión de las ideas. Prueba a precisar el tema o tus recursos.'
    elif not result.get('antecedentes'):
        message='No encontré antecedentes adecuados. Intenta delimitar el tema o usar otros términos.'
    else:
        message='Por ahora no tengo una propuesta suficientemente sustentada. Podemos delimitar el tema o revisar otros antecedentes.'
    return {'mensaje':message,'propuestas':ideas,'personas_sugeridas':people,
            'antecedentes':[s for r in result.get('antecedentes',[]) if (s:=source_view(r))],
            'pregunta_de_seguimiento':result.get('pregunta_de_seguimiento',''),
            'nota':'Ideas preliminares, no aprobación académica ni evidencia de novedad. Confirma la viabilidad y la disponibilidad del asesor.'}


def audit_snapshot(path: Path, limit: int=100) -> dict:
    """Read bounded tail of current audit log (not a complete historical report)."""
    try:
        with path.open('rb') as f:
            f.seek(0,2); size=f.tell(); offset=max(0,size-256_000); f.seek(offset)
            if offset: f.readline()
            lines=f.read().decode('utf-8',errors='replace').splitlines()
    except FileNotFoundError:
        lines=[]
    events=[]
    for line in lines[-limit:]:
        try: entry=json.loads(line)
        except ValueError: continue
        if not isinstance(entry,dict): continue
        event={k:entry[k] for k in ('utc','evento','request_id','estado','canal','tipo_error','latencia_s') if k in entry}
        metrics=entry.get('metricas',{})
        if isinstance(metrics,dict):
            event['metricas']={k:metrics[k] for k in METRIC_FIELDS if k in metrics and isinstance(metrics[k],(int,float,bool))}
        events.append(event)
    responses=[e['metricas'] for e in events if e.get('evento')=='respuesta' and 'metricas' in e]
    def mean(key):
        values=[m[key] for m in responses if isinstance(m.get(key),(int,float)) and not isinstance(m[key],bool)]
        return round(sum(values)/len(values),3) if values else None
    return {'alcance':'Últimos eventos del archivo de auditoría activo; incluye pruebas y consultas públicas.',
            'resumen':{'eventos':len(events),'consultas':len(responses),'con_propuestas':sum(m.get('propuestas_finales',0)>0 for m in responses),
                       'latencia_media_s':mean('tiempo_api_s'),'rag_medio_s':mean('tiempo_rag_s'),'tokens_entrada_media':mean('tokens_entrada'),'tokens_salida_media':mean('tokens_salida'),
                       'revisiones_completas':sum(m.get('decisiones_completas',False) is True for m in responses)},
            'eventos':list(reversed(events))}
