"""Pure helpers for the NLP3 academic advisor agent.

No model/API dependencies. Sources and people remain traceable to retrieved works.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Any

PROFILE_FIELDS = (
    'carrera', 'intereses', 'duracion_meses', 'recursos_disponibles',
    'restricciones', 'nivel_programacion', 'preferencia_metodologica',
)


def concise(value: Any, limit: int = 500) -> str:
    if value is None:
        return ''
    clean = re.sub(r'\s+', ' ', str(value)).strip()
    return clean[:limit]


def clean_profile(profile: dict | None) -> dict:
    if not isinstance(profile, dict):
        return {}
    clean = {}
    for key in PROFILE_FIELDS:
        if key not in profile:
            continue
        value = profile[key]
        if key == 'duracion_meses':
            try:
                months = int(value)
                if 1 <= months <= 36:
                    clean[key] = months
            except (TypeError, ValueError):
                continue
            continue
        if isinstance(value, list):
            value = '; '.join(concise(item, 80) for item in value[:10] if isinstance(item, str))
        if not isinstance(value, str):
            continue
        result = concise(value, 450)
        if result:
            clean[key] = result
    return clean


def normalize_name(value: str) -> str:
    text = unicodedata.normalize('NFKD', value or '')
    text = ''.join(c for c in text if not unicodedata.combining(c)).lower()
    return re.sub(r'[^a-z0-9]+', ' ', text).strip()


def merge_hits(batches: list[list[dict]], top_k: int = 10) -> list[dict]:
    """Rank-fusion across search formulations, NOT across retrieval models.

    Reciprocals avoid comparing reranker logits from different queries.
    """
    scores: dict[str, float] = {}
    by_id: dict[str, dict] = {}
    for hits in batches:
        local_ids: set[str] = set()
        for position, item in enumerate(hits, 1):
            doc_id = item.get('id')
            if not doc_id or doc_id in local_ids:
                continue
            local_ids.add(doc_id)
            scores[doc_id] = scores.get(doc_id, 0.0) + 1 / (60 + position)
            by_id.setdefault(doc_id, item)
    ordered = sorted(scores, key=lambda doc_id: (-scores[doc_id], doc_id))[:top_k]
    result = []
    for i, doc_id in enumerate(ordered, 1):
        item = dict(by_id[doc_id])
        item['posicion_agente'] = i
        item['score_fusion_consultas'] = round(scores[doc_id], 7)
        result.append(item)
    return result


def suggest_people(docs: list[dict], max_advisors: int = 8, max_researchers: int = 6) -> tuple[list[dict], list[dict]]:
    """Thesis advisor role is grounded in DSpace; publications are not evidence of advisor status."""
    advisors: dict[str, dict] = {}
    researchers: dict[str, dict] = {}
    for doc in docs:
        doc_type = doc.get('tipo')
        evidence = {
            'doc_id': doc.get('id', ''),
            'titulo': doc.get('titulo', ''),
            'url': doc.get('url', ''),
        }
        if doc_type == 'tesis':
            for item in doc.get('asesores', [])[:12]:
                name = concise(item.get('nombre'), 130)
                key = normalize_name(name)
                if not key:
                    continue
                # A verified profile must not lend its identity/contact to homonyms.
                # Only the row-level validation inherited from SQLite can expose contact.
                if item.get('perfil_cris_validado'):
                    key += '|validado|' + str(item.get('perfil_url') or item.get('correo_publico') or item['perfil_cris_validado'])
                else:
                    key += '|sin_validar'
                stored = advisors.setdefault(key, {
                    'nombre': name, 'tipo': 'asesor_registrado_en_tesis',
                    'evidencias': [], 'vigencia_como_asesor': 'no_verificada',
                    'perfil_cris_validado': False,
                    'agrupacion': 'nombre normalizado; identidad entre tesis no confirmada',
                })
                if item.get('perfil_cris_validado'):
                    stored['perfil_cris_validado'] = True
                    stored['nombre_perfil_cris'] = concise(item['perfil_cris_validado'], 140)
                    if item.get('perfil_url'):
                        stored['perfil_url'] = item['perfil_url']
                    if item.get('correo_publico'):
                        stored['correo_publico'] = item['correo_publico']
                if not any(e['doc_id'] == evidence['doc_id'] for e in stored['evidencias']):
                    stored['evidencias'].append(evidence)
        if doc_type == 'publicacion':
            for item in doc.get('investigadores_relacionados', [])[:12]:
                name = concise(item.get('nombre'), 130)
                key = normalize_name(name)
                if not key:
                    continue
                stored = researchers.setdefault(key, {
                    'nombre': name,
                    'tipo': 'investigador_cris_relacion_nominal_por_verificar',
                    'evidencias': [], 'habilitado_para_asesorar': 'no_verificado',
                    'agrupacion': 'nombre normalizado; identidad no confirmada',
                })
                if not any(e['doc_id'] == evidence['doc_id'] for e in stored['evidencias']):
                    stored['evidencias'].append(evidence)
    def rank(items: dict[str, dict], limit: int, prefix: str) -> list[dict]:
        ordered = sorted(items.values(), key=lambda p: (-len(p['evidencias']),
                                                           normalize_name(p['nombre'])))[:limit]
        for i, item in enumerate(ordered, 1):
            item['id_candidato'] = f'{prefix}{i}'
            item['numero_trabajos'] = len(item['evidencias'])
        return ordered
    return rank(advisors, max_advisors, 'A'), rank(researchers, max_researchers, 'I')


def evidence_for_llm(docs: list[dict], advisors: list[dict], researchers: list[dict]) -> dict:
    """Finite, bounded public evidence for LLM: source aliases prevent invented citations."""
    sources = []
    for i, d in enumerate(docs, 1):
        sources.append({
            'ref': f'F{i}',
            'tipo': d.get('tipo'),
            'titulo': concise(d.get('titulo'), 350),
            'anio': d.get('anio'),
            'palabras_clave': concise(d.get('palabras_clave'), 300),
            'doc_id': d.get('id'),
        })
    doc_refs = {d['doc_id']: d['ref'] for d in sources}
    candidates = []
    for item in advisors + researchers:
        candidates.append({
            'ref': item['id_candidato'], 'nombre': item['nombre'],
            'tipo': item['tipo'],
            'fuentes': [doc_refs[e['doc_id']] for e in item['evidencias'] if e['doc_id'] in doc_refs],
            'numero_trabajos': item['numero_trabajos'],
            'vigencia_no_verificada': True,
        })
    return {'fuentes': sources, 'personas_candidatas': candidates}


def validate_proposal_output(raw: dict, docs: list[dict], advisors: list[dict], researchers: list[dict]) -> tuple[dict, list[str]]:
    """Remove ungrounded citations and never accept LLM-created people or links."""
    if not isinstance(raw, dict):
        raise ValueError('El LLM no devolvio un objeto JSON.')
    refs = {f'F{i}': d for i, d in enumerate(docs, 1)}
    persons = {p['id_candidato']: p for p in advisors + researchers}
    proposals = []
    warnings = []
    raw_proposals = raw.get('propuestas')
    if not isinstance(raw_proposals, list):
        raise ValueError('El campo propuestas debe ser una lista.')
    for item in raw_proposals[:3]:
        if not isinstance(item, dict):
            continue
        title = concise(item.get('titulo'), 220) if isinstance(item.get('titulo'), str) else ''
        original_refs = item.get('referencias')
        if not isinstance(original_refs, list):
            original_refs = []
        evidence_refs = list(dict.fromkeys(r for r in original_refs
                                           if isinstance(r, str) and r in refs))
        if len(evidence_refs) != len(original_refs):
            warnings.append('Se omitieron referencias desconocidas o duplicadas.')
        if not title or not evidence_refs:
            warnings.append('Se descarto una propuesta sin titulo o sin referencias verificables.')
            continue
        required = ('problema', 'objetivo', 'metodologia', 'contribucion_potencial', 'viabilidad')
        if any(not isinstance(item.get(key), str) or not item[key].strip() for key in required):
            warnings.append('Se descarto una propuesta con campos obligatorios incompletos.')
            continue
        proposals.append({
            'titulo': title,
            'problema': concise(item.get('problema'), 800),
            'objetivo': concise(item.get('objetivo'), 500),
            'metodologia': concise(item.get('metodologia'), 950),
            'contribucion_potencial': concise(item.get('contribucion_potencial'), 650),
            'viabilidad': concise(item.get('viabilidad'), 600),
            'referencias': [{
                'ref': ref, 'doc_id': refs[ref]['id'],
                'titulo': refs[ref]['titulo'], 'url': refs[ref]['url'],
            } for ref in evidence_refs],
        })
    # Deterministic people recommendations: only documented relationships to cited works.
    # Never use a free-text reason supplied by the LLM.
    selected_docs = {c['doc_id']: c['ref'] for p in proposals for c in p['referencias']}
    suggestions = []
    for ref, person in persons.items():
        matched = [e for e in person.get('evidencias', []) if e['doc_id'] in selected_docs]
        if not matched:
            continue
        if person['tipo'] == 'asesor_registrado_en_tesis':
            reason = 'Figura como asesor en: '
        else:
            reason = 'Coincidencia nominal con un autor (identidad no verificada) en: '
        reason += '; '.join('«' + e['titulo'] + '»' for e in matched)
        suggestions.append({
            'ref': ref, 'persona': person, 'motivo': reason,
            'fuentes_relacionadas': [selected_docs[e['doc_id']] for e in matched],
        })
    suggestions.sort(key=lambda p: (
        p['persona']['tipo'] != 'asesor_registrado_en_tesis',
        -len(p['fuentes_relacionadas']), p['ref'],
    ))
    suggestions = suggestions[:5]
    return ({
        'resumen_orientacion': concise(raw.get('resumen_orientacion'), 900),
        'propuestas': proposals,
        'personas_sugeridas': suggestions,
        'pregunta_de_seguimiento': concise(raw.get('pregunta_de_seguimiento'), 300),
    }, warnings)


def result_as_markdown(result: dict) -> str:
    lines = ['# Agente 1: orientacion de temas de tesis', '']
    lines.append('**Tema inicial:** ' + str(result.get('tema', '')))
    lines.append('')
    if result.get('resumen_orientacion'):
        lines += [result['resumen_orientacion'], '']
    if result.get('modo') == 'solo_evidencia':
        lines += ['**Modo:** recuperacion sin LLM; no se generaron propuestas.', '']
    elif not result.get('propuestas'):
        lines += ['**Estado:** no se obtuvieron propuestas validadas.', '']
    for i, proposal in enumerate(result.get('propuestas', []), 1):
        lines += [f'## Propuesta {i}: {proposal["titulo"]}', '']
        for field, label in (
            ('problema', 'Problema'), ('objetivo', 'Objetivo'),
            ('metodologia', 'Metodologia'),
            ('contribucion_potencial', 'Posible contribucion'),
            ('viabilidad', 'Viabilidad y limites'),
        ):
            lines.append(f'**{label}:** {proposal.get(field, "")}')
            lines.append('')
        for citation in proposal['referencias']:
            lines.append(f'- [{citation["ref"]}] {citation["titulo"]} - {citation["url"]}')
        lines.append('')
    people = result.get('personas_sugeridas') or []
    if not people and not result.get('propuestas'):
        people = [{'ref': p['id_candidato'], 'persona': p, 'motivo': ''}
                  for p in (result.get('asesores_tesis') or [])[:6] + (result.get('investigadores_cris') or [])[:3]]
    if people:
        lines.extend(['## Personas relacionadas con antecedentes', ''])
        for row in people:
            person = row['persona']
            lines.append(f'- **{person["nombre"]}** ({person["tipo"]})'
                         + (f': {row["motivo"]}' if row.get('motivo') else ''))
            if person.get('perfil_url') and person.get('perfil_cris_validado'):
                lines.append('  Perfil publico vinculado: ' + person['perfil_url'])
            if person.get('correo_publico') and person.get('perfil_cris_validado'):
                lines.append('  Correo publico registrado (vigencia no verificada): ' + person['correo_publico'])
            if person.get('evidencias'):
                linked = row.get('fuentes_relacionadas')
                citations = {c['ref']: c['doc_id'] for p in result.get('propuestas', [])
                             for c in p['referencias']}
                eligible = [e for e in person['evidencias']
                            if not linked or e['doc_id'] in {citations.get(ref) for ref in linked}]
                lines.append('  Evidencia: ' + '; '.join(e['url'] for e in eligible[:2]))
        lines += ['', 'La presencia en una tesis o CRIS no verifica disponibilidad actual ni habilitacion para asesorar.', '']
    if result.get('antecedentes'):
        lines += ['## Antecedentes recuperados', '']
        for i, d in enumerate(result['antecedentes'], 1):
            lines.append(f'{i}. [{d["tipo"]}] {d["titulo"]} - {d["url"]}')
            for field, label in [('autores', 'Autores'), ('asesores', 'Asesores registrados')]:
                names = [str(a.get('nombre', '')).strip() for a in d.get(field, []) if a.get('nombre')]
                if names:
                    lines.append(f'   {label}: ' + '; '.join(names))
        lines.append('')
    if result.get('pregunta_de_seguimiento'):
        lines += ['**Pregunta para continuar:** ' + result['pregunta_de_seguimiento'], '']
    if result.get('advertencias'):
        lines.extend(['**Advertencias:** ' + ' '.join(result['advertencias']), ''])
    return '\n'.join(lines).strip() + '\n'
