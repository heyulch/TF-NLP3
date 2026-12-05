"""Smoke benchmark real against the running API, with exploratory semantic similarity.
Reference descriptions are illustrative, editable evaluation targets, not ground truth.
Human review remains necessary for feasibility, source relevance and scientific quality.
"""
from __future__ import annotations
import argparse
import csv
import json
import os
from pathlib import Path
import statistics
import time
import httpx


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--casos',type=Path,default=Path('casos_evaluacion_nlp3.json'))
    ap.add_argument('--salida',type=Path,default=Path('salidas/evaluacion_final'))
    ap.add_argument('--sin-similitud',action='store_true',help='No cargar el modelo de embeddings para esta metrica exploratoria.')
    args=ap.parse_args()
    token=os.environ.get('NLP3_ACCESS_TOKEN','')
    if len(token)<16: ap.error('Define NLP3_ACCESS_TOKEN igual al del servidor.')
    cases=json.loads(args.casos.read_text(encoding='utf-8-sig'))
    args.salida.mkdir(parents=True,exist_ok=True)
    embedder=None
    if not args.sin_similitud:
        from sentence_transformers import SentenceTransformer
        cfg=json.loads(Path('config_nlp3.json').read_text(encoding='utf-8-sig'))
        manifest=json.loads((Path(cfg['indice'])/'manifest.json').read_text(encoding='utf-8-sig'))
        embedder=SentenceTransformer(manifest['modelo'],device='cpu')
    rows=[]; all_results=[]; review=[]
    with httpx.Client(base_url='http://127.0.0.1:8000',timeout=600,trust_env=False,headers={'X-NLP3-Token':token}) as client:
        for i,case in enumerate(cases):
            start=time.perf_counter()
            try:
                response=client.post('/api/chat',json=case['entrada'])
                response.raise_for_status(); result=response.json()
                m=result['metricas']; final=result['propuestas']; refs={s['doc_id'] for s in result['antecedentes']}
                sim=None
                if embedder is not None and final:
                    texts=[case['referencia']]+[' '.join(p[k] for k in ('titulo','objetivo','metodologia')) for p in final]
                    vectors=embedder.encode(texts,normalize_embeddings=True,show_progress_bar=False)
                    sim=round(float(max(vectors[0] @ v for v in vectors[1:])),5)
                valid_refs=all(r['doc_id'] in refs for p in final for r in p['referencias'])
                row={'id':case['id'],'estado':result['estado'],'latencia_cliente_s':round(time.perf_counter()-start,5),
                     'llamadas_llm':m['llamadas_llm'],'tokens_entrada':m['tokens_entrada'],'tokens_salida':m['tokens_salida'],
                     'latencia_agente1_s':sum(u['latencia_s'] for u in m['uso_llm'] if u['agente']=='agente1'),
                     'latencia_agente2_s':sum(u['latencia_s'] for u in m['uso_llm'] if u['agente']=='agente2'),
                     'tiempo_rag_s':m['tiempo_rag_s'],'tiempo_agrupacion_s':m['tiempo_agrupacion_s'],
                     'antecedentes_agrupados':m['antecedentes_agrupados'],'borradores':m['borradores_validos'],
                     'finales':m['propuestas_finales'],'ajustadas':m['propuestas_ajustadas'],'descartadas':m['propuestas_descartadas'],
                     'decisiones_completas':m['decisiones_completas'],'borradores_sin_revision':m.get('borradores_sin_revision',0),'borradores_pendientes_mostrados':m.get('borradores_pendientes_mostrados',0),'referencias_validas':valid_refs if final else None,
                     'proporcion_fuentes_citadas':m['proporcion_fuentes_citadas'],'similitud_semantica_max':sim,'primera_consulta':i==0}
                rows.append(row); all_results.append({'id':case['id'],'resultado':result})
                for p in final:
                    review.append({'id':case['id'],'propuesta':p['id_origen'],'titulo':p['titulo'],
                        'pertinencia_0a2':'','diferenciacion_0a2':'','respeta_restricciones_0a2':'','metodologia_0a2':'','fundamentacion_0a2':'','comentario':''})
                print(case['id'],result['estado'],row['latencia_cliente_s'],'s',flush=True)
            except (httpx.HTTPError,ValueError,KeyError) as exc:
                rows.append({'id':case['id'],'estado':'error','error':type(exc).__name__,'primera_consulta':i==0})
                print(case['id'],'error',type(exc).__name__,flush=True)
    def write_csv(name,items,default_fields):
        fields=list(dict.fromkeys(default_fields+[k for r in items for k in r]))
        with (args.salida/name).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(items)
    write_csv('metricas.csv',rows,['id','estado'])
    write_csv('revision_humana.csv',review,['id','propuesta','titulo','pertinencia_0a2','diferenciacion_0a2','respeta_restricciones_0a2','metodologia_0a2','fundamentacion_0a2','comentario'])
    (args.salida/'respuestas.json').write_text(json.dumps(all_results,ensure_ascii=False,indent=2),encoding='utf-8')
    measured=[r for r in rows if r['estado']!='error']; warm=[r for r in measured if not r['primera_consulta']]
    def avg(key,seq):
        values=[r[key] for r in seq if isinstance(r.get(key),(int,float)) and not isinstance(r[key],bool)]
        return round(statistics.mean(values),5) if values else None
    sims=[r for r in measured if r.get('similitud_semantica_max') is not None]
    summary={'casos':len(cases),'respuestas_api':len(measured),'casos_con_propuestas_finales':sum(r['finales']>0 for r in measured),
             'casos_revision_completa':sum(r['decisiones_completas'] for r in measured),
             'casos_con_borradores_pendientes':sum(r['borradores_pendientes_mostrados']>0 for r in measured),
             'total_borradores':sum(r['borradores'] for r in measured),'total_propuestas_finales':sum(r['finales'] for r in measured),
             'total_borradores_sin_revision':sum(r['borradores_sin_revision'] for r in measured),
             'media_llamadas_llm':avg('llamadas_llm',measured),'media_tokens_entrada':avg('tokens_entrada',measured),'media_tokens_salida':avg('tokens_salida',measured),
             'media_latencia_caliente_s':avg('latencia_cliente_s',warm),'media_latencia_rag_s':avg('tiempo_rag_s',measured),
             'media_similitud_semantica_max':avg('similitud_semantica_max',sims),'casos_con_similitud':len(sims),
             'notas':['Los borradores pendientes no cuentan como propuestas finales ni como revisiones completas.', 'La primera consulta se excluye de la media caliente; depende del estado del servidor.','Similitud coseno maxima contra una referencia ilustrativa; no es exactitud factual ni prueba de novedad.','La proporcion de fuentes citadas no es recall ni relevancia; usar juicios existentes para el RAG y revision humana para las propuestas.']}
    (args.salida/'resumen.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=='__main__': main()
