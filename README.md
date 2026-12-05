# Sistema multiagente con RAG para la orientación de proyectos de tesis
### Trabajo Final – Procesamiento de Lenguaje Natural III
### FIUBA – Universidad de Buenos Aires (UBA)
### Alumno: Jorge Heyul Chavez Arias
### Profesores: Oksana Bokhonok, Abraham Rodriguez

##

Prototipo académico de Procesamiento de Lenguaje Natural que combina generación aumentada por recuperación (Retrieval-Augmented Generation, RAG) y dos agentes basados en modelos de lenguaje ejecutados localmente. Su objetivo es orientar la formulación preliminar de proyectos de tesis a partir de los intereses, recursos y restricciones del estudiante, facilitando la consulta de tesis y publicaciones científicas relacionadas para identificar oportunidades de investigación, generar nuevas ideas y reducir la duplicación de trabajos previos. Asimismo, busca facilitar la vinculación entre estudiantes, docentes e investigadores con experiencia en las temáticas propuestas, favoreciendo la identificación de potenciales asesores y futuras colaboraciones académicas.

El sistema ofrece una interfaz conversacional para estudiantes y un panel administrativo independiente. No requiere servicios comerciales de generación de texto ni claves de API externas.

> **Datos de demostración:** este repositorio distribuye únicamente un catálogo y un corpus de ejemplo con información ficticia. Las referencias y personas de ejemplo no corresponden a publicaciones, tesis o investigadores reales. Los resultados obtenidos con estos datos no son comparables con los experimentos realizados con un corpus académico más amplio.

## 1. Arquitectura

El flujo online reutiliza un índice FAISS persistente y los modelos cargados en memoria.


![Arquitectura del sistema](docs/images/arquitectura.png)

- **Recuperación:** FAISS recupera hasta 15 candidatos mediante similitud coseno. Un Cross-Encoder reordena los candidatos; se seleccionan hasta 8 resultados para la agrupación y hasta 5 fuentes como contexto para los agentes.
- **Agente 1 — Orientador:** genera hasta 2 propuestas preliminares (P1, P2) con referencias a las fuentes recuperadas, considerando el perfil académico y las restricciones del estudiante.
- **Agente 2 — Verificador:** decide conservar, ajustar o descartar cada propuesta. Cuando ajusta una propuesta, devuelve únicamente los campos modificados.
- **Validación:** Python comprueba los esquemas de salida, las referencias y la redundancia. Los enlaces se reconstruyen a partir de los metadatos recuperados.
- **Personas relacionadas:** los candidatos se identifican mediante registros de autoría y asesoría asociados a las referencias de las propuestas finales, sin generar nombres mediante el LLM.

La aplicación utiliza la recuperación densa con reranking. 

## 2. Tecnologías

| Componente | Tecnología |
| --- | --- |
| Lenguaje | Python |
| Embeddings | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (384 dimensiones) |
| Recuperación vectorial | FAISS, `IndexIDMap2(IndexFlatIP)` |
| Recuperación léxica alternativa | BM25 |
| Reranking | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` |
| Generación y revisión | Qwen2.5-7B mediante Ollama |
| Catálogo académico | SQLite |
| Corpus | JSONL |
| API y servidor ASGI | FastAPI y Uvicorn |
| Validación y cliente HTTP | Pydantic y HTTPX |
| Interfaz web | HTML, CSS y JavaScript |
| Pruebas automatizadas | Pytest |

## 3. Estructura del repositorio

```text
TF-NLP3/
├── catalogo_cris/
│   └── nlp3_catalogo.sqlite3
├── docs/
│   ├── informe.pdf
│   └── images/
│       ├── admin.jpg
│       ├── arquitectura.png
│       └── chat.jpg
├── nlp3_app/
│   ├── __init__.py
│   ├── agents.py
│   ├── api.py
│   ├── config.py
│   ├── diversity.py
│   ├── legacy_core.py
│   ├── llm.py
│   ├── model_control.py
│   ├── pipeline.py
│   ├── retriever.py
│   ├── security.py
│   ├── views.py
│   └── static/
│       ├── index.html
│       ├── app.js
│       ├── admin.html
│       ├── admin.js
│       └── style.css
├── rag_data/
│   ├── documentos_rag.jsonl
│   └── indice/
│       ├── indice.faiss
│       └── manifest.json
├── tests/
│   └── test_final.py
├── 06_indice_y_busqueda_rag.py
├── 07_rag_hibrido.py
├── rag_hibrido_core.py
├── config_nlp3.json
├── casos_evaluacion_nlp3.json
├── evaluar_nlp3.py
├── requirements.txt
├── .gitignore
└── README.md
```

Los scripts `06_indice_y_busqueda_rag.py`, `07_rag_hibrido.py` y `rag_hibrido_core.py` son dependencias del sistema de recuperación. Deben conservarse aunque la aplicación utilice únicamente la configuración densa. Las carpetas `logs/` y `salidas/` se generan durante la ejecución y no forman parte de los datos distribuidos.

## 4. Instalación

### 4.1. Requisitos previos

- Python 3.11 (entorno recomendado) y acceso a `pip`.
- Ollama instalado y en ejecución.
- Memoria RAM suficiente para ejecutar los modelos. Una GPU compatible puede acelerar la inferencia, pero no es obligatoria.
- Conexión a Internet durante la instalación de dependencias y la descarga inicial de los modelos. Una vez disponibles localmente, la inferencia no requiere una API externa.

Ejecutar los comandos desde la raíz del repositorio. En Windows, se recomienda Anaconda Prompt o CMD para los comandos de las variables de entorno.

### 4.2. Entorno de Python

Si se utiliza Conda:

```bash
conda create -n nlp3 python=3.11 -y
conda activate nlp3
python -m pip install -r requirements.txt
```

 
### 4.3. Modelo de lenguaje

Descargar el modelo con Ollama:

```bash
ollama pull qwen2.5:7b
ollama list
```

Comprobar que Ollama esté en ejecución. Si el servicio no está iniciado, ejecutar `ollama serve` en otra terminal. La aplicación se conecta a `http://127.0.0.1:11434/v1`, según `config_nlp3.json`.

No se necesita `API_KEY` ni otra credencial de un proveedor externo.

## 5. Datos e indexación

La demostración utiliza una base SQLite ficticia y un corpus JSONL con dos documentos de ejemplo (una publicación y una tesis). Los enlaces pertenecen al dominio de ejemplo y no representan antecedentes académicos reales.

Si el índice y el manifiesto ya están disponibles y corresponden al corpus, no es necesario regenerarlos. Si faltan, o si se modifica el corpus, ejecutar:

```bash
python 06_indice_y_busqueda_rag.py index --corpus rag_data/documentos_rag.jsonl --index-dir rag_data/indice --dispositivo cpu --reconstruir
```

El comando genera:

- `rag_data/indice/indice.faiss`: índice de los embeddings normalizados del corpus.
- `rag_data/indice/manifest.json`: modelo de embeddings, dimensión, identificadores documentales, identificadores FAISS y hashes del contenido indexado.

El índice, el manifiesto, el corpus y el catálogo deben corresponder a los mismos datos. La opción `--reconstruir` sustituye el índice de la carpeta seleccionada.

Los modelos de embeddings y reranking se descargan automáticamente la primera vez que se necesitan, si no están en la caché local. No se distribuyen los pesos de los modelos ni los scripts de adquisición del corpus original.

## 6. Ejecución de la aplicación

### 6.1. Configurar el acceso administrativo

Generar un token aleatorio:

```bash
python -c "import secrets; print(secrets.token_urlsafe(24))"
```

En Windows (Anaconda Prompt o CMD), sustituir el marcador por el token generado:

```bat
set "NLP3_ACCESS_TOKEN=TOKEN_GENERADO"
```

En PowerShell, la instrucción equivalente es:

```powershell
$env:NLP3_ACCESS_TOKEN = 'TOKEN_GENERADO'
```

En Linux o macOS:

```bash
export NLP3_ACCESS_TOKEN='TOKEN_GENERADO'
```

El token debe tener al menos 16 caracteres. 

### 6.2. Iniciar el servidor

Desde la misma terminal donde se configuró el token:

```bash
python -m uvicorn nlp3_app.api:app --host 127.0.0.1 --port 8000
```



### 6.3. Interfaces

| Dirección local | Función |
| --- | --- |
| [http://127.0.0.1:8000/](http://127.0.0.1:8000/) | Chat de orientación académica; no requiere token. |
| [http://127.0.0.1:8000/admin](http://127.0.0.1:8000/admin) | Panel administrativo protegido mediante token. |
| [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) | Documentación interactiva de la API. |
| [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health) | Comprobación básica del servicio. |

En el chat se puede introducir un tema como «Clasificación de imágenes mediante aprendizaje automático» y especificar, opcionalmente, la carrera, duración del proyecto, recursos disponibles, restricciones y nivel de programación.

## Arquitectura del sistema

![chat](docs/images/chat.jpg)

El panel administrativo permite consultar métricas recientes, eventos de auditoría y controlar la carga y descarga de modelos. La primera consulta puede presentar una latencia superior debido a la inicialización de los componentes.

![admin](docs/images/admin.jpg)


### 6.4. Endpoints de la API

| Método y ruta | Acceso | Función |
| --- | --- | --- |
| `GET /` | Libre | Interfaz conversacional. |
| `POST /api/public/chat` | Libre | Respuesta académica pública. |
| `GET /admin` | Página libre | Interfaz de administración; sus operaciones requieren token. |
| `POST /api/chat` | Token | Respuesta de diagnóstico y evaluación. |
| `GET /api/admin/estado` | Token | Estado operativo. |
| `GET /api/admin/auditoria` | Token | Eventos recientes. |
| `POST /api/modelos/cargar` | Token | Carga de modelos. |
| `POST /api/modelos/descargar` | Token | Liberación de modelos. |
| `GET /health` | Libre | Comprobación básica. |

Las peticiones protegidas requieren la cabecera `X-NLP3-Token`.

## 7. Configuración

Los principales parámetros se encuentran en `config_nlp3.json`.

| Parámetro | Valor predeterminado |
| --- | --- |
| Modelo de lenguaje | `qwen2.5:7b` |
| Dispositivo RAG | CPU |
| Candidatos para reranking | 15 |
| Resultados antes de agrupar | 8 |
| Fuentes máximas para el contexto | 5 |
| Propuestas máximas por consulta | 2 |
| Llamadas máximas al LLM por consulta | 2 |
| Temperatura | 0.2 |
| Tokens máximos de salida del orientador | 1200 |
| Tokens máximos de salida del verificador | 1600 |
| Timeout del cliente LLM | 180 s |
| Tamaño máximo de solicitud | 8192 bytes |
| Límite global de solicitudes de chat | 6 por minuto |

Los valores máximos no implican que todas las consultas produzcan dos propuestas o ejecuten dos llamadas: el flujo puede finalizar antes si no dispone de evidencia o de borradores válidos.

## 8. Pruebas y evaluación

### 8.1. Pruebas automatizadas

Con el entorno activado:

```bash
python -m pytest -q tests/test_final.py
```

Las pruebas utilizan componentes simulados para comprobar el flujo, los esquemas de salida, la validación de referencias, la redundancia, los controles de acceso, los límites de solicitudes y el comportamiento ante errores. No requieren ejecutar inferencias reales con Ollama.

### 8.2. Evaluación integrada

Con el servidor en ejecución, abrir otra terminal, activar el mismo entorno y definir `NLP3_ACCESS_TOKEN` con el mismo valor del servidor. Ejecutar:

```bash
python evaluar_nlp3.py --salida salidas/evaluacion_demo
```

Los cinco casos ilustrativos se definen en `casos_evaluacion_nlp3.json`. Se pueden adaptar al contenido del corpus de demostración. El evaluador genera:

| Archivo | Contenido |
| --- | --- |
| `metricas.csv` | Latencias, llamadas, tokens, propuestas y validación de referencias. |
| `respuestas.json` | Respuestas completas de diagnóstico. |
| `resumen.json` | Indicadores agregados. |
| `revision_humana.csv` | Plantilla de evaluación cualitativa de propuestas. |

La opción `--sin-similitud` permite omitir la métrica exploratoria de similitud semántica y la carga adicional del modelo de embeddings en el evaluador.

La similitud coseno se calcula entre una referencia ilustrativa de cada caso y los campos concatenados de título, objetivo y metodología de cada propuesta final. Se conserva el valor máximo. No mide exactitud factual, novedad ni calidad científica. El tiempo de evaluación del cliente incluye este cálculo cuando está habilitado.

El corpus ficticio es pequeño y está destinado a comprobar el funcionamiento técnico, no a reproducir la evaluación académica original. Las métricas de recuperación (Precision@5, Recall_pool@10, MRR@10 y nDCG@5) requieren un conjunto de consultas y juicios de relevancia apropiados al corpus utilizado.

## 9. Seguridad, privacidad y alcance

- Ejecución local mediante `127.0.0.1`.
- Separación entre rutas públicas y administrativas, con token para las operaciones protegidas.
- Validación de entradas y salidas, filtros heurísticos contra manipulación de instrucciones, límites de solicitudes y una inferencia concurrente.
- Catálogo SQLite consultado en modo de solo lectura; las referencias se reconstruyen desde los registros recuperados.
- Auditoría con rotación de archivos en `logs/nlp3_auditoria.jsonl`, sin registrar prompts, perfiles completos, credenciales ni respuestas completas.
- El perfil académico es opcional y permanece en el almacenamiento de sesión de la pestaña. No hay cuentas individuales ni memoria persistente de conversaciones.



## 10. Limitaciones y mejoras futuras

El sistema proporciona ideas preliminares y no sustituye la evaluación de un asesor. La trazabilidad estructural de las fuentes no demuestra su pertinencia científica. La identificación de personas se basa en los registros asociados a las fuentes citadas y puede presentar duplicidades u homónimos; no garantiza su identidad, disponibilidad ni habilitación como asesores.

Como mejoras futuras se plantean la ampliación del corpus autorizado, la reformulación de consultas, la memoria conversacional acotada, la desambiguación de nombres mediante identificadores académicos y la evaluación humana de la calidad de las propuestas. También se contempla comparar la arquitectura de dos agentes con una de un solo agente y realizar pruebas de escalabilidad.
