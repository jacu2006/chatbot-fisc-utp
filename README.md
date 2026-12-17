# 🤖 Asistente Virtual Académico – Secretaría Académica FISC-UTP

Prototipo funcional de chatbot web basado en **Procesamiento de Lenguaje Natural (PLN)** y **Generación Aumentada por Recuperación (RAG)** para la atención de consultas académicas frecuentes en la **Facultad de Ingeniería de Sistemas Computacionales (FISC)** de la **Universidad Tecnológica de Panamá (UTP)**.

> Proyecto desarrollado en la asignatura *Metodología de la Investigación en Ingeniería* (Grupo **1IL133**) bajo la modalidad de **Prototipado** para la Jornada de Iniciación Científica (JIC / RIC).

---

## 📌 Descripción y Problemática

La Secretaría Académica de la FISC atiende manualmente un alto volumen de consultas repetitivas de **5,230 estudiantes matriculados** en la Sede Panamá, lo que genera demoras en periodos pico (matrícula, retiro e inclusión) y ausencia de atención fuera del horario de oficina.

Este prototipo ofrece orientación **24/7** anclada estrictamente a reglamentos institucionales oficiales en **6 áreas académicas**:
1. Matrícula
2. Retiro e inclusión de asignaturas
3. Requisitos de graduación
4. Créditos
5. Convalidaciones
6. Calendario académico

---

## ✨ Características Principales

- **Consultas en lenguaje natural (RF1):** Interfaz web responsiva diseñada bajo principios de Interacción Humano-Computador (HCI) con accesos rápidos por tema.
- **Recuperación semántica oficial (RF2):** Indexación de reglamentos y documentos vigentes de la FISC-UTP (`.pdf` y `.txt`) mediante fragmentación semántica y búsqueda por similitud coseno.
- **Trazabilidad documental (RF3):** Cada respuesta cita explícitamente el documento oficial fuente y muestra el puntaje de similitud y la latencia.
- **Derivación híbrida a funcionario (RF4):** Escalamiento automático cuando la similitud vectorial es inferior al umbral de confianza (`< 0.70`), además de un botón manual de contacto con Secretaría para registrar tickets.
- **Auditoría estructurada (RF5):** Registro automático de consultas, latencias, fuentes y derivaciones en archivos CSV (`logs/consultas.csv` y `logs/derivaciones.csv`).

---

## 🏗️ Arquitectura y Stack Tecnológico

El sistema sigue una arquitectura en **tres capas** desarrollada bajo el Proceso Unificado Racional (RUP):

1. **Capa de Presentación (HCI):** HTML5, CSS3 y JavaScript (interfaz de chat responsiva + modal de derivación).
2. **Capa de Servicios y Orquestación:** **Python 3** + **FastAPI** (API REST) + **LangChain** (tubería RAG y umbral de confianza $\ge 0.70$).
3. **Capa de Conocimiento y Persistencia:**
   - Base documental oficial (`docs/`).
   - Índice vectorial ligero en caché (`vector_cache.npz` y `vector_meta.json`).
   - Modelo generativo con capa de abstracción compatible con API externa (Google AI Studio / Gemini) o ejecución local con **Ollama**.
   - Persistencia de métricas en CSV (`logs/`).

---

## 📊 Resultados de Validación

El prototipo fue evaluado mediante pruebas técnicas de repetibilidad (**25 consultas × 3 ejecuciones = 75 corridas**) y una prueba piloto de usabilidad con estudiantes activos de la FISC-UTP ($n = 9$ válidos) usando la escala **System Usability Scale (SUS)**:

| Indicador | Resultado obtenido | Meta / Referencia |
| :--- | :---: | :---: |
| **Latencia media global** | $1.15 \pm 0.55\text{ s}$ | $\le 3.0\text{ s}$ |
| **Trazabilidad documental** | $60 \text{ de } 60$ respondidas | $\ge 90\%$ |
| **Derivación vectorial fuera de alcance** | $75.0\%$ ($0.47 \pm 0.40\text{ s}$) | Umbral $< 0.70$ |
| **Usabilidad global (SUS)** | $74.7 \pm 21.6 / 100$ (mediana $85.0$) | $\ge 68$ (Usable) |
| **Viabilidad económica (3 años, 10 %)** | $\text{VAN} = \$1,576.90\text{ USD}$ | $\text{B/C descontada} = 2.12$ |

---

## 📁 Estructura del Repositorio

```text
chatbot_fisc/
├── docs/                  # Documentos y reglamentos oficiales FISC-UTP (PDF/TXT)
├── static/                # Interfaz web responsiva (index.html, estilos y JS)
├── logs/                  # Registros generados en ejecución (consultas.csv, derivaciones.csv)
├── main.py                # Servidor FastAPI y motor PLN + RAG
├── vector_cache.npz       # Caché de embeddings vectoriales
├── vector_meta.json       # Metadatos de fragmentos y fuentes
├── requirements.txt       # Dependencias de Python
├── render.yaml            # Configuración opcional para despliegue en Render
└── .env.example           # Plantilla de variables de entorno
```

---

## 🚀 Instalación y Ejecución Local

### Requisitos previos
- Python 3.10 o superior
- Clave de API para el modelo generativo (por ejemplo, `GOOGLE_API_KEY`) o **Ollama** instalado localmente.

### Pasos

1. **Clonar el repositorio:**
   ```bash
   git clone https://github.com/<tu-usuario>/<nombre-del-repo>.git
   cd <nombre-del-repo>
   ```

2. **Crear y activar el entorno virtual:**
   ```bash
   python -m venv venv
   # En Windows (PowerShell):
   .\venv\Scripts\Activate.ps1
   # En Linux / macOS:
   source venv/bin/activate
   ```

3. **Instalar dependencias:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configurar variables de entorno:**
   Crea un archivo `.env` en la raíz del proyecto (no lo subas a GitHub) con tu clave:
   ```env
   GOOGLE_API_KEY=tu_api_key_aqui
   ```

5. **Iniciar el servidor:**
   ```bash
   uvicorn main:app --host 127.0.0.1 --port 8000
   ```

6. **Abrir en el navegador:**
   Accede a `http://127.0.0.1:8000` para interactuar con el asistente.

---

## ☁️ Despliegue Opcional

- **Túnel temporal (pruebas rápidas):** Con el servidor local activo, ejecuta `cloudflared tunnel --url http://127.0.0.1:8000` para obtener una URL HTTPS pública temporal.
- **Nube (Render):** El repositorio incluye `render.yaml` listo para conectar como *Web Service* en el plan gratuito de Render (solo recuerda definir `GOOGLE_API_KEY` en las variables de entorno del servicio).

---

## 👥 Autores

- **Javier A. Acuña** – Facultad de Ingeniería de Sistemas Computacionales, UTP
- **Elvis Li** – Facultad de Ingeniería de Sistemas Computacionales, UTP
- **Julián Mosquera** – Facultad de Ingeniería de Sistemas Computacionales, UTP
- **Asesora:** Ana Gloria Cordero Clark de Hernández (`ana.cordero@utp.ac.pa`)

---

## 📄 Licencia

Este proyecto se distribuye con fines académicos y de investigación aplicada en la Universidad Tecnológica de Panamá.