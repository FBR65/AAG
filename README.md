# AAG - Agentic Augmented Generation

Ein fortschrittliches KI-System, das Retrieval-Augmented Generation (RAG), Context-Augmented Generation (CAG) und Knowledge-Augmented Generation (KAG) kombiniert.

## Features

- **RAG (Retrieval-Augmented Generation)**: Dokumentenbasierte Wissensabfrage mit Qdrant
- **CAG (Context-Augmented Generation)**: Kontextbewusste Konversationsführung
- **KAG (Knowledge-Augmented Generation)**: Wissensgraph-basierte Inferenz mit KUZU
- **Multi-Format-Unterstützung**: PDF, TXT, DOCX, MD, HTML
- **Gradio Frontend**: Benutzerfreundliche Weboberfläche mit 2 Tabs
- **OpenAI-kompatible API**: Integration mit Ollama

## Voraussetzungen

- Python 3.11+
- uv (Paketmanager)
- Ollama (LLM Service)
- Qdrant (Vektordatenbank)
- KUZU (Wissensgraph-Datenbank)

## Installation

### 1. Abhängigkeiten installieren

```bash
# Virtuelle Umgebung erstellen
uv venv

# Virtuelle Umgebung aktivieren
.venv\Scripts\activate

# Abhängigkeiten installieren
uv sync
```

### 2. Dienste starten

#### Ollama starten
```bash
# Ollama installieren (falls nicht vorhanden)
# https://ollama.com/download

# Ollama starten
ollama serve
```

#### Qdrant starten
```bash
# Qdrant Docker Container starten
docker run -d -p 6333:6333 qdrant/qdrant
```

#### KUZU starten
```bash
# KUZU wird automatisch im Dateisystem erstellt
# Kein separater Service erforderlich
```

### 3. Anwendung starten

```bash
# Hauptanwendung starten
python main.py

# Mit spezifischen Optionen
python main.py --host 0.0.0.0 --port 7860 --share
```

## Verwendung

### Web Interface

Die Anwendung bietet eine Weboberfläche mit zwei Tabs:

1. **Dokumenten-Upload**: 
   - PDF, TXT, DOCX, MD, HTML Dateien hochladen
   - Automatische Verarbeitung und Indexierung
   - Statusanzeige und Statistiken

2. **Fragen stellen**:
   - Fragen zu den hochgeladenen Dokumenten stellen
   - Integration von RAG, CAG und KAG
   - Anzeige der verschiedenen Kontext-Informationen

### API Nutzung

```python
from src.aag_pipeline import AAGPipeline

# Pipeline initialisieren
pipeline = AAGPipeline()

# Dokumente verarbeiten
result = pipeline.process_documents(["path/to/document.pdf"])

# Frage stellen
response = pipeline.query("Was ist der Hauptinhalt des Dokuments?")
```

## Architektur

### Komponenten

- **LLM Client**: OpenAI-kompatible API für Ollama
- **Embedder**: BGE-M3 für Embeddings und Similarity
- **Document Processor**: Verarbeitung verschiedener Dateiformate
- **RAG Pipeline**: Qdrant-basierte Dokumentenrecherche
- **CAG Pipeline**: Kontextbewusste Konversationsführung
- **KAG Pipeline**: KUZU-basierter Wissensgraph
- **AAG Pipeline**: Integration aller drei Strategien

### Datenfluss

1. **Dokumentenverarbeitung**: 
   - Dateien werden in Chunks zerlegt
   - Embeddings werden generiert
   - Chunks werden in Qdrant gespeichert
   - Entitäten werden im Wissensgraph erfasst

2. **Anfrageverarbeitung**:
   - RAG: Relevante Dokumente werden gefunden
   - CAG: Kontext wird aus Konversationsverlauf geladen
   - KAG: Wissensgraph wird durchsucht
   - Alle Kontexte werden kombiniert und an LLM gesendet

## Konfiguration

Die Konfiguration erfolgt in `config/settings.py`:

```python
# Ollama Einstellungen
OLLAMA_BASE_URL = "http://localhost:11434/v1/"
DEFAULT_MODEL = "llama3.2:latest"

# Qdrant Einstellungen
QDRANT_HOST = "localhost"
QDRANT_PORT = 6333

# KUZU Einstellungen
KUZU_DATABASE_PATH = "data/kuzu_db"
```

Umgebungsvariablen können die Konfiguration überschreiben:

```bash
export OLLAMA_BASE_URL="http://localhost:11434/v1/"
export DEFAULT_MODEL="qwen2.5:latest"
export QDRANT_HOST="localhost"
export QDRANT_PORT="6333"
```

## Entwicklung

### Tests ausführen

```bash
# Tests installieren
uv add --group dev pytest pytest-asyncio black flake8 mypy

# Tests ausführen
pytest tests/

# Code formatieren
black src/ tests/

# Code linten
flake8 src/ tests/

# Typ-Prüfung
mypy src/
```

### Projektstruktur

```
AAG/
├── src/                    # Quellcode
│   ├── llm_client.py      # LLM Client
│   ├── embedder.py        # Embeddings
│   ├── document_processor.py  # Dokumentenverarbeitung
│   ├── rag_pipeline.py    # RAG Pipeline
│   ├── cag_pipeline.py    # CAG Pipeline
│   ├── kag_pipeline.py    # KAG Pipeline
│   └── aag_pipeline.py    # Haupt-Pipeline
├── config/                # Konfiguration
│   └── settings.py        # Einstellungen
├── app/                   # Frontend
│   └── frontend.py        # Gradio Interface
├── tests/                 # Tests
│   └── test_basic.py      # Grundlegende Tests
├── data/                  # Daten
├── logs/                  # Logs
├── main.py               # Hauptanwendung
└── pyproject.toml        # Projekt-Konfiguration
```

## Troubleshooting

### Häufige Probleme

1. **Ollama nicht erreichbar**
   ```bash
   # Ollama starten
   ollama serve
   
   # Modelle herunterladen
   ollama pull llama3.2:latest
   ollama pull bge-m3
   ```

2. **Qdrant nicht erreichbar**
   ```bash
   # Qdrant Container starten
   docker run -d -p 6333:6333 qdrant/qdrant
   ```

3. **KUZU Datenbankfehler**
   ```bash
   # Datenbank-Verzeichnis bereinigen
   rm -rf data/kuzu_db
   
   # Anwendung neu starten
   python main.py
   ```

### Logs

Logs werden im `logs/` Verzeichnis gespeichert.

## Lizenz

Dieses Projekt ist unter der AGPLv3-Lizenz lizenziert.
