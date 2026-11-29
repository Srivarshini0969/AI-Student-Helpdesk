# AI-Based Student Helpdesk Using LangChain, LlamaIndex, and AutoGen

**Course:** Building Agentic AI Systems  
**Course code:** 24CSEN4121  
**Faculty:** Dr. Srikanth Thota  
**Deadline:** 21 October 2026

## Problem statement

Students often need to search handbooks, examination rules, academic regulations,
fee information, and certificate procedures across multiple documents. This
project provides a local-document chatbot that retrieves relevant passages,
answers only from those passages, and identifies the supporting source files.

## Objectives

- Load searchable text and PDF documents from `data/`.
- Preserve source filenames and PDF page metadata where the reader provides it.
- Ground answers in retrieved passages and abstain when evidence is unavailable.
- Coordinate the retrieval-and-answer tool through an AutoGen AgentChat agent.
- Provide a Streamlit interface for chat, document upload, and index rebuilds.
- Keep API credentials in a local environment file rather than source code.

## Important: sample files are not college policy

Workspace inspection found no official college policy documents. The workspace
also contains a [course case-study PDF](./docs/AI-Based_Student_Help_desk.pdf),
which describes this assignment and includes an illustrative bonafide example;
it is not an official procedure source and is intentionally not indexed. The
files named `DEMO_ONLY_*.txt` are fictional samples, explicitly marked as
**DEMO ONLY**, and all contain example values that are not actual college
regulations. The application labels answers drawn from those files as
demo-only. Do not rely on them for attendance, fees, deadlines, or
administrative procedures.

To use genuine information, remove the `DEMO_ONLY_*.txt` samples from `data/`
using File Explorer, copy in the college's official PDF/TXT/MD documents, and
rebuild the index. Check that the uploaded documents are current and approved
for use. Documents stay in this local project directory; they are sent to the
Gemini service only as retrieved excerpts when a live answer is requested.

## Architecture

```mermaid
flowchart TD
    Student[Student] --> UI[Streamlit chat UI]
    UI --> Coordinator[AutoGen AgentChat coordinator]
    Coordinator -->|tool call| Tool[Document-grounded QA tool]
    Tool --> Retriever[LlamaIndex SimpleKeywordTableIndex]
    Docs[(data: PDF / TXT / MD)] --> Retriever
    Retriever -->|passages + filename/page metadata| QA[LangChain QA chain]
    QA --> Gemini[Google Gemini API]
    Gemini --> QA
    QA --> Tool
    Tool --> Coordinator
    Coordinator --> UI
    Retriever --> Storage[(storage: persisted index)]
```

### Framework roles and integration notes

- **LlamaIndex** loads PDF and text files, extracts nodes with document metadata,
  builds a `SimpleKeywordTableIndex`, retrieves relevant nodes, and persists
  the index in `storage/`. Keyword indexing works without an embedding API or
  an LLM, so retrieval and its tests can run offline.
- **LangChain** assembles the retrieved evidence and the student question into
  a constrained prompt and calls `ChatGoogleGenerativeAI` for a Gemini answer.
  With no retrieved passages, the pipeline returns an explicit abstention
  without invoking any model.
- **AutoGen AgentChat** runs a coordinator `AssistantAgent` with a real
  `answer_from_college_documents` tool. The coordinator must invoke that tool;
  the application returns its grounded result rather than allowing the
  coordinator to add unsupported claims.
- The LangChain Gemini integration uses Google's `google-genai`-based supported
  integration. AutoGen's configured `OpenAIChatCompletionClient` talks to
  Google's documented OpenAI-compatible Gemini endpoint because AutoGen's
  OpenAI client is the available adapter here; it is still Gemini, but it is
  not AutoGen's native Google GenAI model client. Tool/function calling must
  be available for the configured Gemini model and API account.

## Project structure

```text
.
├── app.py
├── data/                     # Supported local source documents
├── evaluation.csv            # Ten evaluation questions; no fabricated scores
├── requirements.txt
├── src/
│   ├── agents.py             # AutoGen AgentChat coordinator/tool
│   ├── config.py
│   ├── document_index.py     # LlamaIndex loading/index/retrieval
│   └── qa_pipeline.py        # LangChain grounded Gemini pipeline
├── storage/                  # Persisted local LlamaIndex index (ignored by Git)
└── test_helpdesk.py
```

## Installation

Python 3.12 is preferred. If available, create the project environment using:

```powershell
py -3.12 -m venv .venv
```

This workspace initially had only Python 3.14.5 available, so use that
project-local interpreter if 3.12 is not installed:

```powershell
py -3.14 -m venv .venv
```

Activate the environment and install dependencies:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell policy prevents activation, invoke the project interpreter
directly instead:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The application has been written to use current compatible package APIs. The
actual installed dependency versions and test outcome are recorded at the end
of this README after validation in this workspace.

## API configuration

1. Create a Gemini API key in Google AI Studio.
2. Copy `.env.example` to `.env`.
3. Set `GEMINI_API_KEY` in `.env`; do not paste a key into source code or chat.
4. Optionally change `GEMINI_MODEL` to a model enabled for your account.

For example, the local `.env` file should contain:

```dotenv
GEMINI_API_KEY=your_actual_key_here
GEMINI_MODEL=gemini-2.5-flash
```

`.env` is excluded by `.gitignore`. When the key is absent, the app still starts
and can retrieve documents; an attempt to generate a live answer displays a
configuration message. Retrieval-only tests do not require a key.

## Add college documents

- Copy official PDF, TXT, or Markdown (`.md`) files into `data/`, or use the
  sidebar uploader for those file types (up to 20 MB per file).
- In the app, click **Add documents and rebuild index** after uploading, or
  **Rebuild index from data folder** after copying files manually.
- The sidebar lists available document filenames. Answers list source filenames
  and PDF page numbers when page metadata is available.
- The rebuild control indexes the complete `data/` directory; remove the
  included `DEMO_ONLY_*.txt` files before relying on official content.
- Scanned/image-only PDFs may need OCR before they contain searchable text.

## Run

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The app opens in a browser. Example questions include:

- How do I apply for a bonafide certificate?
- How do I register for examinations?
- What attendance requirement is stated?
- Where can I get a fee receipt?
- What are the library timings?
- What does the handbook say about academic regulations?

These are examples only; responses from the included sample documents are
prefixed with **DEMO ONLY — not official college policy**.

## Evaluation

`evaluation.csv` contains ten questions covering bonafide certificates,
examination registration, attendance, fee receipts, library timings, course
registration deadlines, transfer certificates, academic regulations, a
cross-document question, and a question that should be unanswerable.

Run the automated, offline-capable tests with:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

The tests verify retrieval, source filenames, persisted-index reload, unknown
question abstention, a mocked LangChain answer, demo labeling, and missing-key
handling. They do not claim that live Gemini requests succeeded. A live
end-to-end check requires a valid `GEMINI_API_KEY` and network access.

## Limitations and troubleshooting

- Keyword matching is intentionally simple and may miss paraphrases or
  semantically related wording. Use clear questions and current source
  documents; a future extension could add local embeddings or a managed vector
  store.
- PDF support depends on extractable text. Scanned files need OCR.
- The model may still phrase retrieved facts imperfectly; verify consequential
  requirements against the linked source document and the college office.
- The supplied demo samples are fictional and must be removed for real use.
- If index loading fails, use the rebuild button after checking that the
  documents are readable. The index is local under `storage/`.
- If answers fail because of credentials, verify that `.env` is next to
  `app.py`, contains `GEMINI_API_KEY`, and that the key/model are enabled.
- If AutoGen tool calls are rejected, confirm that the configured Gemini model
  supports function calling through Google's OpenAI-compatible endpoint and
  update `GEMINI_MODEL` if needed.
- API/network errors are surfaced in the app; secret values are not displayed.

## Validation record

- Python 3.14.5 was available; Python 3.12 was not installed. Dependencies were
  installed in the project-local `.venv`, and `pip check` reported no broken
  requirements.
- Installed framework versions: LlamaIndex Core 0.14.25 and file readers
  0.5.6; LangChain 1.4.6 and `langchain-google-genai` 4.4.2; AutoGen AgentChat
  and extensions 0.7.5; Streamlit 1.66.0.
- `python -m pytest -q`: **8 passed**. The test suite includes all ten rows in
  `evaluation.csv`, checks relevant retrieval versus abstention, confirms
  source filenames and persisted-index reload, and tests a mocked LangChain
  response and missing-key errors. A mocked AutoGen model client exercises a
  real AgentChat `AssistantAgent` function call through the document-answering
  tool, LlamaIndex retrieval, and the mocked LangChain answer pipeline without
  a network request.
- The ten evaluation questions returned the expected retrieval/abstention
  outcome: **10/10 cases matched** in the automated evaluation test.
- A temporary-directory PDF smoke test indexed all 4 pages of the course
  case-study PDF and retrieved source page labels; that file was not copied
  into `data/` or used as an official policy source.
- Streamlit AppTest rendered the project title without script exceptions and
  showed explicit `GEMINI_API_KEY` setup guidance after submitting a question
  with no key configured. The running Streamlit server also responded with
  HTTP 200.
- LangChain's Gemini model and AutoGen's Gemini-compatible client/agent
  constructed successfully with a placeholder credential; no successful live
  model request was made. **Live Gemini answering remains unverified** until
  a valid local API key is configured.
