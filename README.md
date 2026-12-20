# ClauseBreaker — Student Lease Break Advisor

**Applied generative AI · Dual-index RAG · Document intelligence**

[Source application](app.py) · [Dependencies](requirements.txt)

## Check grounding with a fictional lease

Create a text PDF containing “The tenant must give 45 days of written notice.” Ask how much notice the contract specifies and inspect the source tag. Then ask about a pet fee that the document never mentions. A useful answer distinguishes a missing term from a zero fee. These are proposed manual checks, not measured model results.

The interface sends text to Google. Use invented clauses only. Repeated embedding calls add latency and may incur charges. Cached indexes can reduce repeat work but require isolation between users.

## Overview

ClauseBreaker is a Streamlit prototype that helps students explore early lease termination questions by retrieving passages from their uploaded agreement and a small, state-specific legal knowledge base. It generates an informational response using Gemini; it is not legal advice or a comprehensive legal research service.

## System architecture

```mermaid
flowchart TD
    U[Streamlit interface] --> D[PDF or DOCX upload]
    U --> S[NY or CA selection]
    D --> P[PyPDFLoader or Docx2txtLoader]
    S --> L[Hardcoded statute summaries]
    P --> C[Recursive text splitting]
    L --> C2[Recursive text splitting]
    C --> E[Google text embeddings]
    C2 --> E2[Google text embeddings]
    E --> F[Lease FAISS index]
    E2 --> G[Law FAISS index]
    U --> Q[User question]
    Q --> F
    Q --> G
    F -->|Top 4| H[Source-tagged context]
    G -->|Top 2| H
    H --> M[Gemini 2.5 Flash]
    Q --> M
    M --> R[Streamlit response]
```

## Implementation workflow

| Stage | Implementation |
| --- | --- |
| Upload | PDF and DOCX supported; temporary files are removed in a finally block |
| Chunking | 1,000 characters, 200-character overlap, separators include Section and Clause |
| Embedding | models/text-embedding-004, batches of five, two-second pauses |
| Storage | Separate in-memory FAISS indexes, cached with Streamlit |
| Retrieval | Similarity search: four lease chunks and two law chunks requested |
| Generation | Gemini 2.5 Flash, temperature 0, source-tagged context |
| Output | Termination possibilities, notice, penalties, requested citations and disclaimer |

The dual-index design reserves retrieval capacity for both document types rather than letting one corpus dominate the result. Batch pauses reduce request pressure but do not guarantee that rate limits will be avoided.

## Technology stack

| Layer | Technology |
| --- | --- |
| UI | Streamlit |
| Document processing | LangChain, pypdf, docx2txt |
| Embeddings | Google Generative AI |
| Vector retrieval | FAISS |
| Generation | Gemini 2.5 Flash |
| Configuration | python-dotenv, Streamlit Secrets |

## Repository structure

- [app.py](app.py): interface, ingestion, indexing, retrieval and response generation.
- [requirements.txt](requirements.txt): Python dependencies.
- [morgan_lewis.ipynb](morgan_lewis.ipynb): companion notebook.
- [Original architecture image](acrhitect_diagram.png): earlier design reference.

## Local setup

Prerequisites: Python, pip and a Google API key with access to the models referenced in the application.

```bash
git clone https://github.com/Lokeshkanna7/ClauseBreaker.git
cd ClauseBreaker
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and set `GOOGLE_API_KEY` locally (never commit the real key). Streamlit Secrets is also supported.

```bash
streamlit run app.py
```

Select New York or California, upload a non-sensitive sample lease, and ask a question about early termination or notice requirements.

## Evaluation and limitations

- Legal knowledge consists of a handful of hardcoded summaries, not a verified, continuously updated statute collection.
- Citations are requested through prompting; no independent citation validator or evidence threshold is implemented.
- Scanned PDFs may require OCR, which is not implemented.
- Uploaded text is transmitted to Google's embedding and generation services; avoid uploading sensitive material without understanding those services' privacy terms. Cached resources warrant a privacy review before multi-user deployment.
- Model availability, API quotas and unpinned dependencies may affect reproducibility.
- No quantitative retrieval or answer-quality benchmark is established by this source audit.
- Setup and live model calls were not executed during this documentation update.

## Future improvements

Add authoritative versioned legal sources, citation validation, abstention for weak evidence, privacy-aware cache isolation, evaluation datasets and pinned dependencies.

## License

See [LICENSE](LICENSE).

[Lokesh Kanna Rajaram](https://github.com/Lokeshkanna7) · [LinkedIn](https://www.linkedin.com/in/lokeshkannarajaram/) · [Portfolio](https://lokeshkanna7.github.io/Lokesh-kanna-rajaram/)
