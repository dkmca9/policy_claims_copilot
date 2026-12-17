# Policy & Claims Copilot (LLM + RAG)

A local Streamlit prototype for policy-grounded insurance Q&A and preliminary claim pre-checks.

## 1. Requirements

- Python 3.10–3.12 recommended
- OpenAI API key
- Pinecone API key and a Pinecone index
- Internet connection for API calls

## 2. Create and activate a virtual environment (Windows PowerShell)

```powershell
py -3.11 -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, run this for the current terminal only:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\\.venv\\Scripts\\Activate.ps1
```

## 3. Configure API keys

Copy `.env.example` to `.env`:

```powershell
Copy-Item .env.example .env
```

Edit `.env` and set `OPENAI_API_KEY` and `PINECONE_API_KEY`.

Never commit `.env` or share API keys in screenshots.

## 4. Create the Pinecone index

In the Pinecone console, create a serverless index with:

- Name: `policy-claims-copilot` (or the name in `.env`)
- Dimensions: `1536`
- Metric: `cosine`
- Embedding model: `text-embedding-3-small`

The dimension must match the embedding model. If you change the embedding model, check its output dimension and recreate/configure the index accordingly.

## 5. Run the application

From the project root:

```powershell
streamlit run app.py
```

Streamlit will print a local URL, normally `http://localhost:8501`.

## 6. Index a policy

1. Open **Upload & Index**.
2. Keep namespace `sample-health-policy` or enter a unique policy/version ID.
3. Upload `data/policies/sample_health_policy.pdf`.
4. Click **Process and index PDF**.
5. Wait for the indexed-chunk confirmation.

Then open **Policy Q&A** and ask questions. Use the same namespace that was indexed.

## 7. Try these questions

- What is the waiting period for pre-existing diseases?
- What are the room rent and ICU limits?
- What is the maternity waiting period and sub-limit?
- How soon must the insurer be informed about emergency hospitalisation?
- Which documents are needed for reimbursement?
- Is dental treatment covered?
- Does this policy cover an experimental treatment?

The answer should cite policy pages. If the answer is not supported by retrieved clauses, it should say so.

## 8. Claims pre-check demo

Use a scenario such as:
- Treatment: inpatient surgery for appendicitis
- Condition: acute appendicitis
- Policy start date: 2024-01-01
- Hospitalisation date: 2026-12-01
- Claim amount: INR 150000
- Documents: discharge summary, itemised hospital bill, payment receipts

The result is a preliminary evidence summary, not a final coverage decision.

## 9. Important implementation notes

- Each policy ID is stored as a Pinecone namespace to reduce cross-policy retrieval.
- Page numbers are stored as metadata and shown with retrieved evidence.
- This prototype uses semantic top-k retrieval. Production systems should add hybrid search, reranking, policy/version access control, audit logs, document-level permissions, and stronger evaluation.
- The prototype does not automatically parse every policy schedule or calculate every deductible/co-pay/sub-limit. Such logic must be implemented and tested against the insurer's approved policy schema.
- Do not upload real customer medical or identity data to a prototype without appropriate privacy, security, consent, retention, and vendor approvals.
- Never use this prototype to issue claim approvals or denials.

## Troubleshooting

**`PINECONE_API_KEY` or `OPENAI_API_KEY` missing**  
Check `.env` is in the project root and the variable names are exact. Restart Streamlit after editing `.env`.

**Pinecone index dimension mismatch**  
Use a 1536-dimensional index for `text-embedding-3-small`.

**Pinecone document-schema error**  
The app uses external OpenAI embeddings and the Pinecone vectors API. The configured index must be a plain dense-vector index, not a document-schema/integrated-embedding index. In the Pinecone console, delete and recreate the index with a 1536 dimension and cosine metric.

**No relevant clauses found**  
Confirm the PDF was indexed into the same namespace shown in the sidebar. Re-index the PDF if needed.

**Import errors**  
Activate the virtual environment and run `pip install -r requirements.txt` again.
