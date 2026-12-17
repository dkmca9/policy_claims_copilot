import os
import tempfile
from pathlib import Path
from datetime import date
import streamlit as st
from policy_copilot.config import PINECONE_INDEX_NAME, required_env
from policy_copilot.ingestion import ingest_pdf
from policy_copilot.vectorstore import index_documents
from policy_copilot.rag import answer_question
from policy_copilot.claims import run_claim_precheck

st.set_page_config(page_title="Policy & Claims Copilot", page_icon="🛡️", layout="wide")

st.title("🛡️ Policy & Claims Copilot")
st.caption("Policy-grounded answers and preliminary claims pre-checks powered by LLM + RAG.")

with st.sidebar:
    st.header("Configuration")
    st.write(f"**Pinecone index:** `{PINECONE_INDEX_NAME}`")
    st.info("Add API keys to `.env`, create the Pinecone index, then index a policy PDF.")
    policy_id = st.text_input("Policy namespace / ID", value="sample-health-policy")
    policy_name = st.text_input("Policy display name", value="Sample Health Insurance Policy")
    st.caption("Use a unique namespace for each policy document/version.")

tab_upload, tab_qa, tab_claim = st.tabs([
    "📄 Upload & Index", "💬 Policy Q&A", "🧾 Claims Pre-check"
])

with tab_upload:
    st.subheader("Upload an insurance policy PDF")
    st.write("The PDF is split into chunks, embedded, and stored in your Pinecone namespace.")
    uploaded = st.file_uploader("Choose policy PDF", type=["pdf"], key="policy_pdf")
    if st.button("Process and index PDF", type="primary", disabled=uploaded is None):
        try:
            required_env("OPENAI_API_KEY")
            required_env("PINECONE_API_KEY")
            with st.spinner("Extracting, chunking, embedding and indexing..."):
                suffix = Path(uploaded.name).suffix
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp.write(uploaded.getvalue())
                    tmp_path = tmp.name
                try:
                    chunks = ingest_pdf(tmp_path, policy_id, policy_name)
                    count = index_documents(chunks, policy_id)
                finally:
                    os.unlink(tmp_path)
            st.success(f"Successfully indexed {count} text chunks in namespace `{policy_id}`.")
            st.session_state["active_policy_id"] = policy_id
            st.session_state["active_policy_name"] = policy_name
        except Exception as exc:
            st.error(f"Indexing failed: {exc}")
            st.exception(exc)

with tab_qa:
    st.subheader("Ask questions about your policy")
    active_id = st.session_state.get("active_policy_id", policy_id)
    st.caption(f"Searching namespace: `{active_id}`")
    question = st.text_area(
        "Your question",
        placeholder="Example: What is the waiting period for pre-existing diseases?",
        height=100,
    )
    if st.button("Get policy answer", type="primary", key="ask"):
        if not question.strip():
            st.warning("Enter a question first.")
        else:
            try:
                with st.spinner("Retrieving policy clauses and generating a grounded answer..."):
                    result = answer_question(active_id, question.strip())
                st.markdown("### Answer")
                st.markdown(result["answer"])
                with st.expander(f"Retrieved source excerpts ({len(result['sources'])})"):
                    for source in result["sources"]:
                        st.markdown(
                            f"**[{source['number']}] {source['policy_name']} — "
                            f"Page {source['page']}**"
                        )
                        st.caption(source["source_file"])
                        st.write(source["text"])
                        st.divider()
            except Exception as exc:
                st.error(f"Question answering failed: {exc}")
                st.exception(exc)

with tab_claim:
    st.subheader("Pre-check a claim scenario")
    st.warning("This tool provides preliminary information only. It does not approve or reject claims.")
    with st.form("claim_form"):
        c1, c2 = st.columns(2)
        with c1:
            treatment = st.text_input("Treatment / procedure", placeholder="e.g. appendectomy")
            condition = st.text_input("Condition / diagnosis", placeholder="e.g. acute appendicitis")
            policy_start = st.date_input("Policy start date", value=date(2024, 1, 1))
        with c2:
            hospitalisation = st.date_input("Hospitalisation date", value=date.today())
            amount = st.number_input("Estimated claim amount (₹)", min_value=0, value=100000, step=5000)
            submitted = st.multiselect(
                "Documents currently available",
                [
                    "Claim form", "Policy card", "Government ID",
                    "Doctor prescription", "Admission notes",
                    "Discharge summary", "Itemised hospital bill",
                    "Payment receipts", "Diagnostic reports",
                    "Pharmacy bills", "Bank details"
                ],
            )
        submitted_form = st.form_submit_button("Run claims pre-check", type="primary")

    if submitted_form:
        if not treatment.strip() or not condition.strip():
            st.warning("Enter both treatment and condition/diagnosis.")
        elif hospitalisation < policy_start:
            st.error("Hospitalisation date cannot be earlier than the policy start date.")
        else:
            claim = {
                "treatment": treatment.strip(),
                "condition": condition.strip(),
                "policy_start_date": policy_start.isoformat(),
                "hospitalisation_date": hospitalisation.isoformat(),
                "claim_amount": f"INR {amount:,.0f}",
                "submitted_documents": submitted,
            }
            try:
                with st.spinner("Checking relevant policy clauses..."):
                    result = run_claim_precheck(
                        st.session_state.get("active_policy_id", policy_id), claim
                    )
                st.markdown("### Preliminary assessment")
                st.markdown(result["assessment"])
                with st.expander(f"Evidence retrieved ({len(result['sources'])} excerpts)"):
                    for source in result["sources"]:
                        st.markdown(
                            f"**[{source['number']}] {source['policy_name']} — "
                            f"Page {source['page']}**"
                        )
                        st.write(source["text"])
                        st.divider()
            except Exception as exc:
                st.error(f"Claims pre-check failed: {exc}")
                st.exception(exc)

st.divider()
st.caption(
    "Prototype notice: Sample policy terms are fictional. Verify all policy wording, "
    "citations, limits and claim decisions with the insurer's authorised team."
)
