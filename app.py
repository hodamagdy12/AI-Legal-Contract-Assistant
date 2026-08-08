import hashlib
import io
import streamlit as st
import os

from langchain_groq import ChatGroq
from langgraph.prebuilt import create_react_agent

from services.pdf_service import extract_text_from_pdf
from services.qa_service import answer_question, set_rag_index
from services.rag_service import build_rag_index, retrieve_relevant_chunks
from services.summarization_service import generate_summary, test_groq_connection

st.set_page_config(page_title="AI Legal Contract Assistant")

FEATURES = [
    "Legal Question Answering",
    "Contract Summarization",
    "Clause Extraction",      
    "Risk Detection",         
    "Contract Comparison",
]

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")

def clear_feature_results():
    st.session_state.chat_messages = []
    st.session_state.summary_result = None
    st.session_state.agent_result = None

def clear_document():
    st.session_state.pdfs_data = {}
    st.session_state.pdfs_errors = {}
    st.session_state.rag_indices = {}
    st.session_state.pdf_uploader_key += 1
    clear_feature_results()

def clear_chat():
    st.session_state.chat_messages = []

def show_pdf_result():
    pdfs_data = st.session_state.get("pdfs_data")

    if not pdfs_data:
        st.info("Upload a PDF contract from the sidebar to extract its text.")
        return

    if st.session_state.get("pdfs_errors"):
        for file_name, error_msg in st.session_state.pdfs_errors.items():
            st.error(f"Error processing '{file_name}': {error_msg}")

    if pdfs_data:
        st.subheader("Uploaded Contracts")

        for file_name, pdf_data in st.session_state.pdfs_data.items():
            st.write(f"**Contract Name:** {file_name}")
            st.write(f"**Number of pages:** {pdf_data['page_count']}")
            st.write(f"**Characters:** {pdf_data['character_count']}")
            st.success("PDF text was extracted successfully.")

            with st.expander(f"Preview Extracted Text ({file_name})"):
                st.text_area(
                    "First 1500 characters",
                    pdf_data["full_text"][:1500],
                    height=300,
                    disabled=True,
                    key=f"preview_{file_name}",
                )
            st.divider()


# --- Smart Agents Features ---

def clause_extraction_tool_rag(rag_index, groq_api_key: str) -> str:
    search_query = "Termination, Cancellation, Liability, Indemnification, Payment Terms, Penalties, Intellectual Property, Confidentiality"
    
    # Retrieve top K chunks to save tokens and focus the AI on relevant sections
    relevant_chunks = retrieve_relevant_chunks(rag_index, search_query, top_k=6)
    context = "\n\n".join([chunk['text'] for chunk in relevant_chunks])

    llm = ChatGroq(groq_api_key=groq_api_key, model_name="llama-3.3-70b-versatile", temperature=0.1)

    prompt = (
        "You are an expert AI Legal Assistant.\n"
        "Based ONLY on the provided retrieved context, extract and summarize key clauses under these headers:\n"
        "1. Termination & Cancellation\n"
        "2. Liability & Indemnification\n"
        "3. Payment Terms & Penalties\n"
        "4. Intellectual Property & Confidentiality\n"
        "If a clause is not found in the context, clearly state 'Not mentioned'.\n\n"
        f"Retrieved Context:\n{context}"
    )

    res = llm.invoke(prompt)
    return res.content

def risk_detection_tool(contract_text: str, groq_api_key: str) -> str:
    llm = ChatGroq(groq_api_key=groq_api_key, model_name="llama-3.3-70b-versatile", temperature=0.1)
    prompt = (
        "You are an expert AI Legal Risk Evaluator.\n"
        "Analyze the contract text and perform a comprehensive risk assessment:\n"
        "1. **Overall Risk Score**: Rate from 1 to 10 with a short verdict.\n"
        "2. **High Risks (Red Flags)**: List uncapped liability, strict penalties, or unfair termination terms.\n"
        "3. **Medium/Low Risks**: List ambiguous clauses or tight operational deadlines.\n"
        "4. **Actionable Recommendations**: Suggest specific clause rewrites to lower the risk.\n\n"
        f"Contract Text:\n{contract_text}"
    )
    res = llm.invoke(prompt)
    return res.content

def run_agent_feature(feature_name: str, selected_contract: str, groq_api_key: str) -> str:
    if not groq_api_key:
        return "⚠️ Groq API Key is missing. Please enter it in the sidebar."

    contract_text = st.session_state.pdfs_data[selected_contract]["full_text"]
    rag_index = st.session_state.rag_indices[selected_contract]

    try:
        if feature_name == "Clause Extraction":
            return clause_extraction_tool_rag(rag_index, groq_api_key)
        elif feature_name == "Risk Detection":
            return risk_detection_tool(contract_text, groq_api_key)
        else:
            return "❌ Invalid feature selected."
    except Exception as e:
        return f"❌ Error during execution: {str(e)}"

def advanced_agent_ui(feature_name):
    st.header(feature_name)

    if not st.session_state.get("pdfs_data"):
        st.warning("Please upload and extract a PDF contract first.")
        return

    contract_names = list(st.session_state.pdfs_data.keys())
    selected_contract = st.selectbox(f"Select a contract for {feature_name}:", contract_names)
    groq_api_key = os.getenv("GROQ_API_KEY", "")

    if st.button(f"Run {feature_name}"):
        with st.spinner(f"Running AI Agent for {feature_name}..."):
            try:
                result = run_agent_feature(feature_name, selected_contract, groq_api_key)
                st.session_state.agent_result = result
            except Exception as error:
                st.error(f"Unexpected error: {type(error).__name__}: {error}")

    if st.session_state.get("agent_result"):
        st.subheader("Result")
        st.write(st.session_state.agent_result)


# --- QA and Summarization Features ---

def legal_question_answering():
    st.header("Legal Question Answering")
    st.button("Clear Chat", on_click=clear_chat)

    if not st.session_state.get("pdfs_data"):
        st.warning("Please upload and extract a PDF contract before asking questions.")
        return

    contract_names = list(st.session_state.pdfs_data.keys())
    selected_contract = st.selectbox("Select a contract to ask about:", contract_names)

    if selected_contract not in st.session_state.get("rag_indices", {}):
        st.info("The question answering index is not ready yet.")
        return

    set_rag_index(st.session_state.rag_indices[selected_contract])

    for message in st.session_state.chat_messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])
            if message["role"] == "assistant":
                show_sources(message.get("sources", []))

    question = st.chat_input("Ask a legal question about the uploaded contract")

    if question:
        st.session_state.chat_messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):
            with st.spinner("Searching the contract and generating an answer..."):
                try:
                    result = answer_question(question)
                    st.write(result["answer"])
                    show_sources(result["sources"])
                    st.session_state.chat_messages.append({
                        "role": "assistant",
                        "content": result["answer"],
                        "sources": result["sources"],
                    })
                except Exception as error:
                    st.error(f"Unexpected error: {type(error).__name__}: {error}")

def contract_summarization():
    st.header("Contract Summarization")

    if not st.session_state.get("pdfs_data"):
        st.warning("Please upload and extract a PDF contract before generating a summary.")
        return

    contract_names = list(st.session_state.pdfs_data.keys())
    selected_contract = st.selectbox("Select a contract to summarize:", contract_names)
    summary_type = st.selectbox("Choose summary type", ["Short Summary", "Detailed Summary", "Key Points"])
    contract_text = st.session_state.pdfs_data[selected_contract]["full_text"]

    if st.button("Generate Summary"):
        st.session_state.summary_result = None

        if not contract_text.strip():
            st.error("The extracted contract text is empty.")
        else:
            with st.spinner(f"Generating summary for {selected_contract}..."):
                try:
                    test_groq_connection()
                    st.success("Groq connection successful.")
                    st.session_state.summary_result = generate_summary(contract_text, summary_type)
                except Exception as error:
                    st.error(f"Unexpected error: {type(error).__name__}: {error}")

    if st.session_state.summary_result:
        st.subheader("Generated Summary")
        st.write(st.session_state.summary_result)

def show_future_feature_message(selected_feature):
    st.header(selected_feature)
    st.info(
        "This feature is not implemented yet. The current phase supports PDF upload, "
        "text extraction, contract summarization, legal question answering, risk detection, and clause extraction."
    )


# --- Contract Comparison Features ---

def run_general_comparison(selected_files, groq_api_key):
    # Map-Reduce Approach: Use short, pre-generated summaries instead of full PDF text to drastically save API tokens.
    llm = ChatGroq(groq_api_key=groq_api_key, model_name="llama-3.3-70b-versatile", temperature=0.2)
    context = ""
    
    for file_name in selected_files:
        summary = st.session_state.pdfs_data[file_name].get("summary", "")
        if not summary:
            # Fallback strategy: if summary isn't available, fetch the first 1000 characters only
            summary = st.session_state.pdfs_data[file_name].get("full_text", "")[:1000] + "... (Summary not generated yet)"
        context += f"--- Contract: {file_name} ---\n{summary}\n\n"
    
    prompt = f"""
    You are an expert Legal AI. Compare the following contract summaries.
    Highlight the main differences in scope, terms, and parties involved.
    Be concise and use bullet points.
    
    Summaries:
    {context}
    """
    response = llm.invoke(prompt)
    return response.content

def run_qa_comparison(selected_files, question, groq_api_key):
    # Multi-RAG Approach: Query each contract's index separately to prevent data overlapping and confusion.
    llm = ChatGroq(groq_api_key=groq_api_key, model_name="llama-3.3-70b-versatile", temperature=0.3)
    context = ""
    missing_indexes = []
    
    for file_name in selected_files:
        try:
            rag_index = st.session_state.rag_indices[file_name]
            relevant_chunks = retrieve_relevant_chunks(rag_index, question, top_k=3)
            chunk_text = "\n".join([chunk['text'] for chunk in relevant_chunks])
            context += f"--- Contract: {file_name} ---\n{chunk_text}\n\n"
        except KeyError:
            # Error Handling: Catch KeyError to prevent the app from crashing if a file isn't extracted yet.
            missing_indexes.append(file_name)
            
    if missing_indexes:
        return f"⚠️ **Sorry!** It seems you haven't extracted these files yet: `{', '.join(missing_indexes)}`. Please click 'Extract' for them first."

    # Prompt Engineering: Guide the AI to act as a smart agent, reject general questions, and rely strictly on the retrieved context.
    prompt = f"""
    You are a highly intelligent, polite, and helpful Legal AI Assistant chatting with a user about contract comparisons.
    
    User's Input: "{question}"
    
    Instructions for your response:
    1. Evaluate the user's input. Is it a general greeting (e.g., "hi", "hello")? If so, reply politely and ask them what specific clause they would like to compare.
    2. Is the user asking for a broad summary or general similarities? 
       -> IF YES: DO NOT try to answer from the text. Instead, reply politely: "It seems you are looking for a general overview! 🔍 To get the best results and save time, please click the **'Get General Comparison Points'** button above the chat."
    3. Is the user asking a specific, detailed question (e.g., "What is the notice period?")? 
       -> IF YES: Answer it meticulously using ONLY the 'Retrieved Text' provided below. 
    4. If the question is specific, but the exact answer is NOT in the 'Retrieved Text', politely explain that this specific detail isn't clearly stated in the retrieved clauses.
    
    Retrieved Text for Context:
    {context}
    """
    
    response = llm.invoke(prompt)
    return response.content


def compare_contract_shape():
    # UI Validation: Check if there are at least two processed documents available in the system.
    st.header("Contract Comparison")
    uploaded_files_list = list(st.session_state.get("pdfs_data", {}).keys())

    if len(uploaded_files_list) < 2:
        st.warning("⚠️ Please upload and extract at least 2 files from the sidebar to use this feature.")
        return  

    st.write("Select contracts to compare:")
    selected_files = st.multiselect(
        "Files to compare (click 'X' to remove a file):",
        options=uploaded_files_list,
        default=uploaded_files_list[:2]
    )

    if len(selected_files) >= 2:
        start_contract_comparison(selected_files)
    else:
        st.info("ℹ️ Please select at least 2 files from the dropdown to start the comparison.")

def start_contract_comparison(list_of_files):
    groq_api_key = os.getenv("GROQ_API_KEY", "")
    if not groq_api_key:
        st.error("⚠️ Groq API Key is missing. Please enter it in the sidebar.")
        return

    st.divider()
    st.success(f"✅ Ready to compare: {', '.join(list_of_files)}")

    if st.button("🔍 Get General Comparison Points"):
        with st.spinner("Analyzing and comparing contracts..."):
            try:
                ai_general_result = run_general_comparison(list_of_files, groq_api_key)
                st.markdown("### 📊 General Comparison Results:")
                st.info(ai_general_result)
            except Exception as e:
                st.error(f"Error during general comparison: {str(e)}")

    st.divider()
    st.subheader("💬 Comparison Chat Box")
    
    # State Persistence: Initialize compare_chat array to keep message history alive during reruns.
    if "compare_chat" not in st.session_state:
        st.session_state.compare_chat = []

    for msg in st.session_state.compare_chat:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

    compare_question = st.chat_input("Ask a specific question (e.g., What is the notice period?)")
    
    if compare_question:
        st.session_state.compare_chat.append({"role": "user", "content": compare_question})
        with st.chat_message("user"):
            st.write(compare_question)

        with st.chat_message("assistant"):
            with st.spinner("Analyzing clauses across contracts..."):
                try:
                    ai_chat_response = run_qa_comparison(list_of_files, compare_question, groq_api_key)
                    st.write(ai_chat_response)
                    
                    st.session_state.compare_chat.append({"role": "assistant", "content": ai_chat_response})
                except Exception as e:
                    st.error(f"Error answering question: {str(e)}")


# --- Session State Initialization ---

# Initialize global dictionaries and variables cleanly using a loop.
for key, default_value in {
    "pdfs_data": {},
    "pdfs_errors": {},
    "rag_indices": {},
    "pdf_uploader_key": 0,
    "chat_messages": [],
    "summary_result": None,
    "agent_result": None,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default_value


# --- Application UI & Logic Router ---

st.title("AI Legal Contract Assistant")
st.write("This system will help users analyze legal contracts by supporting common review tasks.")
st.warning("This application is for informational purposes only and does not replace professional legal advice.")

with st.sidebar:
    st.header("⚙️ Settings")
    user_api_key = st.text_input("Enter Groq API Key:", type="password")

    if user_api_key:
        os.environ["GROQ_API_KEY"] = user_api_key.strip()

    st.divider()

    st.header("📄 Controls")
    uploaded_file = st.file_uploader(
        "Upload PDF Contract",
        type=["pdf"],
        accept_multiple_files=True,
        key=f"pdf_upload_{st.session_state.pdf_uploader_key}",
    )
    selected_feature = st.selectbox("Select Feature", FEATURES)
    st.button("Clear Document", on_click=clear_document)

# Prevent redundant processing by checking if the file is already in pdfs_data
if uploaded_file:
    for file in uploaded_file:
        if file.name not in st.session_state.pdfs_data and file.name not in st.session_state.pdfs_errors:
            try:
                pdf_data = extract_text_from_pdf(file)
                st.session_state.pdfs_data[file.name] = pdf_data

                with st.spinner(f"Preparing index for {file.name}..."):
                    st.session_state.rag_indices[file.name] = build_rag_index(pdf_data["pages"])

            except ValueError as error:
                st.session_state.pdfs_errors[file.name] = str(error)

show_pdf_result()

# Dynamic Routing: Direct the user to the correct feature based on their sidebar selection.
if selected_feature == "Legal Question Answering":
    legal_question_answering()
elif selected_feature == "Contract Summarization":
    contract_summarization()
elif selected_feature == "Clause Extraction":
    advanced_agent_ui(selected_feature)
elif selected_feature == "Risk Detection":
    advanced_agent_ui(selected_feature)
elif selected_feature == "Contract Comparison":
    compare_contract_shape()
else:
    show_future_feature_message(selected_feature)