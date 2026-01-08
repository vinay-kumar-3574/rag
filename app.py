import os
import json
from flask import Flask, request, jsonify
from flask_cors import CORS
from dotenv import load_dotenv

# LangChain Imports
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain

load_dotenv()

app = Flask(__name__)

# IMPORTANT: Strict CORS to allow your local file to talk to the server
CORS(app, resources={r"/*": {"origins": "*"}}, supports_credentials=True)

# --- Global Logic ---
retriever = None
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.3)
schemes_data = []

def initialize_rag():
    global retriever, schemes_data
    # Get the current directory
    base_dir = os.path.dirname(os.path.abspath(__file__))
    pdf_path = os.path.join(base_dir, "data")
    schemes_json_path = os.path.join(base_dir, "data", "schemes.json")
    
    # Also try loading schemes from JSON if it's an array or object
    
    # Load schemes JSON
    try:
        if os.path.exists(schemes_json_path):
            with open(schemes_json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                # Handle different JSON structures
                if isinstance(data, list):
                    schemes_data = data
                elif isinstance(data, dict):
                    # Try common keys
                    schemes_data = data.get("schemes", data.get("data", data.get("items", [])))
                    if not isinstance(schemes_data, list):
                        schemes_data = [data]  # Single scheme object
                else:
                    schemes_data = []
            print(f"--- Loaded {len(schemes_data)} schemes from JSON ---")
        else:
            print(f"Warning: schemes.json not found at {schemes_json_path}")
            schemes_data = []
    except Exception as e:
        print(f"Error loading schemes.json: {e}")
        schemes_data = []
    
    # Initialize RAG if PDFs exist
    if not os.path.exists(pdf_path):
        print(f"Warning: PDF path {pdf_path} not found. RAG system will not be initialized.")
        return

    print("--- Loading documents and initializing RAG ---")
    try:
        loader = PyPDFDirectoryLoader(pdf_path)
        data = loader.load()
        
        if not data:
            print("No PDF documents found in data directory")
            return
        
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
        docs = text_splitter.split_documents(data)
        
        print(f"Processing {len(docs)} document chunks...")
        embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        
        vectorstore = Chroma.from_documents(
            documents=docs, 
            embedding=embeddings,
            persist_directory="./chroma_db_flask"
        )
        retriever = vectorstore.as_retriever(search_kwargs={"k": 5})
        print("--- RAG System Initialized and Ready ---")
    except Exception as e:
        print(f"Initialization Error: {e}")

# Health Check Route
@app.route("/", methods=["GET"])
def health_check():
    status = "Ready" if retriever else "Retriever Not Initialized"
    schemes_count = len(schemes_data) if schemes_data else 0
    return f"Backend Online. Status: {status}. Schemes loaded: {schemes_count}", 200

# Get Domains/Categories Route
@app.route("/api/domains", methods=["GET"])
def get_domains():
    domains = set()
    if schemes_data:
        for scheme in schemes_data:
            if isinstance(scheme, dict) and "domain" in scheme:
                domains.add(scheme["domain"])
            elif isinstance(scheme, dict) and "category" in scheme:
                domains.add(scheme["category"])
    return jsonify({"domains": sorted(list(domains)) if domains else ["Education", "Health", "Agriculture", "Employment", "Women Empowerment", "Rural Development"]})

# Match Schemes Route
@app.route("/api/match-schemes", methods=["POST", "OPTIONS"])
def match_schemes():
    if request.method == "OPTIONS":
        return jsonify({"status": "ok"}), 200
    
    data = request.json
    domain = data.get("domain", "")
    age = data.get("age", 0)
    income = data.get("income", 0)
    gender = data.get("gender", "")
    state = data.get("state", "")
    occupation = data.get("occupation", "")
    
    matched_schemes = []
    
    if schemes_data:
        for scheme in schemes_data:
            if not isinstance(scheme, dict):
                continue
            
            # Check domain match
            scheme_domain = scheme.get("domain") or scheme.get("category", "")
            if domain and scheme_domain.lower() != domain.lower():
                continue
            
            # Basic eligibility check (can be enhanced with more complex logic)
            eligible = True
            
            # Check age eligibility
            if "min_age" in scheme and age < scheme.get("min_age", 0):
                eligible = False
            if "max_age" in scheme and age > scheme.get("max_age", 100):
                eligible = False
            
            # Check income eligibility
            if "max_income" in scheme and income > scheme.get("max_income", float('inf')):
                eligible = False
            if "min_income" in scheme and income < scheme.get("min_income", 0):
                eligible = False
            
            # Check gender eligibility
            if "gender" in scheme and gender:
                scheme_gender = scheme.get("gender", "").lower()
                if scheme_gender and scheme_gender not in ["all", "any"]:
                    # Check if user gender matches scheme gender requirement
                    user_gender = gender.lower()
                    if user_gender not in scheme_gender:
                        eligible = False
            
            # Check state eligibility (case-insensitive)
            if "states" in scheme and state:
                scheme_states = scheme.get("states", [])
                if scheme_states and isinstance(scheme_states, list):
                    # Convert to lowercase for comparison
                    scheme_states_lower = [s.lower() for s in scheme_states]
                    if state.lower() not in scheme_states_lower:
                        eligible = False
            
            # Check occupation eligibility (optional matching)
            if "occupations" in scheme and occupation:
                scheme_occupations = scheme.get("occupations", [])
                if scheme_occupations and isinstance(scheme_occupations, list) and len(scheme_occupations) > 0:
                    # If scheme specifies occupations, check if user occupation matches
                    user_occupation_lower = occupation.lower()
                    scheme_occupations_lower = [o.lower() for o in scheme_occupations]
                    # Check if any part of user occupation matches scheme occupations
                    occupation_match = any(occ in user_occupation_lower for occ in scheme_occupations_lower)
                    if not occupation_match:
                        # Don't exclude, but could be used for ranking later
                        pass  # For now, we don't exclude based on occupation mismatch
            
            if eligible:
                matched_schemes.append(scheme)
    
    # If no schemes matched from JSON, return sample schemes based on domain
    if not matched_schemes and not schemes_data:
        matched_schemes = [{
            "id": "sample-1",
            "name": f"Sample {domain} Scheme",
            "description": "This is a sample scheme for demonstration purposes",
            "domain": domain,
            "eligibility": "Based on your provided information"
        }]
    
    return jsonify({"schemes": matched_schemes[:20]})  # Limit to 20 results

# Get Scheme Details Route
@app.route("/api/scheme/<scheme_id>", methods=["GET"])
def get_scheme_details(scheme_id):
    if schemes_data:
        for scheme in schemes_data:
            if isinstance(scheme, dict) and scheme.get("id") == scheme_id:
                return jsonify({"scheme": scheme})
    
    return jsonify({"error": "Scheme not found"}), 404

# Document Upload Route
@app.route("/api/upload-documents", methods=["POST", "OPTIONS"])
def upload_documents():
    if request.method == "OPTIONS":
        return jsonify({"status": "ok"}), 200
    
    # In a real implementation, you would handle file uploads here
    # For now, we'll just return success
    return jsonify({"status": "success", "message": "Documents uploaded successfully"})

# Submit Application Route
@app.route("/api/submit-application", methods=["POST", "OPTIONS"])
def submit_application():
    if request.method == "OPTIONS":
        return jsonify({"status": "ok"}), 200
    
    data = request.json
    scheme_id = data.get("scheme_id")
    user_details = data.get("user_details", {})
    
    # In a real implementation, you would save the application to a database
    return jsonify({
        "status": "success",
        "message": "Application submitted successfully",
        "application_id": f"APP-{scheme_id}-{hash(str(user_details)) % 10000}"
    })

# Main Chat Route for Scheme Assistant
@app.route("/api/chat", methods=["POST", "OPTIONS"])
def chat_endpoint():
    if request.method == "OPTIONS":
        return jsonify({"status": "ok"}), 200

    if retriever is None:
        return jsonify({"error": "Retriever not initialized. Chat functionality requires RAG system."}), 500

    data = request.json
    user_message = data.get("message")
    history_data = data.get("history", [])
    scheme_context = data.get("scheme_context", "")

    # Government scheme assistant system prompt
    system_prompt = (
        "You are a helpful Government Scheme Assistant designed to help users understand government schemes. "
        "Answer questions about scheme details, eligibility criteria, application process, required documents, and benefits. "
        "Use the retrieved context from scheme documents to provide accurate information.\n\n"
        "The response should be in markdown format with headings and bullet points. "
        "Always structure your response using clear headings. "
        "Use bullet points (using - or •) for listing information. "
        "Keep each bullet point concise and actionable.\n\n"
        f"SCHEME CONTEXT: {scheme_context}\n"
        "CONTEXT FROM RETRIEVAL:\n{context}"
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{input}"),
    ])

    chat_history = []
    for msg in history_data:
        role = "human" if msg.get("role") == "human" else "ai"
        chat_history.append((role, msg.get("content", "")))

    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, question_answer_chain)

    try:
        response = rag_chain.invoke({
            "input": user_message,
            "chat_history": chat_history
        })
        return jsonify({"answer": response["answer"]})
    except Exception as e:
        print(f"Inference Error: {e}")
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    initialize_rag()
    # Forces port 8000 and disables reloader to stop the "WinError 10038"
    app.run(host="127.0.0.1", port=8000, debug=True, use_reloader=False)