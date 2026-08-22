import streamlit as st
from google import genai
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import os
from pathlib import Path
import re

# ---------------------------------
# PAGE CONFIGURATION
# ---------------------------------

st.set_page_config(
    page_title="Supervity Customer Support AI",
    page_icon="🤖",
    layout="centered"
)

# ---------------------------------
# SIDEBAR
# ---------------------------------

with st.sidebar:

    st.title("🤖 Supervity AI")

    st.write(
        "Customer Support AI Employee"
    )

    st.divider()

    st.subheader("Supported Topics")

    st.write("💳 Billing")
    st.write("🛠️ Technical Support")
    st.write("🔐 Account Access")

    st.divider()

    st.subheader("AI Capabilities")

    st.write("✅ Knowledge-base RAG")
    st.write("✅ Source references")
    st.write("✅ Confidence scoring")
    st.write("✅ Escalation detection")
    st.write("✅ Out-of-scope detection")

    st.divider()

    st.caption(
        "Supervity SaaS — AI Customer Support"
    )

# ---------------------------------
# MAIN HEADER
# ---------------------------------

st.title("🤖 Customer Support AI Employee")

st.write(
    "Ask a question about billing, technical issues, "
    "or account access."
)

# ---------------------------------
# GEMINI CONFIGURATION
# ---------------------------------

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:

    st.error(
        "Gemini API key not found. "
        "Please configure GEMINI_API_KEY."
    )

    st.stop()

client = genai.Client(
    api_key=api_key
)

# ---------------------------------
# LOAD KNOWLEDGE BASE
# ---------------------------------

KNOWLEDGE_BASE = Path(
    "knowledge_base"
)

documents = []

for file_path in KNOWLEDGE_BASE.glob(
    "*.txt"
):

    text = file_path.read_text(
        encoding="utf-8"
    )

    documents.append({

        "name": file_path.name,

        "text": text

    })

if not documents:

    st.error(
        "No knowledge-base documents were found."
    )

    st.stop()

# ---------------------------------
# CREATE RETRIEVER
# ---------------------------------

document_texts = [

    document["text"]

    for document in documents

]

vectorizer = TfidfVectorizer(
    stop_words="english"
)

document_vectors = vectorizer.fit_transform(
    document_texts
)


def retrieve_documents(
    question,
    top_k=2,
    min_score=0.08
):

    question_vector = vectorizer.transform(
        [question]
    )

    similarities = cosine_similarity(
        question_vector,
        document_vectors
    )[0]

    ranked_indexes = similarities.argsort()[::-1]

    results = []

    for index in ranked_indexes:

        score = float(
            similarities[index]
        )

        if score < min_score:
            continue

        results.append({
            "name": documents[index]["name"],
            "text": documents[index]["text"],
            "score": score
        })

        if len(results) >= top_k:
            break

    return results


# ---------------------------------
# OUT-OF-SCOPE DETECTION
# ---------------------------------

def detect_out_of_scope(
    question
):

    keywords = [

        "weather",
        "movie",
        "cricket",
        "football",
        "recipe",
        "homework",
        "politics",
        "medical",
        "doctor",
        "medicine",
        "legal advice",
        "stock market",
        "investment",
        "gaming laptop",
        "programming",
        "write code"

    ]

    question_lower = question.lower()

    for keyword in keywords:

        if keyword in question_lower:

            return True

    return False


# ---------------------------------
# CONFIDENCE CALCULATION
# ---------------------------------

def calculate_confidence(
    retrieved_docs,
    out_of_scope
):

    if out_of_scope:

        return 0.95

    if not retrieved_docs:

        return 0.20

    top_score = retrieved_docs[0]["score"]

    if top_score >= 0.30:

        confidence = 0.90

    elif top_score >= 0.20:

        confidence = 0.80

    elif top_score >= 0.10:

        confidence = 0.65

    else:

        confidence = 0.45

    return confidence


# ---------------------------------
# CONFIDENCE LABEL
# ---------------------------------

def get_confidence_label(
    confidence
):

    if confidence >= 0.80:

        return "🟢 High"

    elif confidence >= 0.50:

        return "🟡 Medium"

    else:

        return "🔴 Low"


# ---------------------------------
# AI RESPONSE
# ---------------------------------

def get_ai_response(
    user_message
):

    retrieved_docs = retrieve_documents(
        user_message
    )

    out_of_scope = detect_out_of_scope(
        user_message
    )

    confidence = calculate_confidence(
        retrieved_docs,
        out_of_scope
    )

    # ---------------------------------
    # OUT OF SCOPE
    # ---------------------------------

    if out_of_scope:

        return {

            "category": "Out of Scope",

            "response": (
                "I'm sorry, but this request "
                "is outside the supported "
                "Supervity SaaS customer-service "
                "topics."
            ),

            "escalation": "No",

            "reason": (
                "The request is unrelated "
                "to Supervity SaaS "
                "customer support."
            ),

            "confidence": confidence,

            "sources": []

        }

    # ---------------------------------
    # RETRIEVED CONTEXT
    # ---------------------------------

    context_parts = []

    for document in retrieved_docs:

        context_parts.append(

            f"DOCUMENT: {document['name']}\n"
            f"{document['text']}"

        )

    context = "\n\n".join(
        context_parts
    )

    # ---------------------------------
    # GROUNDED PROMPT
    # ---------------------------------

    prompt = f"""

You are the Customer Support AI Employee
for a fictional SaaS company called
Supervity SaaS.

Answer the customer's question using
ONLY the retrieved knowledge-base documents.

Do not invent refunds, account changes,
technical fixes, company policies, prices,
or actions that the AI cannot perform.

If the knowledge base does not contain
enough information, recommend escalation.

Classify the customer's request into
exactly one category:

Billing
Technical
Account Access
Out of Scope

Customer question:

{user_message}

Retrieved knowledge base:

{context}

Return exactly this format:

Category: <category>

Response:
<professional grounded response>

Escalation:
<Yes or No>

Reason:
<short reason>
"""

    # ---------------------------------
    # GEMINI CALL
    # ---------------------------------

    response = client.models.generate_content(

        model="gemini-3.6-flash",

        contents=prompt

    )

    answer = response.text

    # ---------------------------------
    # CATEGORY EXTRACTION
    # ---------------------------------

    category_match = re.search(

        r"Category:\s*(.*)",

        answer,

        re.IGNORECASE

    )

    if category_match:

        category = (
            category_match.group(1).strip()
        )

    else:

        category = "Unknown"

    # ---------------------------------
    # ESCALATION EXTRACTION
    # ---------------------------------

    escalation_match = re.search(

        r"Escalation:\s*(Yes|No)",

        answer,

        re.IGNORECASE

    )

    if escalation_match:

        escalation = (
            escalation_match.group(1).strip()
        )

    else:

        escalation = "Yes"

    # ---------------------------------
    # REASON EXTRACTION
    # ---------------------------------

    reason_match = re.search(

        r"Reason:\s*(.*)",

        answer,

        re.IGNORECASE

    )

    if reason_match:

        reason = (
            reason_match.group(1).strip()
        )

    else:

        reason = (
            "Additional support review "
            "may be required."
        )

    # ---------------------------------
    # POLICY-BASED ESCALATION
    # ---------------------------------

    question_lower = user_message.lower()

    mandatory_escalation_keywords = [

        "charged twice",
        "duplicate charge",
        "refund",
        "refund request",
        "cancel subscription",
        "account-specific",
        "billing investigation"

    ]

    mandatory_escalation = any(

        keyword in question_lower

        for keyword in mandatory_escalation_keywords

    )

    if mandatory_escalation:

        escalation = "Yes"

        if (

            "charged twice" in question_lower

            or "duplicate charge" in question_lower

            or "refund" in question_lower

        ):

            reason = (

                "Refund requests and "
                "duplicate-charge investigations "
                "require review by the billing team."
            )

        else:

            reason = (

                "This request requires "
                "account-specific review "
                "by a support team."
            )
    # ---------------------------------
    # LOW-CONFIDENCE ESCALATION
    # ---------------------------------

    if confidence < 0.50 and escalation.lower() != "yes":

        escalation = "Yes"

        reason = (
            "The AI has low confidence in the available "
            "knowledge-base information, so human review "
            "is required."
        )

    # ---------------------------------
    # FINAL RESULT
    # ---------------------------------

    return {

        "category": category,

        "response": answer,

        "escalation": escalation,

        "reason": reason,

        "confidence": confidence,

        "sources": retrieved_docs

    }


# ---------------------------------
# CHAT HISTORY
# ---------------------------------

if "messages" not in st.session_state:

    st.session_state.messages = []


for message in st.session_state.messages:

    with st.chat_message(
        message["role"]
    ):

        st.write(
            message["content"]
        )


# ---------------------------------
# CHAT INPUT
# ---------------------------------

user_message = st.chat_input(
    "Type your question here..."
)


if user_message:

    st.session_state.messages.append({

        "role": "user",

        "content": user_message

    })

    with st.chat_message("user"):

        st.write(user_message)

    try:

        result = get_ai_response(
            user_message
        )

        with st.chat_message(
            "assistant"
        ):

            st.write(
                result["response"]
            )

            st.divider()

            # ---------------------------------
            # STATUS COLUMNS
            # ---------------------------------

            col1, col2, col3 = st.columns(3)

            with col1:

                st.metric(
                    "Category",
                    result["category"]
                )

            with col2:

                confidence_label = (
                    get_confidence_label(
                        result["confidence"]
                    )
                )

                st.metric(

                    "Confidence",

                    f"{result['confidence'] * 100:.0f}%"

                )

                st.caption(
                    confidence_label
                )

            with col3:

                st.metric(

                    "Escalation",

                    result["escalation"]

                )

            # ---------------------------------
            # CONFIDENCE BAR
            # ---------------------------------

            st.progress(
                result["confidence"]
            )

            # ---------------------------------
            # ESCALATION
            # ---------------------------------

            if (

                result["escalation"].lower()
                == "yes"

            ):

                st.warning(

                    f"🚨 Escalation Required\n\n"
                    f"**Reason:** "
                    f"{result['reason']}"

                )

            else:

                st.success(
                    "✅ No Escalation Required"
                )

                st.caption(
                    f"Reason: {result['reason']}"
                )

            # ---------------------------------
            # SOURCES
            # ---------------------------------

            if result["sources"]:

                with st.expander(
                    "📚 View Retrieved Sources"
                ):

                    for document in result[
                        "sources"
                    ]:

                        st.write(

                            f"**{document['name']}**"

                        )

                        st.caption(

                            f"Retrieval score: "
                            f"{document['score']:.2f}"

                        )

        st.session_state.messages.append({

            "role": "assistant",

            "content": result["response"]

        })

    except Exception as e:

        with st.chat_message(
            "assistant"
        ):

            st.error(

                f"Unable to process "
                f"the request: {e}"

            )