## \# 🤖Customer Support AI Employee (Tier-1 Triage)



#### \## Overview



Customer Support AI Employee is an AI-powered Tier-1 customer support chatbot for a fictional SaaS company called Supervity SaaS.



The application classifies customer questions, retrieves relevant information from a knowledge base, generates grounded responses using Gemini, calculates confidence, and escalates requests when human assistance is required.



#### \## Features



\- Billing support

\- Technical support

\- Account access support

\- Ticket classification

\- Retrieval-Augmented Generation (RAG)

\- TF-IDF knowledge-base retrieval

\- Gemini-powered responses

\- Confidence scoring

\- Low-confidence escalation

\- Out-of-scope detection

\- Policy-based escalation

\- Visible escalation reasons

\- Retrieved source display

\- Streamlit chat interface



#### \## Supported Categories



1\. Billing

2\. Technical

3\. Account Access

4\. Out of Scope



#### \## How It Works



Customer Question

&#x20;       |

&#x20;       v

Out-of-Scope Detection

&#x20;       |

&#x20;       v

Knowledge-Base Retrieval

&#x20;       |

&#x20;       v

Relevant Documents

&#x20;       |

&#x20;       v

Grounded Gemini Response

&#x20;       |

&#x20;       v

Category + Confidence + Escalation

&#x20;       |

&#x20;       v

Final Support Response



\## RAG



The application uses TF-IDF and cosine similarity to retrieve relevant documents from the knowledge base.



The retrieved documents are then provided to Gemini as context. Gemini is instructed to answer using only the retrieved knowledge-base information.



\## Confidence



The application estimates confidence using the document retrieval score.



High confidence:

90%



Medium confidence:

65%



Low confidence:

20% to 45%



Low-confidence requests are escalated to human support.



#### \## Escalation



The system escalates requests when:



\- Confidence is low

\- The knowledge base does not contain enough information

\- A refund requires billing-team review

\- A duplicate charge requires investigation

\- An account-specific action requires human support



Every escalation displays a visible reason.



#### \## Knowledge Base



The knowledge\_base directory contains support documents such as:



\- billing\_policy.txt

\- subscription\_policy.txt

\- account\_access.txt

\- technical\_support.txt



#### \## Example Tests



###### Duplicate charge:



Category: Billing

Confidence: 90%

Escalation: Yes



###### Forgot password:



Category: Account Access

Confidence: 90%

Escalation: No



###### Technical login problem:



Category: Technical

Confidence: 90%

Escalation: No

###### 

###### Profile customization:



Confidence: 65%

Escalation: Yes



###### Dashboard customization:



Confidence: 20%

Escalation: Yes



#### \## Technologies



\- Python

\- Streamlit

\- Google Gemini API

\- Google GenAI SDK

\- Scikit-learn

\- TF-IDF

\- Cosine Similarity



#### \## Project Structure



supervity/

|

|-- app.py

|-- requirements.txt

|-- README.md

|

|-- knowledge\_base/

|   |-- billing\_policy.txt

|   |-- subscription\_policy.txt

|   |-- account\_access.txt

|   |-- technical\_support.txt

|

|-- venv/

#### 

#### \## Installation



Activate the virtual environment:



venv\\Scripts\\activate



Install dependencies:



pip install -r requirements.txt



\## Run



Run the application with:



streamlit run app.py



Then open the Streamlit URL shown in the terminal.



#### \## API Key



The Gemini API key is provided through the GEMINI\_API\_KEY environment variable and is not stored directly in the application code.

#### 

#### \## Security



The AI support employee must not request:



\- Full card numbers

\- CVV

\- Passwords

\- Authentication codes

\- Other sensitive authentication information



The AI also does not claim that a refund has been issued unless a real refund system confirms the action.



#### \## Project Goal



This project demonstrates a Tier-1 AI customer-support workflow combining classification, RAG, grounded responses, confidence scoring, escalation logic, and a conversational Streamlit interface.

