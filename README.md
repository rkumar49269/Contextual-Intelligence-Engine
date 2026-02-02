# 🚀 Contextual Intelligence Engine (Hybrid RAG)

A high-precision Retrieval-Augmented Generation (RAG) system that combines **Semantic Search** (Vector) with **Keyword Matching** (BM25) using **Reciprocal Rank Fusion (RRF)**. This engine is designed to handle complex documents, such as financial statements, with high factual accuracy and zero hallucinations.



## 🧠 Key Features
- **Semantic Chunking:** Moves beyond fixed-character limits to split text based on 95th percentile similarity drops, ensuring each chunk is a self-contained concept.
- **Hybrid Retrieval:** Merges Pinecone vector results with BM25 keyword rankings to capture both conceptual meaning and specific terminology.
- **Local Embeddings:** Utilizes `all-MiniLM-L6-v2` via HuggingFace for fast, 384-dimension vector generation.
- **Reasoning Layer:** Integrated with **Groq** (GPT-OSS) using a temperature of 0 to ensure deterministic, factual, and cited answers.

---

## 🛠️ Technical Phases

### Phase 1: Ingestion & Transformers Layer
* **Extraction:** Uses `pypdfium2` for high-precision text extraction from PDFs.
* **Intelligent Splitting:** Implements `SemanticChunker` to maintain the context of complex data.

### Phase 2: Hybrid Search & Manual Fusion
* **Vector Store:** Powered by **Pinecone** using `dotproduct` metrics for manual hybrid search compatibility.
* **RRF Algorithm:** A custom manual fusion algorithm that reranks documents to prioritize results found in both semantic and keyword searches.

### Phase 3: Reasoning & Citations
* **System Prompting:** A "Contextual Intelligence Engine" persona that is strictly forbidden from hallucinating and required to cite sources for every claim.

---

## 📊 Evaluation & Stress Test Results

The engine was tested against complex financial PDF data with the following results:

| Test Query | Result | Engine Behavior |
| :--- | :--- | :--- |
| **Specific Data Extraction** | **PASS** | Correctly calculated total revenue by summing $2,750 (Service) and $6,875 (Product). |
| **Comparative Analysis** | **PASS** | Identified 2021 net income as $945 but refused to fabricate a 2020 comparison due to missing data. |
| **Negative Constraints** | **PASS** | Confirmed the document contained no legal liabilities after auditing the Balance Sheet. |
| **Hallucination Check** | **PASS** | Responded "I don't know" to CEO outlook queries as the information was not in the context. |

---

## 🚦 Setup & Installation

1. **Clone the repo:**
   ```bash
   git clone [https://github.com/YOUR_USERNAME/RAG-Intelligence-Engine.git](https://github.com/YOUR_USERNAME/RAG-Intelligence-Engine.git)