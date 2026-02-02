#phase 1
import pypdfium2 as pdfium

def load_pdf_text(file_path):
    # Load the PDF and extract text with high precision
    pdf = pdfium.PdfDocument(file_path)
    text = ""
    for i in range(len(pdf)):
        page = pdf.get_page(i)
        textpage = page.get_textpage()
        text += textpage.get_text_range() + "\n\n" # Preserve page breaks
    return text

# Usage
raw_text = load_pdf_text("/content/Sample-Financial-Statements-1.pdf")
# print(raw_text)

from langchain_experimental.text_splitter import SemanticChunker
from langchain_huggingface import HuggingFaceEmbeddings

# 1. Initialize a local Transformer model for embeddings
# Using 'all-MiniLM-L6-v2' - it's fast, free, and runs on your 16GB RAM
embed_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# 2. Create the Semantic Chunker
# This will split text where the similarity between sentences drops below the 95th percentile
text_splitter = SemanticChunker(
    embed_model,
    breakpoint_threshold_type="percentile",
    breakpoint_threshold_amount=95
)

# 3. Process the text into intelligent chunks
docs = text_splitter.create_documents([raw_text])
print(f"Total chunks created: {len(docs)}")


#phase -2 

from pinecone import Pinecone, ServerlessSpec

# 1. Initialize the Client
pc = Pinecone(api_key="KEY_NAME")
index_name = "contextual-intelligence-engine"

# 2. Create the Index (if it doesn't exist)
# IMPORTANT: Metric MUST be 'dotproduct' for manual Hybrid search
if index_name not in pc.list_indexes().names():
    pc.create_index(
        name=index_name,
        dimension=384, # Matches 'all-MiniLM-L6-v2'
        metric="dotproduct",
        spec=ServerlessSpec(cloud="aws", region="us-east-1")
    )

index = pc.Index(index_name)


from rank_bm25 import BM25Okapi
import numpy as np

# 1. Tokenize your 'docs' from Phase 1
tokenized_corpus = [doc.page_content.lower().split() for doc in docs]
bm25 = BM25Okapi(tokenized_corpus)

def get_bm25_results(query, k=10):
    tokenized_query = query.lower().split()
    # Get top chunks based on keyword matching
    top_docs = bm25.get_top_n(tokenized_query, docs, n=k)
    return top_docs

def get_pinecone_results(query, k=10):
    # Generate embedding using your Phase 1 model
    query_vec = embed_model.embed_query(query)

    # Query the index we set up earlier
    results = index.query(
        vector=query_vec,
        top_k=k,
        include_metadata=True
    )

    # Convert results back to LangChain Document objects
    pinecone_docs = []
    for res in results['matches']:
        pinecone_docs.append(Document(
            page_content=res['metadata']['text'],
            metadata={'score': res['score'], 'id': res['id']}
        ))
    return pinecone_docs

def hybrid_search_rrf(query, k=5):
    keyword_docs = get_bm25_results(query, k=10)
    semantic_docs = get_pinecone_results(query, k=10)

    rrf_scores = {}

    # 1. Rank keyword results
    for rank, doc in enumerate(keyword_docs):
        content = doc.page_content
        rrf_scores[content] = rrf_scores.get(content, 0) + (1 / (rank + 60))

    # 2. Rank semantic results
    for rank, doc in enumerate(semantic_docs):
        content = doc.page_content
        rrf_scores[content] = rrf_scores.get(content, 0) + (1 / (rank + 60))

    # 3. Sort by score
    sorted_items = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:k]

    # 4. Return two values: The Document objects AND their raw scores
    # We store the score inside the Document's metadata for LangChain compatibility
    final_docs = []
    for content, score in sorted_items:
        new_doc = Document(
            page_content=content,
            metadata={"rrf_score": score, "source": "Finance_Report.pdf"} # Example metadata
        )
        final_docs.append(new_doc)

    return [final_docs, sorted_items] # Returns (List of Docs, List of Content-Score Tuples)



from langchain_core.retrievers import BaseRetriever
from langchain_core.documents import Document
from typing import List

class ManualHybridRetriever(BaseRetriever):
    # Pass your docs and search functions into the class
    docs: List[Document]

    def _get_relevant_documents(self, query: str) -> List[Document]:
        # 1. Call your manual RRF search function (from the previous step)
        # hybrid_search_rrf now returns a list of [List[Document], List[Tuple[content, score]]]
        final_docs_with_scores, _ = hybrid_search_rrf(query, k=5) # Unpack to get just the list of Docs

        # The loop to extract doc_id, score, etc., and lookup in self.docs is no longer needed
        # as hybrid_search_rrf directly returns the desired Document objects with scores.
        return final_docs_with_scores

# 2. Initialize your new "Engine"
custom_retriever = ManualHybridRetriever(docs=docs)
test_context = hybrid_search_rrf("What is the quarterly revenue?")
# print(test_context[0].page_content)


#phase -3 
import os
from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.prompts import ChatPromptTemplate

# 1. Setup API and LLM
# Replace with your actual Groq API Key
os.environ["GROQ_API_KEY"] = "KEY_NAME"

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0, # Critical for factual accuracy
    max_tokens=None,
    timeout=None,
    max_retries=2
)

# 2. Define the Professional Prompt
# This ensures the LLM doesn't hallucinate and uses the sources provided.
template = """
You are a Contextual Intelligence Engine. Use the following retrieved context to answer the user's question.
If the answer is not in the context, say you don't know.
For every claim, cite the source clearly.

CONTEXT:
{context}

QUESTION: {question}

CITED ANSWER:
"""
prompt = ChatPromptTemplate.from_template(template)

# 3. Helper to format the retrieved documents
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

# 4. Final Chain Integration
# We use 'custom_retriever' which we defined at the end of Phase 2.
rag_chain = (
    {"context": custom_retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

# 5. EXECUTE THE ENGINE
print("--- Engine Active ---")
response = rag_chain.invoke("What is the quarterly revenue?")
print(response)