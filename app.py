import os
import uuid

import chromadb
import fitz
import streamlit as st

from dotenv import load_dotenv
from openai import OpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langfuse import get_client

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
langfuse = get_client()

chroma_client = chromadb.PersistentClient(
    path="./chroma_db"
)

COLLECTION_NAME = "pdf_collection"

# Streamlit

st.set_page_config(
    page_title="PDF Chatbot",
    page_icon=":robot_face:",
    layout="wide",
)

st.title("Chat with your PDF")
st.write("Upload a PDF and ask questions about its contents.")


#extract text from the uploaded PDF file
def extract_pdf_text(pdf_file):

    pdf_bytes = pdf_file.getvalue()
    document = fitz.open(stream=pdf_bytes, filetype="pdf")

    pages = []

    for page_number, page in enumerate(document):
        text = page.get_text()

        if text.strip():
            pages.append({"page": page_number + 1, "text": text})

    return pages

# split the extracted text into smaller chunks

def create_chunks(pages):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )

    chunks = []

    for page in pages:

        page_chunks = splitter.split_text(page["text"])

        for chunk in page_chunks:
            chunks.append({
                "text": chunk,
                "page": page["page"]
            })

    return chunks

# generate embeddings for the text chunks using OpenAI's API

def generate_embeddings(texts):

    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=texts
    )

    return [
        item.embedding for item in response.data
    ]


# store chunks and embeddings in ChromaDB

def store_in_chroma(chunks):

    # replace the existing collection when a new pdf is indexed

    try:
        chroma_client.delete_collection(
            COLLECTION_NAME
        )
    except Exception:
        pass

    collection = chroma_client.create_collection(
        name=COLLECTION_NAME
    )

    texts = [chunk["text"] for chunk in chunks]

    embeddings = []

    # process the texts in batches to avoid exceeding the maximum input size for embeddings

    for start in range(0, len(texts), 100):

        batch = texts[start:start + 100]

        batch_embeddings = generate_embeddings(batch)

        embeddings.extend(batch_embeddings)

    collection.add(
        ids=[str(uuid.uuid4()) for _ in chunks],
        documents=texts,
        embeddings=embeddings,
        metadatas = [
            {"page": chunk["page"]}
            for chunk in chunks
        ]
    )

    return len(chunks)

# retrieve top 3 relevant chunks from ChromaDB based on the user's query
# changing this to integrate langfuse 


# def retrieve_chunks(question):

#     collection = chroma_client.get_collection(
#         name=COLLECTION_NAME
#     )

#     question_embedding = generate_embeddings([question])[0]

#     results = collection.query(
#         query_embeddings=[question_embedding],
#         n_results=min(3, collection.count())
#     )

#     retrieved_chunks = results["documents"][0]
#     metadata = results["metadatas"][0]

#     return list(zip(retrieved_chunks, metadata))

def retrieve_chunks(question):

    #creating a langfuse span to track the retrieval process
    with langfuse.start_as_current_observation(
        as_type="span",
        name="document_retrieval",
        input={"question": question}
    ) as retrieval_span:

        collection = chroma_client.get_collection(
            name=COLLECTION_NAME
        )

        question_embedding = generate_embeddings([question])[0]

        results = collection.query(
            query_embeddings=[question_embedding],
            n_results=min(3, collection.count())
        )

        retrieved_chunks = results["documents"][0]
        metadata = results["metadatas"][0]

        chunks = list(zip(retrieved_chunks, metadata))

        # adding the retrieved chunks and metadata to the langfuse span
        retrieval_span.update(
            output={
                "retrieved_chunks": retrieved_chunks,
                "source_pages": [
                    item["page"] for item in metadata
                ],
                "number_of_chunks": len(chunks)
            }
        )

        return chunks

# send retrieved chunks and the user's question to OpenAI's API to LLM generate a response
# changing this to integrate langfuse

# def generate_answer(question, retrieved_chunks):

#     context = ""

#     for chunk, metadata in retrieved_chunks:

#         context += (
#             f"\nSource Page: {metadata['page']}\n"
#             f"{chunk}\n"
#         )

#     response = client.responses.create(
#         model="gpt-4.1-mini",
#         instructions = (
#             "You are a helpful PDF question-answering assistant."
#             "Answer using only the provided context."
#             "If the answer is not contained within the context, respond with 'I don't know.'"
#             "Do not make up answers."
#         ),
#         input = (
#             f"Context from the PDF:\n{context}\n\n"
#             f"Question: {question}\n\n"
#             "Response:"
#         )
#     )

#     return response.output_text

def generate_answer(question, retrieved_chunks):
        context = "" 

        for chunk, metadata in retrieved_chunks:
            context += (
                f"\nSource Page: {metadata['page']}\n"
                f"{chunk}\n"
            )

        # fetching prompt from Langfuse

        prompt = langfuse.get_prompt(
            "PDF-RAG-CHATBOT",
            type="text",
            label="production"
        )

        # Inserting variables into the prompt template

        compiled_prompt = prompt.compile(
            context=context,
            question=question
        )

        # Recording generation and linking prompt version
        with langfuse.start_as_current_observation(
            as_type="generation",
            name="answer_generation",
            model="gpt-4.1-mini",
            input=compiled_prompt,
            prompt=prompt
        ) as generation:

            # sending compiled prompt to OpenAO

            response = client.responses.create(
                model="gpt-4.1-mini",
                input=compiled_prompt
            )

            answer = response.output_text

        # Capture token usage from OpenAI
        usage = response.usage


        if usage:
            generation.update(
                output=answer,
                usage_details = {
                    "input": usage.input_tokens,
                    "output": usage.output_tokens,
                    "total": usage.total_tokens
                }
            )
        else:
            generation.update(
                output=answer
            )

        return answer

# PDF Upload and indexing interface

uploaded_file = st.file_uploader("Upload a PDF file", type=["pdf"])

if uploaded_file:
    if st.button("Process PDF", type="primary"):
        with st.spinner("Reading and processing PDF..."):
            pages = extract_pdf_text(uploaded_file)
            chunks = create_chunks(pages)

            if not chunks:
                st.error("No readable text found in this PDF.")
                st.stop()

            total_chunks = store_in_chroma(chunks)

            st.session_state["pdf_ready"] = True
            st.session_state["messages"] = []

            st.success(f"PDF processed and indexed successfully! Total chunks created: {total_chunks}")

# last one - chat interface for asking questions about the uploaded PDF

if st.session_state.get("pdf_ready", False):

    st.divider()

    st.subheader("Ask questions about the PDF")

    if "messages" not in st.session_state:
        st.session_state["messages"] = []

    # Display chat messages from history on app rerun

    for message in st.session_state["messages"]:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Accept user input

    question = st.chat_input("Ask a question about the PDF")

    if question:

        st.session_state["messages"].append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):

            with st.spinner("Searching for relevant information..."):

                # Parent trace for the entire question-answering process
                with langfuse.start_as_current_observation(
                    as_type="trace",
                    name="pdf_question_answering",
                    input={"question": question}
                ) as trace:

                    # Step 1: Retrieve relevant chunks from ChromaDB
                    retrieved_chunks = retrieve_chunks(question)

                    # Step 2: Generate an answer using the retrieved chunks
                    answer = generate_answer(question, retrieved_chunks)

                # Record final answer
                trace.update(
                    output={"answer": answer}
                )

            # Ensuring pending Langfuse events are sent
            langfuse.flush()

            st.markdown(answer)

            with st.expander("View retrieved PDF chunks"):
                for chunk, metadata in retrieved_chunks:
                    st.caption(
                        f"**Source Page: {metadata['page']}**\n\n"
                    )

                    st.write(chunk)