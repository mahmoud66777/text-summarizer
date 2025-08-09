# app.py
import streamlit as st
from transformers import pipeline

st.set_page_config(page_title="Summarizer & QA", layout="wide")

@st.cache_resource
def load_models():
    # Better models for improved performance
    summarizer = pipeline("summarization", model="sshleifer/distilbart-cnn-12-6", device=-1)
    # Using a better Q&A model
    qa = pipeline("question-answering", model="deepset/roberta-base-squad2", device=-1)
    return summarizer, qa

def chunk_text(text, max_chars=2000):
    """
    Split text into larger, more meaningful chunks.
    Tries to split at sentence boundaries to preserve context.
    """
    import re
    
    # Split into sentences first
    sentences = re.split(r'(?<=[.!?])\s+', text)
    chunks = []
    current_chunk = ""
    
    for sentence in sentences:
        # If adding this sentence would exceed max_chars, start a new chunk
        if len(current_chunk) + len(sentence) > max_chars and current_chunk:
            chunks.append(current_chunk.strip())
            current_chunk = sentence
        else:
            if current_chunk:
                current_chunk += " " + sentence
            else:
                current_chunk = sentence
    
    # Add the last chunk if it exists
    if current_chunk:
        chunks.append(current_chunk.strip())
    
    # If any chunk is still too long, split it further
    final_chunks = []
    for chunk in chunks:
        if len(chunk) <= max_chars:
            final_chunks.append(chunk)
        else:
            # Split long chunks at word boundaries
            words = chunk.split()
            temp_chunk = ""
            for word in words:
                if len(temp_chunk) + len(word) + 1 <= max_chars:
                    temp_chunk += " " + word if temp_chunk else word
                else:
                    if temp_chunk:
                        final_chunks.append(temp_chunk)
                    temp_chunk = word
            if temp_chunk:
                final_chunks.append(temp_chunk)
    
    return final_chunks

def summarize_text(text, summarizer, max_chars=2000):
    """
    Summarize each chunk and join summaries.
    """
    chunks = chunk_text(text, max_chars)
    summaries = []
    for chunk in chunks:
        out = summarizer(chunk, max_length=150, min_length=30, do_sample=False, truncation=True)
        summaries.append(out[0]['summary_text'])
    return " ".join(summaries)

def answer_question(question, text, qa_pipeline, max_chars=2000):
    """
    Run QA on each chunk and pick the best answer based on multiple factors.
    """
    chunks = chunk_text(text, max_chars)
    candidates = []
    
    for i, chunk in enumerate(chunks):
        try:
            result = qa_pipeline(question=question, context=chunk)
            if result and result.get("score", 0) > 0.1:  # Minimum confidence threshold
                candidates.append({
                    "score": result["score"],
                    "answer": result["answer"],
                    "chunk_idx": i,
                    "chunk_text": chunk[:200] + "..." if len(chunk) > 200 else chunk
                })
        except Exception as e:
            continue
    
    if not candidates:
        return {"score": 0.0, "answer": "I couldn't find a good answer to this question in the text.", "chunk_idx": -1}
    
    # Sort by confidence score
    candidates.sort(key=lambda x: x["score"], reverse=True)
    
    # Return the best answer
    best = candidates[0]
    
    # If confidence is very low, indicate uncertainty
    if best["score"] < 0.3:
        best["answer"] = f"(Low confidence) {best['answer']}"
    
    return best

def read_pdf(file):
    """
    Extract text from PDF using PyPDF2.
    """
    import PyPDF2
    pdf_reader = PyPDF2.PdfReader(file)
    pdf_text = ""
    for page in pdf_reader.pages:
        content = page.extract_text()
        if content:
            pdf_text += content + "\n"
    return pdf_text

def main():
    st.title("Text Summarizer & Question Answering")
    st.write("Paste text, upload a .txt, or upload a PDF file.")

    # Initialize session state
    if 'summary' not in st.session_state:
        st.session_state.summary = ""
    if 'original_text' not in st.session_state:
        st.session_state.original_text = ""

    text_area = st.text_area("Paste article here", height=300)

    uploaded = st.file_uploader("Or upload a .txt or .pdf file", type=["txt", "pdf"])
    if uploaded and not text_area:
        if uploaded.type == "application/pdf":
            text_area = read_pdf(uploaded)
        else:
            text_area = uploaded.read().decode("utf-8")

    summarizer, qa_pipeline = load_models()

    if st.button("Summarize") and text_area:
        with st.spinner("Summarizing..."):
            summary = summarize_text(text_area, summarizer, max_chars=1200)
            # Store in session state
            st.session_state.summary = summary
            st.session_state.original_text = text_area

    # Add clear button
    if st.button("Clear All"):
        st.session_state.summary = ""
        st.session_state.original_text = ""
        st.rerun()

    # Display summary if it exists in session state
    if st.session_state.summary:
        st.subheader("Summary")
        st.write(st.session_state.summary)

    st.markdown("---")
    
    # Use the stored text for questions if available, otherwise use current text_area
    text_for_qa = st.session_state.original_text if st.session_state.original_text else text_area
    
    question = st.text_input("Ask a question about the uploaded text")
    if st.button("Get Answer") and text_for_qa and question:
        with st.spinner("Searching for the best answer..."):
            result = answer_question(question, text_for_qa, qa_pipeline, max_chars=2000)
        st.subheader("Answer")
        st.write(result["answer"])
        st.caption(f"Confidence: {result['score']:.3f} — from chunk #{result['chunk_idx']+1 if result['chunk_idx']>=0 else 'N/A'}")
        
        # Show a snippet of the source text for transparency
        if result['chunk_idx'] >= 0:
            with st.expander("View source context"):
                chunks = chunk_text(text_for_qa, 2000)
                if result['chunk_idx'] < len(chunks):
                    st.text(chunks[result['chunk_idx']][:500] + "..." if len(chunks[result['chunk_idx']]) > 500 else chunks[result['chunk_idx']])

if __name__ == "__main__":
    main()
