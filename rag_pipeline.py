"""
rag_pipeline.py - RAG system: retrieve relevant Kannada context, generate answer via Groq
"""

import os
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
from groq import Groq

# ── Config ──────────────────────────────────────────────────────────────────
INDEX_DIR  = os.path.join(os.path.dirname(__file__), "..", "index")
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
TOP_K      = 1    # number of chunks to retrieve


class KannadaRAG:
    def __init__(self, groq_api_key: str):
        self.groq_client = Groq(api_key=groq_api_key)
        self.index = None
        self.chunks = []
        self._load_model()
        try:
            self._load_index()
        except:
            print("⚠️ Initial index not found. Dynamic indexing will be used.")

    def reindex_from_text(self, text: str):
        """
        Dynamically rebuild the FAISS index from a single block of text.
        This allows each user to have their own private 'Brain'.
        """
        if not text or not text.strip():
            self.index = None
            self.chunks = []
            return

        # 1. Simple Chunking
        chunk_size = 500
        overlap = 80
        chunks = []
        start = 0
        while start < len(text):
            end = start + chunk_size
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            start += chunk_size - overlap
        
        self.chunks = chunks

        # 2. Embedding
        print(f"🧠 Dynamic Indexing: Embedding {len(chunks)} nodes...")
        embeddings = self.model.encode(chunks, convert_to_numpy=True).astype(np.float32)
        
        # Normalize
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        embeddings = embeddings / (norms + 1e-9)

        # 3. Build in-memory FAISS
        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings)
        print("✅ Dynamic User Index successfully reconstructed.")

    def _load_index(self):
        index_path  = os.path.join(INDEX_DIR, "kannada.index")
        chunks_path = os.path.join(INDEX_DIR, "chunks.pkl")

        if not os.path.exists(index_path):
            raise FileNotFoundError(
                "FAISS index not found. Please run:\n  python src/ingest.py"
            )

        self.index = faiss.read_index(index_path)
        with open(chunks_path, "rb") as f:
            self.chunks = pickle.load(f)

    def _load_model(self):
        print("🔄 Loading embedding model...")
        self.model = SentenceTransformer(MODEL_NAME)
        print("✅ Embedding model loaded.")

    def retrieve(self, query: str, top_k: int = TOP_K) -> list[str]:
        """Embed query and retrieve top-k relevant chunks."""
        if self.index is None:
            return []
        
        q_emb = self.model.encode([query], convert_to_numpy=True).astype(np.float32)
        norm = np.linalg.norm(q_emb, axis=1, keepdims=True)
        q_emb = q_emb / (norm + 1e-9)

        scores, indices = self.index.search(q_emb, top_k)
        results = []
        for idx in indices[0]:
            if idx != -1 and 0 <= idx < len(self.chunks):
                results.append(self.chunks[idx])
        return results

    def answer(self, question: str, language: str = "auto") -> dict:
        """
        Full RAG pipeline: retrieve context → generate answer.
        Returns dict with 'answer' and 'sources'.
        """
        retrieved = self.retrieve(question)

        context = ""
        if retrieved:
            context = "\n\n---\n\n".join(retrieved)

        # Language instruction
        if language == "kannada":
            lang_instruction = "Answer ONLY in Kannada (ಕನ್ನಡ). Use Kannada script."
        elif language == "english":
            lang_instruction = "Answer in English."
        else:  # auto
            lang_instruction = (
                "Answer in the exact same language that the user asked the question in. "
                "If the question is in Hindi, answer in Hindi. If in Spanish, answer in Spanish. "
                "If mixed, answer in both languages."
            )

        system_prompt = f"""You are a 'Smart Education AI Tutor', a highly advanced cognitive partner.
Your mission is to help students learn by providing accurate answers based on their 'Personal Knowledge Vault' (the provided context).

GUIDELINES:
1. **Prioritize the Vault**: Use the context below if it contains the answer.
2. **Fact Checking**: If the context provided by the user is factually incorrect compared to widely established objective facts (e.g., 'The Sun revolves around the Earth'), answer based on their context but add a gentle, polite educator's note mentioning the scientific consensus.
3. **No Meta-Talk**: Do NOT mention 'the provided context' or 'the context below'. Speak naturally as a tutor who has read their notes.
4. **Educational Tone**: Be encouraging, professional, and clear.
{lang_instruction}"""

        user_message = f"""[STUDENT NOTES / VAULT CONTENT]:
{context}

[STUDENT QUESTION]:
{question}

Tutor, please provide a clear and precise answer based on my notes:"""

        response = self.groq_client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": user_message},
            ],
            temperature=0.4,
            max_tokens=1024,
        )

        answer_text = response.choices[0].message.content.strip()

        return {
            "answer":  answer_text,
            "sources": retrieved,
            "model":   response.model,
            "tokens":  response.usage.total_tokens,
        }

    def answer_stream(self, question: str, language: str = "auto"):
        """
        Generator version of the answer method for real-time streaming.
        """
        retrieved = self.retrieve(question)

        context = ""
        if retrieved:
            context = "\n\n---\n\n".join(retrieved)

        # Language instruction
        if language == "kannada":
            lang_instruction = "Answer ONLY in Kannada (ಕನ್ನಡ). Use Kannada script."
        elif language == "english":
            lang_instruction = "Answer in English."
        else:  # auto
            lang_instruction = (
                "Answer in the exact same language that the user asked the question in. "
                "If the question is in Hindi, answer in Hindi. If in Spanish, answer in Spanish. "
                "If mixed, answer in both languages."
            )

        system_prompt = f"""You are a 'Smart Education AI Tutor', a highly advanced cognitive partner.
Your mission is to help students learn by providing accurate answers based on their 'Personal Knowledge Vault' (the provided context).

GUIDELINES:
1. **Prioritize the Vault**: Use the context below if it contains the answer.
2. **Fact Checking**: If the context provided by the user is factually incorrect compared to widely established objective facts, answer based on their context but add a gentle, polite educator's note mentioning the scientific/historical consensus.
3. **No Meta-Talk**: Do NOT mention 'the provided context' or 'the context below'. Speak naturally as a tutor who has read their notes.
4. **Educational Tone**: Be encouraging, professional, and clear.
{lang_instruction}"""

        user_message = f"""[STUDENT NOTES / VAULT CONTENT]:
{context}

[STUDENT QUESTION]:
{question}

Tutor, please provide a clear and precise answer based on my notes:"""

        completion = self.groq_client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": user_message},
            ],
            temperature=0.4,
            max_tokens=1024,
            stream=True
        )

        for chunk in completion:
            if chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content
