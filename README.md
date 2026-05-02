# 📚 Research Paper Assistant (RAG-based Chat Application)

This is a **Retrieval-Augmented Generation (RAG)** powered research paper assistant built using **Streamlit, LangChain, FAISS, and Ollama**.  
It allows users to upload research papers (PDFs) and ask questions based strictly on their content.

---

## 🚀 Features

- 📄 Upload multiple research papers (PDF format)
- 🔍 Intelligent document retrieval using FAISS vector search
- 🧠 Context-aware answers using LLM (Ollama models)
- 📑 Strict grounding in document content (no hallucination mode)
- 💬 Chat-style interface using Streamlit
- ⚡ Fast local inference with embeddings

---

## 🏗️ Tech Stack

- **Frontend:** Streamlit  
- **LLM Runtime:** Ollama (e.g., Qwen, Llama models)  
- **Embeddings:** Nomic Embedding Model (`nomic-embed-text`)  
- **Vector Database:** FAISS  
- **Framework:** LangChain  

---


---

## ⚙️ Installation

### 1️⃣ Clone the repository
```bash
git clone https://github.com/nafisNFS/research-paper-rag.git
```

2️⃣ Install dependencies
```bash
pip install -r requirements.txt
```

3️⃣ Install and run Ollama
Make sure Ollama is installed and running locally:
You can also pull required models:
```bash
ollama pull nomic-embed-text
ollama pull qwen3.5
```
```bash
ollama run qwen3.5
```

4️⃣ Run the application
```bash
streamlit run app.py
```

📌 How It Works
• Upload research paper PDFs

• Documents are split into chunks

• Embeddings are generated using nomic-embed-text

• FAISS stores vector embeddings locally

• User queries are matched against relevant chunks

• LLM generates answers strictly based on retrieved context

💡 Example Use Cases
• Summarizing research papers

• Understanding complex methodologies

• Comparing contributions of multiple papers

• Extracting key findings and insights

• Literature review assistance

⚠️ Limitations
• Answers are strictly limited to uploaded documents

• Requires Ollama to be installed locally

• Large PDFs may take time to index initially

🔮 Future Improvements
• Citation-aware responses (page-level references)

• PDF highlight feature

• Hybrid search (BM25 + FAISS)

• Cloud deployment (Docker + API backend)


📜 License

This project is open-source and available for educational and research purposes.

