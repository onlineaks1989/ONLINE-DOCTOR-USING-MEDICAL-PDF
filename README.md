# Medical RAG Chatbot 🩺

This project builds a **Retrieval-Augmented Generation (RAG) chatbot** using:

- [Ollama](https://ollama.com/) — local LLM runner
- [TinyLlama](https://ollama.com/library/tinyllama) — lightweight LLaMA model (~600MB)
- [ChromaDB](https://www.trychroma.com/) — vector database
- A `medical.csv` file containing Q&A data
- A simple UI in Jupyter

---

## ⚙️ Setup

### 1. Install Ollama (Server)

Download and install Ollama from [https://ollama.com/download](https://ollama.com/download)  
Then pull the TinyLlama model:

```bash
ollama pull tinyllama
ollama serve   # starts the local server
2. Install Python Dependencies
💡 Use a virtual environment for safety

bash
Copy code
python3 -m venv venv
source venv/bin/activate
pip install ollama chromadb pandas
📥 Load Your CSV Data into ChromaDB
Put your medical.csv in a known location, e.g.:

bash
Copy code
/home/amit/Music/AI-DATA/medical.csv
Then run in Jupyter:

python
Copy code
from chromadb import PersistentClient
import pandas as pd

# Load CSV
df = pd.read_csv("/home/amit/Music/AI-DATA/medical.csv")

# Create ChromaDB collection
client = PersistentClient(path="./chroma_db")
col = client.get_or_create_collection("medical_data")

# Insert data
for i, row in df.iterrows():
    col.add(
        documents=[row["Answer"]],
        metadatas={"qtype": row["qtype"], "question": row["Question"]},
        ids=[f"doc_{i}"]
    )

print("Inserted", col.count(), "documents.")
💬 Query with TinyLlama + RAG
python
Copy code
import ollama

# Get top docs
results = col.query(query_texts=["Can I take paracetamol in malaria?"], n_results=3)

context = "\n\n".join(results["documents"][0])
prompt = f"Answer based on the following context:\n{context}\n\nQuestion: Can I take paracetamol in malaria?"

# Chat with TinyLlama
response = ollama.chat(
    model="tinyllama",
    messages=[{"role": "user", "content": prompt}]
)

print(response["message"]["content"])
💻 UI Chatbot in Jupyter
python
Copy code
import ipywidgets as widgets
from IPython.display import display

input_box = widgets.Textarea(placeholder="Ask your medical question...")
output_box = widgets.Output()
button = widgets.Button(description="Ask")

def on_click(_):
    question = input_box.value
    results = col.query(query_texts=[question], n_results=3)
    context = "\n\n".join(results["documents"][0])
    prompt = f"Context:\n{context}\n\nQuestion: {question}"
    resp = ollama.chat(model="tinyllama", messages=[{"role":"user","content":prompt}])
    with output_box:
        print("You:", question)
        print("Bot:", resp["message"]["content"], "\n")

button.on_click(on_click)
display(input_box, button, output_box)
📂 Project Structure
bash
Copy code
.
├── chroma_db/         # Chroma vector database
├── medical.csv         # Your dataset
├── README.md
└── notebook.ipynb      # Jupyter notebook
⚡ Notes
tinyllama is small but can be slow on CPU. GPU is recommended.

Reduce n_results in col.query to make it faster.

First run may take longer due to model loading.

yaml
Copy code

---

If you want, I can also make a **ready-to-run Jupyter notebook (`.ipynb`)** that contains all of this code in order.  

Would you like me to generate that notebook file for you?
