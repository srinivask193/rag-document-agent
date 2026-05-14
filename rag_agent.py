from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from dotenv import load_dotenv
import os

# Step 1 - Connect to Groq
load_dotenv()
llm = ChatGroq(
    api_key=os.environ.get("GROQ_API_KEY"),
    model_name="llama-3.3-70b-versatile"
)
# Step 2 - Load document
def load_document(file_path):
    with open(file_path, "r") as f:
        text = f.read()
    return [Document(page_content=text,
                    metadata={"source": file_path})]

# Step 3 - Setup RAG
def setup_rag(file_path):
    print(f"Loading document: {file_path}")
    documents = load_document(file_path)
    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=50
    )
    splits = text_splitter.split_documents(documents)
    print(f"Created {len(splits)} chunks!")
    
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )
    
    vectorstore = Chroma.from_documents(
        documents=splits,
        embedding=embeddings
    )
    
    retriever = vectorstore.as_retriever(
        search_kwargs={"k": 3}
    )
    
    print("RAG setup complete! ✅")
    return retriever

# Step 4 - Answer function
def answer_question(retriever, question):
    print(f"\nQuestion: {question}")
    print("=" * 50)
    
    relevant_docs = retriever.invoke(question)
    context = "\n".join([doc.page_content 
                         for doc in relevant_docs])
    
    prompt = f"""
    You are a helpful document assistant.
    Answer based ONLY on the context!
    If not found say "Not found in document"
    
    Context:
    {context}
    
    Question: {question}
    
    Answer:
    """
    
    response = llm.invoke(prompt)
    print(f"Answer: {response.content}")

# Step 5 - Main chat loop
def main():
    print("=" * 50)
    print("   RAG Document Agent")
    print("=" * 50)
    
    retriever = setup_rag("sample.txt")
    
    print("\nAsk questions about the document!")
    print("Type 'quit' to exit\n")
    
    while True:
        question = input("You: ").strip()
        
        if question.lower() == "quit":
            print("Goodbye! 👋")
            break
        elif question == "":
            print("Please type a question!")
        else:
            answer_question(retriever, question)

if __name__ == "__main__":
    main()