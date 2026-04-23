from dotenv import load_dotenv
import os
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_community.vectorstores import FAISS
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain.agents import create_agent
from langchain_tavily import TavilySearch
from langchain_core.prompts import PromptTemplate


load_dotenv()

print("Loading and indexing documents...")

FAISS_PATH = "./faiss_index"
DATA_PATH = "./data"

# Load
loader = DirectoryLoader(DATA_PATH, glob="**/*.pdf", loader_cls=PyPDFLoader)
documents = loader.load()

# Split
splitter=RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = splitter.split_documents(documents)

# Embeddings
embeddings = OllamaEmbeddings(model="nomic-embed-text")

# Vector store index
# vectorstore=None

if not os.path.exists(FAISS_PATH):
    print("Building new FAISS index...")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(FAISS_PATH)    
    print("Index saved to disk.")

# else:         -- keep the vectorstore outside else block so that its scope is not limited and the tool can access it

print("Loading existing FAISS index from disk...")
vectorstore = FAISS.load_local(
    FAISS_PATH,
    embeddings,
    allow_dangerous_deserialization=True
)

# Retrieve and Generate Response

@tool
def retrieve_info(query)->str:
    """ Search and retrieve the relevant information from the documents against the query 
    Args:
        query: Query to be searched

    Returns:
        context: relevant information against the query
    """
    retriever = vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 4}
            )
        
    retrieved_docs = retriever.invoke(query)
    context = "\n\n".join(doc.page_content for doc in retrieved_docs)

    return context

# Prompt
system_prompt = """You are a helpful assistant for question answer task.
use the retrieve_info tool to get the relevant context and information for the user query
Answer the question from the information in the retreived context.
If you don't find the answer in the context, say you don't have enough information to answer. 
DO NOT make up an answer.
"""

llm = ChatOllama(model="llama3.2:3b", temperature=0)
tools=[retrieve_info]

rag_agent=create_agent(
    model=llm,
    system_prompt=system_prompt,
    tools=tools
)

# Run
def ask(query: str):
    print("="*100)
    print(f"Question: {query}")
    print("="*100)

    result = rag_agent.invoke({
        "messages":HumanMessage(content=query)
    })
    
    final_answer = result["messages"][-1].content
    
    print(f"\nAnswer: {final_answer}\n")
    # return final_answer


if __name__ == "__main__":

    while True:
        question=input("Please enter your query:").strip()
        if question.lower() in ("exit","q"):
            break
        if not question:
            continue
        ask(question)
    
    # ask("How many days of annual leave are employees entitled to?")
    # ask("What is the current AI news?")