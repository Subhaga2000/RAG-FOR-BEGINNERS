import os
from langchain_community.document_loaders import PyPDFLoader, TextLoader, DirectoryLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv

load_dotenv()

#1. Load documents
def load_documents(docs_path = "docs"):
    """Load all text files from the docs directory."""
    print(f" loading documents from {docs_path}...")


    # check if docs directory exists
    if not os.path.exists(docs_path):
        raise FileNotFoundError(f"The directory {docs_path} does not exist.Please create it and add your company files")
    
    # load all text files from the docs directory
    loader = DirectoryLoader(
        path=docs_path,
        glob="**/*.txt",
        loader_cls=TextLoader
    )

    documents = loader.load()

    if len(documents) == 0:
        raise FileNotFoundError(f"No text files found in the directory {docs_path}. Please add your company files to the directory.")
    
    for i, doc in enumerate(documents[:2]): #show first 2 documets
        print(f"Document {i+1}:")
        print(f" Source: {doc.metadata['source']}")
        print(f" Contetnt length: {len(doc.page_content)} characters")
        print(f" Content preview: {doc.page_content[:100]}...") # show first 100 characters of the content
        print(f" metadata: {doc.metadata}")

    return documents


#2. Split documents into chunks
def split_documents(documents, chunk_size=800, chunk_overlap=200):
    """Split documnets into smaller chunks with overlap."""
    print("Splitting documents into chunks...")
    
    text_splitter = CharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )

    chunks = text_splitter.split_documents(documents)

    if chunks:

        for i, chunk in enumerate(chunks[:5]):
            print(f"\n---chunk {i+1}---")
            print(f"Sources: {chunk.metadata['source']}")
            print(f"Content length: {len(chunk.page_content)} characters")
            print(f"Content:")
            print(chunk.page_content)
            print("-"* 50)

        if len(chunks) > 5:
            print(f"...and {len(chunks) - 5} more chunks.")

    return chunks


#3. Embed chunks and storing in vectorDB
def create_vector_store(chunks, persist_directory="db/chroma_db"):
    """create and perists chromaDB vector store."""
    print("Creating embedding and storing in ChromaDB...")

    embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")

    #Create ChromaDB vector store
    print("---creating vector store---")
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=persist_directory,
        collection_metadata={"hnsw:space": "cosine"}
    )
    print("---Finished creating vector store---")

    print(f"Vector store created and saved to {persist_directory}")

    return vector_store

    

def main():
    print("Main function started.")

    #1. Load documents
    documents = load_documents(docs_path="docs")

    #2. Split documents into chunks
    chunks = split_documents(documents)

    #3. Embed chunks and storing in vectorDB
    vectorstore = create_vector_store(chunks)



if __name__ == "__main__":
    main()