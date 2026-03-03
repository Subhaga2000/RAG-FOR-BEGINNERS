from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

load_dotenv()

persistent_directory = "db/chroma_db"

#load embeddings and vector store
embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")

db = Chroma(
    persist_directory=persistent_directory,
    embedding_function=embedding_model,
    collection_metadata={"hnsw:space": "cosine"}
)

#search for relevent documents
query = "Which island does spacez lease for its launches in the pacific?"

retriver = db.as_retriever(search_kwargs={"k":3})

#retriver = db.as_retriever(
#    search_type = "similarity_score_threshhold",
#    search_kwargs = {
#       "score_threshold": 0.3, #only return chuncks with cosine similartity >/ 0.3
#       "k": 5
#    }
#)

relevant_docs = retriver.invoke(query)

print(f"User query: {query}")

#Display results
print("---context---")
for i, doc in enumerate(relevant_docs, 1):
    print(f"Document {i}: \n{doc.page_content}\n")



#combine the queary and the relevent documnet
combined_input = f"""Based on the following documennts, please answer this question: {query}

Documents:
{chr(10).join([f"-{doc.page_content}" for doc in relevant_docs])}

please provide a clear,helpful answer using only the information from these documnets.if you can't find the answer in the documnets, say you don't know."""

#create a chatopenai model
model = ChatOpenAI(model="gpt-4o")

#define the message for the model
messages = [
    SystemMessage(content="You are a helpful assistant that answers questions based on the provided documents."),
    HumanMessage(content=combined_input)
]