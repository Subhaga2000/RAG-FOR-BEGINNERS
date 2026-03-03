from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

# Load environment variables
load_dotenv()

# Connect to vector DB
persistent_directory = "db/chroma_db"

embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")

db = Chroma(
    persist_directory=persistent_directory,
    embedding_function=embedding_model
)

# AI model
model = ChatOpenAI(model="gpt-4o")

# Store conversation history
chat_history = []


def ask_question(user_question):
    print(f"\n--- User query: {user_question} ---")

    messages = [
        SystemMessage(content="You are a helpful assistant.")
    ] + chat_history + [
        HumanMessage(content=user_question)
    ]

    result = model.invoke(messages)
    answer = result.content

    print("\nAI:", answer)

    # Save history
    chat_history.append(HumanMessage(content=user_question))
    chat_history.append(SystemMessage(content=answer))


def start_chat():
    print("Ask me questions! Type 'quit' to exit.")

    while True:
        question = input("\nYour question: ")

        if question.lower() == "quit":
            print("Goodbye!")
            break

        ask_question(question)


if __name__ == "__main__":
    start_chat()
