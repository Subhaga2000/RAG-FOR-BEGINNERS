from langchain_experimental.text_splitters import SemanticChunker
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

#load enviroment variables
load_dotenv()

#same tesla text but structured to show semantic grouping
tesla_text = """Tesla's Q3 Results
Tesla reported record revenue of $25.28 in Q3 2024.
The company exceed analyst expectations by 15%.
Revenue growth was driven by strong vehicle delivers.

Model Y Performance
The Model Y became the best-selling vehicle globally, with 350,000 units solds.
Customer satisfaction remains high with a 4.8/5 rating.
Model Y's success is attributed to its affordability and range.

production Challenges
Supply chain disruptions impacted production in Q3.
The company is working to mitigate these issues in the coming quarters.
this is one very long paragraph that definitely exeeds our 100 character limit and has no double newlines inside it which means it will be split into multiple chunks by the character text splitter. This is a great way to test how the character text splitter handles long paragraphs without natural breakpoints.

"""

#sementic chuncker - groups by menaing not structure
semantic_splitter = SemanticChunker(
    embedding_function=OpenAIEmbeddings(),
    breakpoint_threshold_type = "percentile",
    breakpoint_threshold_amount = 70
)



chunks = semantic_splitter.split_text(tesla_text)

print("Semantic Chunking Result:")
print("="*50)
for i, chunk in enumerate(chunks, 1):
    print(f"Chunk {i}: ({len(chunk)} chars)")
    print(f'"{chunk}"')
    print()