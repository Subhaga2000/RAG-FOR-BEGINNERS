from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

#load enviroment variables
load_dotenv()

#initializing the llm
llm = ChatOpenAI(model="gpt-4o",temperature=0)

#tesla text to chunk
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
this is one very long paragraph that definitely exeeds our 100 character limit and has no double
"""
#create the prompt

prompt = f"""You are a text chunking expert.Split this text into logical chuncks.

rules:
1. Each chunk should be no more than 100 characters long.
2. Try to split at natural breakpoints like sentences or paragraphs.
3. If a sentence exceeds 100 characters, split it at the nearest word boundary.
4. put "<<<SPLIT>>>" between chunks.

Text to chunk:"""

