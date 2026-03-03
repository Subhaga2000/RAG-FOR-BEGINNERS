from langchain_text_splitters import CharacterTextSplitter, RecursiveCharacterTextSplitter


tesla_text = """Tesla's Q3 Results

Tesla reported record revenue of $25.28 in Q3 2024.

Model Y Performance

The Model Y became the best-selling vehicle globally, with 350,000 units solds.

production Challenges

this is one very long paragraph that definitely exeeds our 100 character limit and has no double newlines inside it which means it will be split into multiple chunks by the character text splitter. This is a great way to test how the character text splitter handles long paragraphs without natural breakpoints.

"""

#example of character text splitter
#splitter1 = CharacterTextSplitter(
#    chunk_size=100,
#    chunk_overlap=0,
#    separator=" " #["\n\n", "\n", " ", ""]
#)

#chunks1 = splitter1.split_text(tesla_text)
#for i, chunk in enumerate(chunks1, 1):
#    print(f"Chunk {i}:({len(chunk)} chars)")
#    print(f'"{chunk}"')
#    print()

#example of recursive character text splitter
print("\n" + "="*60)
print("2. Recursive Character Text Splitter solution")
print("="*60)

recursive_splitter = RecursiveCharacterTextSplitter(
    separators=["\n\n", "\n", " ", ""],
    chunk_size=100,
    chunk_overlap=0
)


chunks2 = recursive_splitter.split_text(tesla_text)
print(f" same problem text ,but with  recursivetextsplitter:")
for i, chunk in enumerate(chunks2, 1):
    print(f"Chunk {i}:({len(chunk)} chars)")
    print(f'"{chunk}"')
    print()

