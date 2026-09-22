from pdfprocess import extxt
from chunker import chunk_text
from llm import generate

text=extxt("sample.pdf")
chunks=chunk_text(text)
print("chunks:",len(text))
for i, chunk in enumerate(chunks):
    print(f"\n summarising chunk {i+1}...")
    summary=generate(
        f"""
        summarize this study material.
        {chunk}
        """
    )
    print(summary)
