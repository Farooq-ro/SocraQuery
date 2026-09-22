from pdfprocess import extxt
from chunker import chunk_text

text=extxt("sample.pdf")
print("total chars:",len(text))
chunks=chunk_text(text)
print("total chunks:",len(chunks))

for i, chunk in enumerate(chunks):
    print(f"\n chunk {i+1}")
    print(chunk[:300])