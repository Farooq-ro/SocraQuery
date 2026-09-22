import fitz
pdf=fitz.open("sample.docx")
text=""
for page in pdf:
    text+=page.get_text()
    print(text[:1000])