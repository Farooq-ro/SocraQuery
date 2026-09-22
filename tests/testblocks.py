import fitz

pdf = fitz.open("sample.pdf")

page = pdf[1]

blocks = page.get_text("blocks")

for i, block in enumerate(blocks):

    print("\n")
    print("=" * 50)
    print(f"BLOCK {i}")
    print("=" * 50)

    print(block[4])