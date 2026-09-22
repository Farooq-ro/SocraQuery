import json
with open("data/sections.json","r") as f:
    sections=json.load(f)

for heading in sections:
    print("\n")
    print("="*50)
    print(heading)
    print("=*50")
    print(sections[heading]["text"][:500])
    
