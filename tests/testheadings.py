from headingdirectory import get_headin

candidates=get_headin("sample.pdf")
for c in candidates:
    print(
        f"[score:{c['score']}]"
        f"[font:{c['font']}]"
        f"{c['text']}"
    )