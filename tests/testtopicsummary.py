from pdfprocess import extxt
from topicsummary import summarise_topic
import time

text= extxt("sample.pdf")
start=time.time()

summary=summarise_topic(
    "big data analytics",
    text
)
print(summary)
end=time.time()
print("time",end-start)