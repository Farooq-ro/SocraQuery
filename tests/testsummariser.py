from pdfprocess import extxt
from summariser import generate_summary
import time
start=time.time()
text= extxt("sample.pdf")
summary=generate_summary(text)
print(summary)
end=time.time()
print("time",end-start)