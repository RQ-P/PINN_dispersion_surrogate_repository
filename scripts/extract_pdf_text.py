"""Extract text from the three PDFs in article/ into article/extracted/."""
import os
import sys

from pypdf import PdfReader

ROOT = r"C:\Users\Administrator\PycharmProjects\PythonProject_PINN"
SRC = os.path.join(ROOT, "article")
DST = os.path.join(ROOT, "article", "extracted")
os.makedirs(DST, exist_ok=True)

for name in os.listdir(SRC):
    if not name.lower().endswith(".pdf"):
        continue
    path = os.path.join(SRC, name)
    reader = PdfReader(path)
    n = len(reader.pages)
    parts = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        parts.append(f"===== PAGE {i+1}/{n} =====\n{text}\n")
    out = os.path.join(DST, name[:-4] + ".txt")
    with open(out, "w", encoding="utf-8") as f:
        f.write(f"# {name} ({n} pages)\n\n")
        f.write("\n".join(parts))
    print(f"{name}: {n} pages -> {out}", flush=True)
print("DONE", flush=True)
