import fitz  # PyMuPDF
import os
import re

pdf_path = "data/24-10-2025.pdf"
output_dir = "data/optimized_chunks"
os.makedirs(output_dir, exist_ok=True)

doc = fitz.open(pdf_path)

# === Step 1: detect titles con tamaño de fuente grande ===
titles = []

for page_num in range(len(doc)):
    page = doc.load_page(page_num)
    blocks = page.get_text("dict")["blocks"]

    current_title = ""
    current_y = None
    last_size = None
    last_y = None

    page_titles = []

    for block in blocks:
        if "lines" not in block:
            continue

        for line in block["lines"]:
            for span in line["spans"]:
                text = span["text"].strip()
                size = span["size"]
                bbox = span["bbox"]
                y0 = bbox[1]

                if not text or size < 35:
                    continue

                # continuar título previo si parece fragmentado
                continues_prev = False
                if current_title:
                    same_size = abs(size - last_size) < 1
                    close_vertically = abs(y0 - last_y) < 40
                    starts_lower = text[0].islower() if text else False
                    if same_size and close_vertically and starts_lower:
                        continues_prev = True

                if continues_prev:
                    current_title += " " + text
                else:
                    if current_title:
                        page_titles.append((page_num, current_y, current_title.strip(), last_size))
                    current_title = text
                    current_y = y0

                last_size = size
                last_y = y0

    if current_title:
        page_titles.append((page_num, current_y, current_title.strip(), last_size))

    titles.extend(page_titles)

# === Step 2: merge títulos fragmentados ===
merged_titles = []
for page, y0, title, size in titles:
    if merged_titles:
        prev_page, prev_y, prev_title, prev_size = merged_titles[-1]
        if (
            page == prev_page
            and abs(size - prev_size) < 1
            and title and title[0].islower()
        ):
            merged_titles[-1] = (prev_page, prev_y, prev_title + " " + title, prev_size)
            continue
    merged_titles.append((page, y0, title, size))

# === Step 3: extraer chunks basados en bloques ===
chunks = []
seen_texts = set()

for i, (page, y0, title, size) in enumerate(merged_titles):
    # determinar límite inferior del chunk
    if i + 1 < len(merged_titles):
        next_page, next_y0, _, _ = merged_titles[i + 1]
        if next_page == page:
            y1 = next_y0
        else:
            y1 = doc.load_page(page).rect.height
    else:
        y1 = doc.load_page(page).rect.height

    page_obj = doc.load_page(page)
    blocks = page_obj.get_text("dict")["blocks"]

    # juntar texto de bloques dentro del área del chunk
    chunk_text = ""
    for block in blocks:
        if "lines" not in block:
            continue
        block_y0 = block["bbox"][1]
        block_y1 = block["bbox"][3]
        if block_y0 >= y0 and block_y1 <= y1:
            for line in block["lines"]:
                for span in line["spans"]:
                    t = span["text"].strip()
                    if t:
                        chunk_text += t + " "

    chunk_text = chunk_text.strip()
    if not chunk_text or chunk_text in seen_texts:
        continue
    seen_texts.add(chunk_text)

    # limpiar nombre de archivo
    clean_title = re.sub(r"[^\w\s-]", "", title).strip().replace(" ", "_")
    filename = f"{page+1:02d}_{clean_title[:40]}.txt"
    output_path = os.path.join(output_dir, filename)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(f"Title: {title}\n\n{chunk_text}")

    chunks.append({"page": page + 1, "title": title, "path": output_path})

print(f"✅ {len(chunks)} chunks creados en {output_dir}")
for c in chunks:
    print(f"[Page {c['page']}] {c['title']}")
