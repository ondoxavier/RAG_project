import os
import fitz  # PyMuPDF


def highlight_snippet_to_png(pdf_path: str, page_number: int, snippet: str, out_png_path: str) -> bool:
    """
    Génère une image PNG de la page avec surlignage (approx) du snippet.
    - page_number : 1-based
    - snippet : extrait texte (on utilise un sous-extrait pour search_for)
    Retourne True si au moins une zone a été trouvée.
    """
    if not os.path.exists(pdf_path) or page_number < 1:
        return False

    doc = fitz.open(pdf_path)
    if page_number > doc.page_count:
        return False

    page = doc.load_page(page_number - 1)

    # 🔎 Préparer une "clé" courte pour augmenter les chances de match
    key = snippet.strip().replace("\n", " ")
    key = " ".join(key.split())
    key = key[:120]  # on garde un extrait

    # ✅ Compatible: pas de hit_max, on limite nous-mêmes
    rects = page.search_for(key)
    rects = rects[:8]  # limite à 8 surlignages max

    for r in rects:
        annot = page.add_highlight_annot(r)
        annot.update()

    # Export image
    pix = page.get_pixmap(dpi=150)
    pix.save(out_png_path)

    return len(rects) > 0
