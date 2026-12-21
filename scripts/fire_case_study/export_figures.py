"""Render the PDF figures to PNG using pypdfium2 and Pillow."""
import pypdfium2 as pdf
from pathlib import Path
out=Path(__file__).resolve().parents[2]/'docs/fire-case-study'
p=pdf.PdfDocument(out/'fire-in-31-intervals.pdf')
for i in range(len(p)):
    img=p[i].render(scale=3).to_pil()
    img.save(out/f'figure-{i+1}.png')
    img.resize((820,920)).save(out/f'.cache/preview{i+1}.png')

