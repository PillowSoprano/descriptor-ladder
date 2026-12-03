"""Figure preflight (in the spirit of Tavotto's journal checks, for TikZ/pgfplots PDFs).
Usage: python figure_preflight.py [--width-mm 178] fig1.pdf fig2.pdf ...
Reports, at the final printed width: median and smallest font size, share of text under 7 and 8 pt
(APS: lettering >= 2 mm on the journal page, about 8 pt), and the saturated hue families used."""
import sys, colorsys, collections, pymupdf
args = sys.argv[1:]; W = 178.0
if args and args[0] == "--width-mm": W = float(args[1]); args = args[2:]
names = "red orange yellow lime green teal cyan azure blue violet purple magenta".split()
for f in args:
    p = pymupdf.open(f)[0]; s = W/(p.rect.width*25.4/72)
    sz = collections.Counter(); ex = collections.defaultdict(list)
    for b in p.get_text("dict")["blocks"]:
        for l in b.get("lines", []):
            for sp in l["spans"]:
                t = sp["text"].strip()
                if not t: continue
                z = round(sp["size"]*s, 1); sz[z] += len(t)
                if z < 7 and len(ex[z]) < 4: ex[z].append(t[:28])
    hues = collections.Counter()
    for d in p.get_drawings():
        for k in ("fill", "color"):
            col = d.get(k)
            if not col or len(col) != 3: continue
            h, li, sa = colorsys.rgb_to_hls(*col)
            if sa > 0.35 and 0.2 < li < 0.8: hues[int(h*12) % 12] += 1
    tot = sum(sz.values()) or 1; med = sorted(sz.elements())[tot//2] if sz else 0
    lt7 = sum(n for z,n in sz.items() if z<7)/tot; lt8 = sum(n for z,n in sz.items() if z<8)/tot
    print(f"{f.split('/')[-1]} at {W:.0f} mm: median {med:.1f} pt, <7 pt {lt7:.0%}, <8 pt {lt8:.0%}; hues: "
          + ", ".join(f"{names[h]}({n})" for h, n in hues.most_common()))
    for z in sorted(ex)[:3]: print(f"   {z} pt: {ex[z]}")
