import pandas as pd, lance, json, re, difflib
from PIL import Image, ImageDraw
O="/mnt/scratch/gabriel/htr/page_quality/pool_1211"
b=pd.read_parquet(f"{O}/built_scored.parquet").set_index("page"); look=json.load(open(f"{O}/look.json"))
d=lance.dataset("runs/htr/curate/train_pages.lance")
pages=list(b[b.image.isin(look["differ"][:4])].index)+look["rescued"][:3]+look["dropped"][:3]
q="page IN ("+",".join(f"'{p}'" for p in pages)+")"
t=d.to_table(columns=["page","page_image","label","read_nemotron","page_covered"],filter=q).to_pandas().set_index("page")
strip=lambda s:" ".join(re.sub(r"<[^>]+>"," ",s or "").split())
def cell(p):
    im=Image.open(t.page_image[p]).convert("RGB"); im.thumbnail((520,760)); c=Image.new("RGB",(540,800),"white"); c.paste(im,(10,36))
    r=b.loc[p]; ImageDraw.Draw(c).text((10,8),f"{p} page {r.page_quality_bad:.2f} scan {r.scan_score:.2f} dis {r.disagreement:.2f} lines {int(r.old_lines)}",fill="black"); return c
def sheet(name,ps):
    s=Image.new("RGB",(540*len(ps),800),"white")
    for k,p in enumerate(ps): s.paste(cell(p),(540*k,0))
    s.save(f"{O}/{name}.jpg",quality=80)
dif=[p for p in pages if b.loc[p].image in look["differ"][:4]]; dif.sort(key=lambda p:(b.loc[p].image,b.loc[p].side))
sheet("look_differ_a",dif[:4]); sheet("look_differ_b",dif[4:8]); sheet("look_rescued_dropped",look["rescued"][:3]+look["dropped"][:3])
for group,ps in (("DIFFER",dif),("RESCUED (page good, scan bad)",look["rescued"][:3]),("DROPPED (page bad, scan good)",look["dropped"][:3])):
    print("=====",group)
    for p in ps:
        r=b.loc[p]; a,c=strip(t.label[p]),strip(t.read_nemotron[p])
        out=[f"[{a[i1:i2][:40]} => {c[j1:j2][:40]}]" for tag,i1,i2,j1,j2 in difflib.SequenceMatcher(None,a,c,autojunk=False).get_opcodes() if tag!="equal"]
        print(f"{p} {r.side} page {r.page_quality_bad:.2f} scan {r.scan_score:.2f} dis {r.disagreement:.3f} scan_dis {r.scan_disagreement:.3f} label {int(r.label_chars)} read {int(r.read_chars)} lines {int(r.old_lines)} covered {t.page_covered[p]:.2f}")
        print("   label:",a[:110]); print("   read :",c[:110]); print("   diffs:",len(out)," ".join(out[:8])[:420])
