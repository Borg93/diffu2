import csv, json, sys, unicodedata, collections, re
from rapidfuzz.distance import Levenshtein as L
src = open("runs/htr/rlvr/analyse_pilot.py").read().split("\n"); ns = {}
exec("\n".join(l for l in src if l.startswith(("import", "from", "TABLE", "LAYOUT", "def text"))), ns); text = ns["text"]
E = "/mnt/scratch/gabriel/htr/rlvr/eval"
def rows(p): return [json.loads(l) for l in open(p).read().split("\n") if l.strip()]
def load(run):
    sc = {r["id"]: r for r in csv.DictReader(open(f"{E}/{run}/scores/hf_norepeat10.monitor.tsv"), delimiter="\t")}
    rd = {r["id"]: text(r["raw"]) for r in rows(f"{E}/{run}/reads/hf_norepeat10.monitor.jsonl")}
    return sc, rd
truth = {r["id"]: text(r["target"]) for r in rows("/mnt/scratch/gabriel/htr/rlvr/data_dev_all/monitor.jsonl")}
sc, rd = load("full_1206_2231_s1024_dev974")
ids = [i for i in sc if i in rd and i in truth and sc[i]["looped"] == "0" and sc[i]["capped"] == "0"]
chars = sum(len(truth[i]) for i in ids)
base = lambda c: unicodedata.normalize("NFD", c)[0]
def kind(a, b):
    if a.lower() == b.lower(): return "case only (a/A)"
    if base(a).lower() == base(b).lower(): return "accent only (a/ä/å, o/ö)"
    if a.isdigit() or b.isdigit(): return "a digit involved"
    if not a.isalnum() and not b.isalnum(): return "punctuation for punctuation"
    if a.isalpha() and b.isalpha(): return "letter for another letter"
    return "letter against punctuation or space"
sub = collections.Counter(); pairs = collections.Counter(); dele = collections.Counter(); ins = collections.Counter()
delk = collections.Counter(); insk = collections.Counter(); vol = collections.defaultdict(lambda: [0, 0])
def ck(c): return "space" if c == " " else "digit" if c.isdigit() else "letter" if c.isalpha() else "punctuation"
for i in ids:
    t, r = truth[i], rd[i]; ops = L.editops(t, r)
    v = sc[i]["volume"].split("/")[-1]; vol[v][0] += len(ops); vol[v][1] += len(t)
    for o in ops:
        if o.tag == "replace":
            a, b = t[o.src_pos], r[o.dest_pos]; sub[kind(a, b)] += 1; pairs[(a, b)] += 1
        elif o.tag == "delete": dele[t[o.src_pos]] += 1; delk[ck(t[o.src_pos])] += 1
        else: ins[r[o.dest_pos]] += 1; insk[ck(r[o.dest_pos])] += 1
p = lambda n: f"{100*n/chars:.2f}"
print(f"{len(ids)} pages without a loop, {chars} truth characters")
print("WRONG CHARACTER (truth -> read), points of CER:")
for k, n in sub.most_common(): print(f"  {k:38s} {p(n)}")
print("MISSED characters by kind:", {k: p(n) for k, n in delk.most_common()})
print("ADDED characters by kind: ", {k: p(n) for k, n in insk.most_common()})
print("top 25 confusions truth>read:", " ".join(f"{a}>{b}:{n}" for (a, b), n in pairs.most_common(25)))
print("top missed:", " ".join(f"'{c}':{n}" for c, n in dele.most_common(12)))
print("top added: ", " ".join(f"'{c}':{n}" for c, n in ins.most_common(12)))
print("BY BOOK (CER %, characters):")
for v, (e, c) in sorted(vol.items(), key=lambda x: -x[1][0] / x[1][1]): print(f"  {v[:50]:50s} {100*e/c:5.2f}  {c}")
# how much is convention: CER after folding case, accents kept, punctuation dropped, spaces squeezed
def fold(s, case=True, punct=True):
    if case: s = s.lower()
    if punct: s = "".join(ch for ch in s if ch.isalnum() or ch == " ")
    return " ".join(s.split())
for name, kw in [("case folded", dict(punct=False)), ("punctuation dropped", dict(case=False)), ("both", {})]:
    e = sum(L.distance(fold(truth[i], **kw), fold(rd[i], **kw)) for i in ids); c = sum(len(fold(truth[i], **kw)) for i in ids)
    print(f"CER with {name}: {100*e/c:.2f} %")
# words
tw = ww = wcase = 0
for i in ids:
    a, b = truth[i].split(), rd[i].split()
    for o in L.editops(a, b):
        ww += 1
        if o.tag == "replace" and fold(a[o.src_pos]) == fold(b[o.dest_pos]): wcase += 1
    tw += len(a)
print(f"WER {100*ww/tw:.1f} %; of wrong words, {100*wcase/ww:.0f} % differ only in case or punctuation")
