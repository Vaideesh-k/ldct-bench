import fitz, json, sys, re
doc=fitz.open(sys.argv[1]); keys=json.load(open("keys.json"))
pages=[[re.sub(r"\s+"," ",l).strip() for l in p.get_text().split("\n")] for p in doc]
def last(pred):
    hit=None
    for i,ls in enumerate(pages):
        if any(pred(l) for l in ls): hit=i+1
    return hit
def first(pred):
    for i,ls in enumerate(pages):
        if any(pred(l) for l in ls): return i+1
PN={"Title page":1}
for k in ["ACKNOWLEDGMENTS","Certificate","ABSTRACT","LIST OF FIGURES","LIST OF TABLES"]:
    PN[k]=first(lambda l,k=k:l==k)
for t in keys["toc"]:
    pre=t[:30]; PN[t]=last(lambda l,pre=pre:l.startswith(pre))
for f in keys["figs"]+keys["tabs"]:
    PN[f]=last(lambda l,f=f:l.startswith(f+":"))
miss=[k for k,v in PN.items() if v is None]; print("pages",len(pages),"missing",miss)
json.dump(PN,open("pages.json","w"),indent=0)
print({k:PN[k] for k in list(PN)[:12]})
