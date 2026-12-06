import pandas as pd

# Negative sentences: "PMID NEG sentence" 
neg_rows = []
with open("data/raw/ADE-NEG.txt", encoding="utf-8") as f:
    for line in f:
        pmid, tag, text = line.rstrip("\n").split(" ", 2)
        neg_rows.append((pmid, text))
neg = pd.DataFrame(neg_rows, columns=["pmid", "text"])

# Positive relations: "PMID|sentence|AE|start|end|drug|start|end" 
pos_rows = []
with open("data/raw/DRUG-AE.rel", encoding="utf-8") as f:
    for line in f:
        fields = line.rstrip("\n").split("|")
        pmid = fields[0]
        text = "|".join(fields[1:-6])   # the sentence itself may contain "|"
        effect = fields[-6]             # count from the right end
        drug = fields[-3]
        pos_rows.append((pmid, text, drug, effect))
pos = pd.DataFrame(pos_rows, columns=["pmid", "text", "drug", "effect"])

print("Negative rows:", len(neg))
print("Positive rows:", len(pos))
print(pos.head())

# How many unique positive sentences? 
a = pos.drop_duplicates(subset=["text"])
b = pos.drop_duplicates(subset=["pmid", "text"])   # composite key
print("Dedup by text only:", len(a))
print("Dedup by pmid+text:", len(b))

# Which sentence repeats the most?
counts = pos.groupby(["pmid", "text"]).size().sort_values(ascending=False)
print(counts.head())
top_pmid, top_text = counts.index[0]
print(pos[(pos.pmid == top_pmid) & (pos.text == top_text)][["drug", "effect"]])

# Negatives: check duplicates as well
print("Negative rows after dedup:", len(neg.drop_duplicates(subset=["pmid", "text"])))
print(neg[neg.duplicated(["pmid", "text"], keep=False)].sort_values("text"))

# Is any sentence labeled both positive and negative?
overlap = set(pos.text) & set(neg.text)
print("Sentences in both pos and neg:", len(overlap))

# How many distinct PMIDs in total? 
whole = pd.concat([pos[["pmid", "text"]], neg], ignore_index=True)
print("Duplicated rows in whole:", whole.duplicated(subset=["pmid", "text"]).sum())
print("Unique sentences in whole:", len(whole) - whole.duplicated(subset=["pmid", "text"]).sum())
print("Unique PMIDs:", whole["pmid"].nunique())