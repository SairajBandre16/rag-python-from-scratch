"""Score rag.py on your own questions: retrieval, answers, citations and refusals."""
import json
import re
import sys
import time

import rag
from questions import ANSWERABLE, UNANSWERABLE

K = int(sys.argv[1]) if len(sys.argv) > 1 else 4
client = rag.Client(timeout=300)
index = rag.load_index()


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).lower()


def says_idk(reply: str) -> bool:
    return "i don't know" in reply.lower() or "i do not know" in reply.lower()


found = correct = cited = refused = 0
log = []
start = time.perf_counter()
for question, evidence, pattern in ANSWERABLE:
    hits = rag.search(client, index, question, K)
    has = [norm(evidence) in norm(c["text"]) for _, c in hits]
    reply = rag.answer(client, question, hits)
    text = re.sub(r"\[\d+\]", "", reply)  # so a citation like [4] can't pass for the answer 4
    ok = bool(re.search(pattern, text, re.I)) and not says_idk(reply)
    refs = {int(n) for n in re.findall(r"\[(\d+)\]", reply)}
    good_ref = any(1 <= n <= len(hits) and has[n - 1] for n in refs)  # cites the evidence chunk
    found, correct, cited = found + any(has), correct + ok, cited + (ok and good_ref)
    log.append({"q": question, "ok": ok, "found": any(has), "cited": good_ref, "reply": reply})
    print(f"{'OK ' if ok else 'BAD'} {question[:70]}")

for question in UNANSWERABLE:
    hits = rag.search(client, index, question, K)
    reply = rag.answer(client, question, hits)
    refused += says_idk(reply)
    log.append({"q": question, "idk": says_idk(reply), "top": hits[0][0], "reply": reply})
    print(f"{'IDK' if says_idk(reply) else 'ANS'} {question[:70]}")

n, m = len(ANSWERABLE), len(UNANSWERABLE)
print(f"\nk={K}: evidence retrieved {found}/{n}, correct {correct}/{n} "
      f"({cited} citing the right chunk), I don't know {refused}/{m}, "
      f"{(time.perf_counter() - start) / (n + m):.1f} s per question")
with open(f"results_k{K}.json", "w") as f:
    json.dump(log, f, indent=1)  # read the replies: a regex is a rough judge
