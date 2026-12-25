"""Compare retrieval methods with Hit Rate and MRR.

Usage: python evaluate.py your.pdf eval_questions.json
"""
import json
import sys

from rag import KnowledgeBase, get_reranker, load_pdf, retrieve


def evaluate(kb, tests, mode, top_k=4):
    hits, reciprocal = 0, 0.0
    for test in tests:
        docs = retrieve(test["question"], kb, mode=mode, multi_query=False, top_k=top_k)
        for rank, doc in enumerate(docs, 1):
            text = " ".join(doc.page_content.lower().split())
            if test["expected_text"].lower() in text:
                hits += 1
                reciprocal += 1 / rank
                break
    return hits / len(tests), reciprocal / len(tests)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    with open(sys.argv[2], encoding="utf-8") as file:
        tests = json.load(file)
    kb = KnowledgeBase(load_pdf(sys.argv[1], sys.argv[1]))
    modes = ["vector", "hybrid"]
    if get_reranker():
        modes.append("hybrid_rerank")
    print(f"\n{'Method':<16}{'Hit@4':>8}{'MRR':>8}")
    for mode in modes:
        hit, mrr = evaluate(kb, tests, mode)
        print(f"{mode:<16}{hit:>8.2f}{mrr:>8.2f}")
