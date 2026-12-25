"""Terminal version of the assistant."""
import sys

from rag import KnowledgeBase, ask_question, create_llm, load_pdf, source_label

path = sys.argv[1] if len(sys.argv) > 1 else "documents/AI_RAG_Testing_Employee_Policy.pdf"
kb = KnowledgeBase(load_pdf(path, path.replace("\\", "/").split("/")[-1]))
llm = create_llm()
history = []
print(f"Ready: {len(kb.chunks)} chunks. Type 'exit' to close.")

while True:
    question = input("\nYou: ").strip()
    if question.lower() == "exit":
        break
    if not question:
        continue
    stream, docs, _ = ask_question(question, kb, llm, history)
    print("\nAI: ", end="")
    answer = ""
    for token in stream:
        answer += token
        print(token, end="", flush=True)
    print("\n\nSources:")
    for n, doc in enumerate(docs, 1):
        print(f"  [{n}] {source_label(doc)}")
    history.append({"user": question, "ai": answer})
