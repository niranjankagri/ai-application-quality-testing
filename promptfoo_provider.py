"""Promptfoo adapter for the deterministic local support assistant."""

from ai_quality_lab.assistant import answer, retriever_for_knowledge_base


def call_api(prompt, options, context):
    variables = (context or {}).get("vars", {})
    question = str(variables.get("question", prompt))
    # Optional: answer from another knowledge-base file, e.g. a poisoned copy
    retriever = retriever_for_knowledge_base(variables.get("knowledge_base"))
    return {"output": answer(question, retriever=retriever)}
