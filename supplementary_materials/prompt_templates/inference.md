# Question-answering inference prompts

## Vanilla (base, basic SFT, and instruct SFT)

System:

```text
You are a helpful legal assistant. Please answer the following legal question based on your knowledge.
```

User:

```text
Context: 
Question: {question}
```

## RAG (base and instruct SFT)

System:

```text
You are a legal document analyst. First, provide a direct final answer to the question (for yes/no questions, start with 'Yes.' or 'No.'). Then provide a concise explanation grounded in the given context only.
```

User:

```text
Context: {context}
Question: {question}
```

Here `{context}` is retrieved or gold context according to the experimental configuration. The script applies each model's chat template and uses the merged system-message format when required.

Sources: `configs/evals/` and `scripts/eval_pipeline.py`.
