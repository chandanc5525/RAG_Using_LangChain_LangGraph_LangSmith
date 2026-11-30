"""Listing 12.7: Attaching user feedback to the run that produced an answer"""
import uuid

run_id = uuid.uuid4()
answer = rag_chain.invoke("What is RAG-Sequence?",
                          config={"run_id": run_id})
print(answer)

client.create_feedback(run_id, key="user_score", score=1,
                       comment="Clear and correctly cited.")
