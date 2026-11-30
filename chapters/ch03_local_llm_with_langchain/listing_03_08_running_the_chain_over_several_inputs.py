"""Listing 3.8: Running the chain over several inputs"""
topics = ["tokens", "embeddings", "vector stores"]
answers = chain.batch([{"topic": t, "audience": "manager",
                        "sentences": 1} for t in topics])
for topic, answer in zip(topics, answers):
    print(f"{topic}: {answer}")
