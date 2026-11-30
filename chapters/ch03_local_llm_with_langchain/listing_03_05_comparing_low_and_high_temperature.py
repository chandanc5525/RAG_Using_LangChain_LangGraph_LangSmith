"""Listing 3.5: Comparing low and high temperature"""
prompt = ("Suggest a name for a document Q&A app. "
          "One line. /no_think")
for t in (0.0, 1.0):
    varied = llm.bind(temperature=t)
    names = [strip_think(varied.invoke(prompt).content)
             for _ in range(3)]
    print(f"temperature={t}: {names}")
