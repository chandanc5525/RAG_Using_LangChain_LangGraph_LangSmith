"""Listing 3.9: Extracting structured information as JSON"""
from langchain_core.output_parsers import JsonOutputParser

extract = ChatPromptTemplate.from_messages([
    ("system", "Extract the facts as JSON with the keys "
               '"title", "year" and "authors" (a list). '
               "Output only JSON."),
    ("human", "{text} /no_think"),
])
to_json = (extract | llm | StrOutputParser()
           | RunnableLambda(strip_think) | JsonOutputParser())

text = ("The paper 'Retrieval-Augmented Generation for "
        "Knowledge-Intensive NLP Tasks' by Patrick Lewis and "
        "Ethan Perez appeared at NeurIPS in 2020.")
try:
    facts = to_json.invoke({"text": text})
    print(facts["title"], facts["year"], facts["authors"])
except Exception as error:
    print("Could not parse the model's answer:", error)
