"""Listing 3.1: `hello_llm.py`: the first call to the local model"""
import os

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()

llm = ChatOpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY"),
    model=os.getenv("MODEL"),
    temperature=0.1,
)

response = llm.invoke(
    "In two sentences, what is a vector database? /no_think")
print(response.content)
