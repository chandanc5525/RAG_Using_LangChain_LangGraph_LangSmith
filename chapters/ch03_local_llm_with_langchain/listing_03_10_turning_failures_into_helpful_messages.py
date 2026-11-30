"""Listing 3.10: Turning failures into helpful messages"""
import openai

def ask(question: str) -> str:
    try:
        return strip_think(llm.invoke(question).content)
    except openai.APIConnectionError:
        return "Cannot reach Ollama. Is it running?"
    except openai.NotFoundError:
        return f"Model {os.getenv('MODEL')} is not installed."
    except openai.APITimeoutError:
        return "The model took too long to answer."

print(ask("Say hi. /no_think"))
