"""Listing 3.2: Reading token usage and metadata"""
print(type(response).__name__)
print(response.usage_metadata)
print(response.response_metadata.get("model_name"),
      response.response_metadata.get("finish_reason"))
