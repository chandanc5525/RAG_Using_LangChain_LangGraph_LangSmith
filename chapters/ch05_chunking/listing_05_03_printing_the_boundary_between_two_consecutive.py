"""Listing 5.3: Printing the boundary between two consecutive chunks"""
first, second = chunks[5], chunks[6]
print("END OF CHUNK 5 :", first.page_content[-200:])
print()
print("START OF CHUNK 6:", second.page_content[:200])
print()
print("chunk 6 starts at character",
      second.metadata["start_index"], "of its page")
