"""Listing 13.6: Using the settings"""
from app.config import Settings, settings

print(settings.model, settings.top_k, settings.index_dir)
test_settings = Settings(top_k=8)
print(test_settings.top_k)
