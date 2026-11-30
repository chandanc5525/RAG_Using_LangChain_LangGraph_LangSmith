"""Listing 2.14: Reading the three settings"""
import os

from dotenv import load_dotenv

found = load_dotenv()
print("Found .env:", found)

base_url = os.getenv("BASE_URL")
api_key = os.getenv("API_KEY")
model = os.getenv("MODEL", "qwen3:1.7b")

print("BASE_URL:", base_url)
print("API_KEY :", api_key[:2] + "***" if api_key else None)
print("MODEL   :", model)
