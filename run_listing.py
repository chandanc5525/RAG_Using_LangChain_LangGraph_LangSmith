"""Run one book listing with the right folder for imports, data and .env.

Usage: python run_listing.py chapters/ch05_chunking/listing_05_01_....py
Chapters 1-12 run inside workbench/, Chapters 13-16 inside askmydocs/.
"""
import os
import runpy
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
listing = Path(sys.argv[1]).resolve()
chapter = int(listing.parent.name[2:4])
work = ROOT / ("askmydocs" if chapter >= 13 else "workbench")

os.chdir(work)
sys.path.insert(0, str(work))
load_dotenv(work / ".env") or load_dotenv(ROOT / ".env")
sys.argv = [str(listing)] + sys.argv[2:]
runpy.run_path(str(listing), run_name="__main__")
