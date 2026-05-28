import os
from dotenv import load_dotenv

load_dotenv()

MODEL_NAME = os.getenv("MODEL_NAME", "openrouter/meta-llama/llama-3.1-8b-instruct:free")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")

MAX_STEPS = 150
CONTEXT_PRESSURE_THRESHOLD_TOKENS = 80_000
MAX_SOURCES = 10
MAX_RETRIES_PER_STEP = 3
MIN_FACT_CONFIDENCE = 0.6
SEARCH_QUERIES_PER_STEP = 5
MAX_SOURCE_CHARS = 3000

RUNS_DIR = "./runs"
OUTPUT_DIR = "./output"


def get_llm():
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=MODEL_NAME,
        base_url=OPENROUTER_BASE_URL,
        api_key=OPENROUTER_API_KEY,
        temperature=0.2,
    )
