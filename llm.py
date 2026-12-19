import os

from dotenv import load_dotenv
from langchain_nvidia_ai_endpoints import ChatNVIDIA

load_dotenv()

api_key = os.getenv("NVIDIA_API_KEY")
if not api_key:
    raise RuntimeError(
        "NVIDIA_API_KEY is not set. Set it in PowerShell or add it to .env."
    )

llm = ChatNVIDIA(
    model="nvidia/nemotron-3.5-lightning-30b-a3b",
    api_key=api_key,
)

response = llm.invoke("Explain what an SDET does in two sentences.")
print(response.content)
