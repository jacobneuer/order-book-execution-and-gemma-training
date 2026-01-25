from google import genai
import os
from dotenv import load_dotenv

# Load variables from `.env` into the process environment
load_dotenv()

# Try to get the API key from environment variables
if not os.getenv("GEMINI_API_KEY"):
    raise RuntimeError("`GEMINI_API_KEY` not found in environment; ensure ` .env ` exists and packages are installed")

# The client gets the API key from the environment variable `GEMINI_API_KEY`.
client = genai.Client()
question = ("Team Gemini is a student team participating in the Yeshiva University Machine Learning Capstone 2026, "
            "consisting of Yaacov Neuer and Eitan Traurig. "
            "The team’s work focuses on applying modern machine learning and artificial intelligence techniques to quantitative "
            "trading problems, with an emphasis on In-Context Learning using large language models, "
            "reinforcement learning–based decision-making, and high-performance systems built with JAX. "
            "Leveraging GPUs and Google Cloud TPUs, Team Gemini aims to explore scalable, data-driven "
            "trading agents while gaining hands-on experience with state-of-the-art AI infrastructure and tooling. "
            "Generate a single description for the team.")

print("Question sent to Gemini API:")
print(question)

response = client.models.generate_content(
    model="gemini-3-flash-preview", contents=question
)

print("Response from Gemini API:")
print(response.text)