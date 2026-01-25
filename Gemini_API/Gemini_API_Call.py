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
question = "Can you tell me about the Yeshiva University computer science program?"

response = client.models.generate_content(
    model="gemini-3-flash-preview", contents=question
)
print("Question sent to Gemini API:")
print(question)
print("Response from Gemini API:")
print(response.text)