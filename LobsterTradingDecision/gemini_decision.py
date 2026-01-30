from google import genai
import os
from dotenv import load_dotenv

def ask_gemini_for_decision(snapshot_description):
    """
    Sends a snapshot description to Gemini and asks for a BUY / SELL / HOLD decision.
    """

    # Load variables from `.env` into the process environment
    load_dotenv()

    # Try to get the API key from environment variables
    if not os.getenv("GEMINI_API_KEY"):
        raise RuntimeError(
            "`GEMINI_API_KEY` not found in environment; ensure ` .env ` exists and packages are installed")

    client = genai.Client()

    prompt = f"""
        You are a trading assistant.
        
        Here is a snapshot of a limit order book event:
        
        {snapshot_description}
        
        Based only on this information, respond with one of:
        BUY, SELL, or HOLD.
        
        Then provide a one-sentence explanation.
    """

    response = client.models.generate_content(
        model="gemini-3-flash-preview",
        contents=prompt
    )

    return response.text