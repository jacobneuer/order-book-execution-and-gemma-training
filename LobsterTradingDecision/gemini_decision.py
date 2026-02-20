from google import genai
import os
from typing import Optional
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


def ask_gemini_for_trade(
    twap: float,
    side: str,
    total_shares: int,
    num_orders: Optional[int] = None,
    order_size: Optional[int] = None,
    time_window: Optional[float] = None,
):
    """
    Ask Gemini whether to EXECUTE / DELAY / CANCEL a trade given TWAP and
    order parameters. Returns a parsed JSON dict when possible, otherwise
    returns {'raw': <response_text>}.
    """

    # Ensure environment is loaded and API key exists
    load_dotenv()
    if not os.getenv("GEMINI_API_KEY"):
        raise RuntimeError("`GEMINI_API_KEY` not found in environment; ensure `.env` exists")

    client = genai.Client()

    prompt = f"""
You are a quantitative trading assistant.

TWAP (time-weighted average price): {twap:.6f}
Intended side: {side.upper()}
Total shares to execute: {total_shares}
Number of child orders: {num_orders}
Child order size: {order_size}
Time horizon (seconds): {time_window}

Based only on this information, respond with a single JSON object (no surrounding text) with the following fields:
- decision: one of "EXECUTE", "DELAY", or "CANCEL"
- action: "BUY", "SELL", or "HOLD"
- explanation: one short sentence
- order_schedule: an array of objects with fields {"order_index": int, "size": int, "delay_seconds": number}
  The sizes in order_schedule must sum to total_shares when decision == "EXECUTE".
Return valid JSON only.
"""

    response = client.models.generate_content(
        model="gemini-2.5-flash-preview",
        contents=prompt,
    )

    text = response.text.strip()
    try:
        import json

        parsed = json.loads(text)
        return parsed
    except Exception:
        # fallback: return raw text so the caller can still inspect output
        return {"raw": text}