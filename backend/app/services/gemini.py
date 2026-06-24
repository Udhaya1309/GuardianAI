import asyncio
import logging
import json
from google import genai
from google.genai import types
from google.genai import errors
from pydantic import ValidationError

from app.config import settings
from app.schemas import MultilingualScamSchema

logger = logging.getLogger("guardian_ai.gemini_service")

# Lazy client initialization
_client = None
_groq_client = None

provider_status = {
    "gemini": "online" if bool(settings.gemini_api_key) else "offline",
    "groq": "online" if bool(settings.groq_api_key) else "offline"
}

def get_client() -> genai.Client:
    """
    Lazily initializes and returns the Google GenAI client using settings.
    """
    global _client
    if _client is None:
        if not settings.gemini_api_key:
            raise ValueError(
                "GEMINI_API_KEY environment variable is not set. "
                "Please configure your Gemini API Key in the environment or a .env file."
            )
        # Note: http_options configures timeout in milliseconds.
        # We also enforce it using asyncio.wait_for for strict non-blocking async control.
        _client = genai.Client(
            api_key=settings.gemini_api_key,
            http_options=types.HttpOptions(
                timeout=settings.api_timeout_seconds * 1000
            )
        )
    return _client

def get_groq_client():
    """
    Lazily initializes and returns the Groq client using settings.
    """
    global _groq_client
    if _groq_client is None:
        if not settings.groq_api_key:
            raise ValueError(
                "GROQ_API_KEY environment variable is not set. "
                "Please configure your Groq API Key in the environment or a .env file."
            )
        from groq import AsyncGroq
        _groq_client = AsyncGroq(api_key=settings.groq_api_key)
    return _groq_client

async def analyze_transcript(transcript: str, timeout: float = None) -> MultilingualScamSchema:
    """
    Passes a running text transcript buffer to the gemini-1.5-flash model
    using response_mime_type="application/json" and the enforced MultilingualScamSchema.

    Args:
        transcript: The text transcript buffer to analyze.
        timeout: Optional override for the request timeout.

    Returns:
        MultilingualScamSchema: The parsed and validated schema output.

    Raises:
        TimeoutError: If the API call times out.
        RuntimeError: If the Gemini API returns an upstream error.
        ValueError: If schema validation fails or input is invalid.
    """
    if not transcript or not transcript.strip():
        raise ValueError("The transcript buffer is empty.")

    client = None
    last_error = None
    try:
        client = get_client()
    except ValueError as e:
        last_error = e
        provider_status["gemini"] = "offline"
        logger.warning(f"Google GenAI client initialization skipped or failed: {e}")

    system_instruction = (
        "You are an elite multilingual cybersecurity firewall and data pipeline agent.\n"
        "Your task is to analyze the provided text transcript buffer to strictly detect any potential scams, "
        "fraudulent activities, social engineering, phishing, or high-risk malicious intentions.\n\n"
        "Follow these rules precisely:\n"
        "1. All descriptive and text fields in the response (including 'scam_category', "
        "'detected_red_flags', 'english_translation_summary', and 'recommended_action') MUST be written "
        "strictly in English, regardless of the language(s) used in the input transcript.\n"
        "2. Accurately set 'is_scam' to true if any indicators of fraudulent intent, deception, impersonation, "
        "or social engineering are detected. Otherwise, set it to false.\n"
        "3. Provide a 'confidence_score' between 0 and 100.\n"
        "4. Set 'language_code_switching_detected' to true if you detect language code-switching (mixing "
        "multiple languages/dialects in the conversation), otherwise set it to false.\n"
        "5. Provide list of specific red flags, translated summary, and recommended next action in English."
    )

    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=MultilingualScamSchema,
        system_instruction=system_instruction,
        temperature=0.1,  # Keep low for consistent categorization and behavior
    )

    effective_timeout = timeout if timeout is not None else settings.api_timeout_seconds

    # Candidate models to try in sequence if errors are encountered
    candidates = []
    if settings.gemini_model:
        candidates.append(settings.gemini_model)
    for model in ["gemini-2.5-flash", "gemini-2.0-flash", "gemini-3.5-flash", "gemini-flash-latest"]:
        if model not in candidates:
            candidates.append(model)

    response = None
    api_error_hit = False

    # Check for google-api-core exception library safely
    try:
        from google.api_core import exceptions as google_exceptions
    except ImportError:
        google_exceptions = None

    if client is not None:
        for model_name in candidates:
            logger.info(f"Attempting scam analysis using model: {model_name}")
            try:
                response = await asyncio.wait_for(
                    client.aio.models.generate_content(
                        model=model_name,
                        contents=transcript,
                        config=config,
                    ),
                    timeout=effective_timeout
                )
                # If successful, exit the loop
                logger.info(f"Scam analysis successful using model: {model_name}")
                provider_status["gemini"] = "online"
                break
            except errors.APIError as e:
                last_error = e
                api_error_hit = True
                provider_status["gemini"] = "offline"
                logger.warning(
                    f"Model {model_name} failed with API error: {str(e)}. "
                    "Trying next candidate in fallback chain..."
                )
                continue
            except asyncio.TimeoutError as e:
                last_error = e
                provider_status["gemini"] = "offline"
                logger.warning(
                    f"Model {model_name} timed out. "
                    "Trying next candidate in fallback chain..."
                )
                continue
            except Exception as e:
                last_error = e
                if google_exceptions and isinstance(e, google_exceptions.GoogleAPIError):
                    api_error_hit = True
                    provider_status["gemini"] = "offline"
                logger.warning(
                    f"Model {model_name} failed with unexpected error: {str(e)}. "
                    "Trying next candidate in fallback chain..."
                )
                continue

    if response is None:
        logger.warning(
            f"⚠️ Google API offline or server error encountered (Last error: {str(last_error)}). "
            "Routing to Groq backup engine..."
        )
        provider_status["gemini"] = "offline"
        try:
            groq_client = get_groq_client()
            system_prompt = (
                "You are a security firewall. Analyze the input text for phishing. "
                "You must respond ONLY with a raw JSON object matching this structure: "
                "{\n"
                "  \"is_scam\": bool,\n"
                "  \"confidence_score\": int,\n"
                "  \"primary_language_detected\": string,\n"
                "  \"language_code_switching_detected\": bool,\n"
                "  \"scam_category\": string,\n"
                "  \"detected_red_flags\": list,\n"
                "  \"english_translation_summary\": string,\n"
                "  \"recommended_action\": string\n"
                "}\n"
                "All text/descriptive fields in the output must be in English."
            )
            
            groq_response = await asyncio.wait_for(
                groq_client.chat.completions.create(
                    model="llama-3.3-70b-versatile",
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": transcript}
                    ],
                    response_format={"type": "json_object"}
                ),
                timeout=effective_timeout
            )
            
            groq_content = groq_response.choices[0].message.content
            logger.info("✅ Analysis successfully completed by Groq Backup Engine.")
            provider_status["groq"] = "online"
            
            parsed_json = json.loads(groq_content)
            return MultilingualScamSchema(**parsed_json)
            
        except Exception as groq_err:
            logger.error(
                f"❌ All AI engines exhausted (Google failed: {str(last_error)}, "
                f"Groq failed: {str(groq_err)}). Deploying emergency local mock."
            )
            provider_status["groq"] = "offline"
            
            # Local keyword-based heuristic fallback to avoid false positives on safe messages
            scam_keywords = [
                "verification code", "otp", "one-time password", "freeze", "legal action",
                "bank", "ssn", "social security", "irs", "refund", "bitcoin", "crypto",
                "renew", "geek squad", "wallet", "password", "card details", "credit card",
                "wire transfer", "gift card"
            ]
            text_lower = transcript.lower()
            has_scam_keyword = any(kw in text_lower for kw in scam_keywords)
            
            return MultilingualScamSchema(
                is_scam=has_scam_keyword,
                confidence_score=75 if has_scam_keyword else 10,
                primary_language_detected="en",
                language_code_switching_detected=False,
                scam_category="Emergency Local Intercept" if has_scam_keyword else "None",
                detected_red_flags=["All AI Providers Offline", "Local Heuristic Triggered"] if has_scam_keyword else ["All AI Providers Offline"],
                english_translation_summary="[Local Fallback] Network layer warning: System disconnected from cloud inference. " + 
                    ("Local heuristics flagged potential risk indicators." if has_scam_keyword else "No critical risk indicators matched locally."),
                recommended_action="EXERCISE CAUTION. REBOOT THE FIREWALL ENGINE." if has_scam_keyword else "Safe to proceed (AI Offline, local heuristics clean)."
            )

    try:
        # Check if SDK populated parsed model directly
        if hasattr(response, "parsed") and response.parsed is not None:
            return response.parsed

        # Fallback to manual parsing if necessary
        raw_text = response.text
        if not raw_text:
            raise ValueError("Gemini API returned an empty response text.")

        # Clean potential markdown wrapping
        clean_text = raw_text.strip()
        if clean_text.startswith("```json"):
            clean_text = clean_text[7:]
        if clean_text.endswith("```"):
            clean_text = clean_text[:-3]
        clean_text = clean_text.strip()

        parsed_json = json.loads(clean_text)
        return MultilingualScamSchema(**parsed_json)

    except ValidationError as e:
        logger.error(f"Schema Validation Error on Gemini response: {e}")
        raise ValueError(f"The response did not match the required MultilingualScamSchema: {e}") from e

    except Exception as e:
        logger.error(f"Unexpected error parsing response: {e}")
        raise RuntimeError(f"An unexpected error occurred during scam analysis response parsing: {str(e)}") from e

