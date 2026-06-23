from pydantic import BaseModel, Field

class MultilingualScamSchema(BaseModel):
    """
    Structured data schema for strictly enforcing scam detection analysis
    outputs from the Google Gemini API.
    """
    is_scam: bool = Field(
        description="Indicates whether the transcript contains elements of a scam, phishing, fraudulent activity, social engineering, or high-risk malicious intent."
    )
    confidence_score: int = Field(
        ge=0,
        le=100,
        description="An integer confidence score from 0 to 100 representing the certainty level of the scam detection assessment."
    )
    primary_language_detected: str = Field(
        description="The primary language detected in the transcript text (e.g. 'English', 'Spanish', 'Mandarin', 'Hindi', etc.)."
    )
    language_code_switching_detected: bool = Field(
        description="Indicates if language code-switching (rapidly switching between multiple languages or dialects) is observed in the transcript."
    )
    scam_category: str = Field(
        description="The specific category of scam if identified (e.g. 'Phishing', 'Tech Support Impersonation', 'Lottery Fraud', 'Investment Scam', 'Romantic Scam', 'None', etc.)."
    )
    detected_red_flags: list[str] = Field(
        description="A list of specific red flags, security warning indicators, suspicious urgency markers, or malicious request patterns identified in the transcript."
    )
    english_translation_summary: str = Field(
        description="A clear, concise summary of the transcript translated into English. Regardless of input language, this summary must be written in English."
    )
    recommended_action: str = Field(
        description="Recommended cybersecurity action to take (e.g. 'Block sender and report', 'Do not share sensitive details', 'Safe to proceed', etc.)."
    )

class AnalysisRequest(BaseModel):
    """
    Request body schema for the analysis endpoint.
    """
    transcript: str = Field(
        ...,
        min_length=1,
        description="The running text transcript buffer to analyze."
    )

class AnalysisResponse(BaseModel):
    """
    Response body wrapper schema for the analysis endpoint.
    """
    success: bool = Field(True, description="Indicates if the analysis request was successfully executed.")
    data: MultilingualScamSchema | None = Field(None, description="The scam analysis details. Null on failure.")
    error: str | None = Field(None, description="Error details and diagnostics in case of failures.")
