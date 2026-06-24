import os
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field

# Get absolute path to the backend/.env file relative to this file's location
current_dir = os.path.dirname(os.path.abspath(__file__))
env_file_path = os.path.join(current_dir, "..", ".env")

class Settings(BaseSettings):
    gemini_api_key: str = Field("", validation_alias="GEMINI_API_KEY")
    gemini_model: str = Field("gemini-2.5-flash", validation_alias="GEMINI_MODEL")
    deepgram_api_key: str = Field("", validation_alias="DEEPGRAM_API_KEY")
    groq_api_key: str = Field("", validation_alias="GROQ_API_KEY")
    app_env: str = Field("development", validation_alias="APP_ENV")
    api_timeout_seconds: int = Field(30, validation_alias="API_TIMEOUT_SECONDS")
    
    model_config = SettingsConfigDict(
        env_file=env_file_path,
        env_file_encoding="utf-8",
        extra="ignore"
    )

settings = Settings()
