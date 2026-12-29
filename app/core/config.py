from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "Autonomous Job Hunter"
    app_mode: Literal["approval_required", "controlled_automatic"] = "approval_required"
    data_dir: Path = Field(default=Path("./data"))
    database_url: str = ""
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "qwen3:4b"
    ollama_context_length: int = 8192
    ollama_max_tokens: int = 1024
    ollama_temperature: float = 0.0
    ollama_keep_alive: str = "5m"
    ollama_request_timeout_seconds: int = Field(default=180, ge=1)
    # Retries apply only to connection failures (Ollama not up yet), never to slow inference.
    ollama_connect_retries: int = Field(default=2, ge=0, le=10)
    ollama_retry_backoff_seconds: float = Field(default=1.0, ge=0)
    # AI request queue: at most this many inferences hit the CPU at once; others wait.
    ollama_max_concurrency: int = Field(default=1, ge=1, le=8)
    ollama_queue_timeout_seconds: float = Field(default=600, ge=1)
    # Qwen3 match explanations requested per board per discovery cycle (0 disables them).
    ai_explanations_per_board: int = Field(default=3, ge=0)
    # Politeness delay before each job-board request (public APIs; avoid bursts).
    discovery_board_delay_seconds: float = Field(default=1.0, ge=0)
    min_match_score: int = Field(default=70, ge=0, le=100)
    countries: str = "Europe,Australia,Hong Kong,India"
    discovery_interval_minutes: int = Field(default=30, ge=1)
    job_discovery_max_results: int = Field(default=25, ge=1)
    log_level: str = "INFO"
    host: str = "127.0.0.1"
    api_port: int = 8000
    # How the dashboard reaches the API. Empty means http://{host}:{api_port} (native use);
    # under Docker Compose this is http://api:8000.
    api_base_url: str = ""
    dashboard_port: int = 8501
    headless: bool = True
    # --- Application automation ---
    # Sites where the agent may press Submit by itself (comma-separated host names, a
    # leading "." matches subdomains). Empty = never auto-submit anywhere: applications
    # are prepared and handed to you. robots.txt and CAPTCHAs are always respected too.
    allowed_application_domains: str = ""
    # Playwright browser: "" = bundled Chromium (Docker image); "msedge"/"chrome" = installed browser.
    browser_channel: str = ""
    browser_timeout_seconds: float = Field(default=45, ge=5)
    # Hard cap on automated submissions in any rolling 24 hours.
    max_applications_per_day: int = Field(default=10, ge=0)
    # How many new "Apply" matches the agent prepares per run when auto-apply is on.
    auto_apply_batch_size: int = Field(default=5, ge=0)
    applications_interval_minutes: int = Field(default=15, ge=1)
    # --- account connections (Naukri, LinkedIn) ---
    naukri_base_url: str = "https://www.naukri.com"
    linkedin_base_url: str = "https://www.linkedin.com"
    # The login window is shown on your desktop (Docker: via the Windows display); tests set it headless.
    connection_headless: bool = False
    connection_login_timeout_seconds: float = Field(default=600, ge=10)
    # After a CAPTCHA/OTP/confirmation pause the window stays open this long for you to finish.
    connection_manual_wait_seconds: float = Field(default=600, ge=0)
    naukri_upload_verify_seconds: float = Field(default=30, ge=1)
    # Fernet key for the saved sessions. Empty: one is generated once into DATA_DIR/secrets/session.key.
    session_encryption_key: str = ""

    @property
    def database_path(self) -> Path:
        return self.data_dir / "database" / "job_hunter.db"

    @property
    def resolved_database_url(self) -> str:
        if self.database_url:
            return self.database_url
        return f"sqlite:///{self.database_path.as_posix()}"

    @property
    def resolved_api_base_url(self) -> str:
        return (self.api_base_url or f"http://{self.host}:{self.api_port}").rstrip("/")

    @property
    def country_list(self) -> list[str]:
        return [item.strip() for item in self.countries.split(",") if item.strip()]

    def domain_allowed(self, host: str | None) -> bool:
        host = (host or "").lower().split(":")[0]
        for allowed in self.allowed_domain_list:
            if allowed.startswith("."):
                if host == allowed[1:] or host.endswith(allowed):
                    return True
            elif host == allowed:
                return True
        return False

    @property
    def allowed_domain_list(self) -> list[str]:
        return [
            item.strip().lower()
            for item in self.allowed_application_domains.split(",")
            if item.strip()
        ]


settings = Settings()

