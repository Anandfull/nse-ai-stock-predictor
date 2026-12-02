from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parents[1]

class Settings(BaseSettings):
    database_url: str = "mysql+pymysql://root:root@127.0.0.1:3306/nse_ai_predictor"
    frontend_origins: str = "http://localhost:5173"
    model_dir: str = "models"
    data_period: str = "5y"
    min_train_rows: int = 300

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    @property
    def model_path(self) -> Path:
        path = BASE_DIR / self.model_dir
        path.mkdir(parents=True, exist_ok=True)
        return path

settings = Settings()
