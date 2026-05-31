from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Rutas de datos
    data_raw: Path = ROOT / "data" / "raw"
    data_interim: Path = ROOT / "data" / "interim"
    data_processed: Path = ROOT / "data" / "processed"
    figures_dir: Path = ROOT / "docs" / "figuras"

    # MLflow
    mlflow_tracking_uri: str = "http://localhost:5001"
    mlflow_experiment: str = "demanda-yakima"

    # Conexión SQL Server (solo para extract)
    mssql_host: str = "localhost"
    mssql_port: int = 1433
    mssql_user: str = "sa"
    mssql_password: str = ""
    mssql_db: str = "MonetaServer"

    # Reglas de negocio (revisables tras el gate de schema)
    min_weeks_history: int = 8
    min_avg_weekly_sales: float = 3.0
    test_weeks: int = 8

    # Reproducibilidad
    random_seed: int = 42

    def ensure_dirs(self) -> None:
        for d in (self.data_raw, self.data_interim, self.data_processed, self.figures_dir):
            d.mkdir(parents=True, exist_ok=True)


settings = Settings()
