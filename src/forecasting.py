"""Pipeline de engenharia de atributos, treino e previsão de demanda com LightGBM e SQLite."""

from pathlib import Path
from typing import Dict, List, Tuple
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sqlalchemy import create_engine


RAW_DATA_DIR = Path("data/raw")
PROCESSED_DATA_DIR = Path("data/processed")
DB_PATH = PROCESSED_DATA_DIR / "logistica.db"


def load_raw_data(raw_dir: Path = RAW_DATA_DIR) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Carrega os arquivos CSV brutos de lojas, vendas e frota."""
    locations_df = pd.read_csv(raw_dir / "lojas.csv")
    sales_df = pd.read_csv(raw_dir / "vendas_historicas.csv", parse_dates=["data"])
    fleet_df = pd.read_csv(raw_dir / "frota.csv")
    return locations_df, sales_df, fleet_df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Cria features de calendário e codificação categórica para o modelo de demanda."""
    featured = df.copy()
    featured["dia_semana"] = featured["data"].dt.dayofweek
    featured["dia_mes"] = featured["data"].dt.day
    featured["mes"] = featured["data"].dt.month
    featured["fim_de_semana"] = (featured["dia_semana"] >= 4).astype(int)
    featured["dias_desde_inicio"] = (featured["data"] - featured["data"].min()).dt.days

    featured["id_local_cat"] = featured["id_local"].astype("category")
    featured["sku_cat"] = featured["sku"].astype("category")
    return featured


def train_and_evaluate(
    sales_df: pd.DataFrame, test_days: int = 30
) -> Tuple[lgb.LGBMRegressor, Dict[str, float]]:
    """Treina o LightGBM com split temporal e retorna o modelo e métricas de erro."""
    df = build_features(sales_df)
    feature_cols = [
        "dia_semana",
        "dia_mes",
        "mes",
        "fim_de_semana",
        "dias_desde_inicio",
        "id_local_cat",
        "sku_cat",
    ]
    target_col = "quantidade_vendida"

    cutoff_date = df["data"].max() - pd.Timedelta(days=test_days)
    train_df = df[df["data"] <= cutoff_date]
    test_df = df[df["data"] > cutoff_date]

    model = lgb.LGBMRegressor(
        n_estimators=200,
        learning_rate=0.05,
        num_leaves=31,
        random_state=42,
        verbose=-1,
    )
    model.fit(train_df[feature_cols], train_df[target_col])

    preds = np.clip(model.predict(test_df[feature_cols]), 0, None)
    metrics = {
        "mae": round(float(mean_absolute_error(test_df[target_col], preds)), 2),
        "rmse": round(float(root_mean_squared_error(test_df[target_col], preds)), 2),
    }
    return model, metrics


def forecast_next_days(
    model: lgb.LGBMRegressor, sales_df: pd.DataFrame, horizon_days: int = 7
) -> pd.DataFrame:
    """Gera previsões diárias de demanda para os próximos N dias por loja e SKU."""
    last_date = sales_df["data"].max()
    min_date = sales_df["data"].min()
    future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=horizon_days, freq="D")

    pairs = sales_df[["id_local", "sku", "categoria"]].drop_duplicates()
    future_rows: List[Dict[str, object]] = []

    for current_date in future_dates:
        for _, row in pairs.iterrows():
            future_rows.append(
                {
                    "data": current_date,
                    "id_local": row["id_local"],
                    "sku": row["sku"],
                    "categoria": row["categoria"],
                }
            )

    future_df = pd.DataFrame(future_rows)
    future_df["dia_semana"] = future_df["data"].dt.dayofweek
    future_df["dia_mes"] = future_df["data"].dt.day
    future_df["mes"] = future_df["data"].dt.month
    future_df["fim_de_semana"] = (future_df["dia_semana"] >= 4).astype(int)
    future_df["dias_desde_inicio"] = (future_df["data"] - min_date).dt.days

    future_df["id_local_cat"] = pd.Categorical(
        future_df["id_local"], categories=sales_df["id_local"].astype("category").cat.categories
    )
    future_df["sku_cat"] = pd.Categorical(
        future_df["sku"], categories=sales_df["sku"].astype("category").cat.categories
    )

    feature_cols = [
        "dia_semana",
        "dia_mes",
        "mes",
        "fim_de_semana",
        "dias_desde_inicio",
        "id_local_cat",
        "sku_cat",
    ]
    future_df["demanda_prevista"] = np.round(np.clip(model.predict(future_df[feature_cols]), 0, None)).astype(int)
    future_df["data"] = future_df["data"].dt.strftime("%Y-%m-%d")

    return future_df[["data", "id_local", "sku", "categoria", "demanda_prevista"]]


def save_to_sqlite(
    locations_df: pd.DataFrame,
    sales_df: pd.DataFrame,
    fleet_df: pd.DataFrame,
    forecast_df: pd.DataFrame,
    db_path: Path = DB_PATH,
) -> None:
    """Persiste os dados brutos e as previsões no banco SQLite."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(f"sqlite:///{db_path}")

    sales_to_save = sales_df.copy()
    sales_to_save["data"] = sales_to_save["data"].dt.strftime("%Y-%m-%d")

    locations_df.to_sql("lojas", engine, if_exists="replace", index=False)
    sales_to_save.to_sql("vendas_historicas", engine, if_exists="replace", index=False)
    fleet_df.to_sql("frota", engine, if_exists="replace", index=False)
    forecast_df.to_sql("previsoes_demanda", engine, if_exists="replace", index=False)


def run_forecasting_pipeline(horizon_days: int = 7) -> Dict[str, float]:
    """Executa o pipeline completo de previsão de demanda e salva os resultados."""
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    locations_df, sales_df, fleet_df = load_raw_data()

    model, metrics = train_and_evaluate(sales_df)
    forecast_df = forecast_next_days(model, sales_df, horizon_days=horizon_days)

    forecast_csv = PROCESSED_DATA_DIR / "previsoes_demanda.csv"
    forecast_df.to_csv(forecast_csv, index=False)
    save_to_sqlite(locations_df, sales_df, fleet_df, forecast_df)

    print(f"Modelo LightGBM treinado | MAE: {metrics['mae']} | RMSE: {metrics['rmse']}")
    print(f"Previsões ({len(forecast_df)} registros) salvas em '{forecast_csv}' e '{DB_PATH}'.")
    return metrics


if __name__ == "__main__":
    run_forecasting_pipeline()
