"""Módulo responsável pela geração de dados sintéticos realistas para o sistema logístico."""

from pathlib import Path
from typing import Dict, List
import numpy as np
import pandas as pd


RAW_DATA_DIR = Path("data/raw")


def generate_locations(seed: int = 42) -> pd.DataFrame:
    """Gera o cadastro do Centro de Distribuição (CD) e 10 lojas na região de Belo Horizonte/MG.

    Args:
        seed: Semente para reprodutibilidade dos dados aleatórios.

    Returns:
        DataFrame com id_local, nome, tipo ('CD' ou 'Loja'), latitude, longitude e estoque_inicial.
    """
    np.random.seed(seed)

    locations: List[Dict[str, object]] = [
        {
            "id_local": "CD_01",
            "nome": "CD Contagem - Central",
            "tipo": "CD",
            "latitude": -19.9321,
            "longitude": -44.0539,
            "estoque_atual": 15000,
        },
        {"id_local": "LJ_01", "nome": "Loja Savassi", "tipo": "Loja", "latitude": -19.9365, "longitude": -43.9347},
        {"id_local": "LJ_02", "nome": "Loja Pampulha", "tipo": "Loja", "latitude": -19.8512, "longitude": -43.9685},
        {"id_local": "LJ_03", "nome": "Loja Barreiro", "tipo": "Loja", "latitude": -19.9742, "longitude": -44.0218},
        {"id_local": "LJ_04", "nome": "Loja Venda Nova", "tipo": "Loja", "latitude": -19.8145, "longitude": -43.9542},
        {"id_local": "LJ_05", "nome": "Loja Centro BH", "tipo": "Loja", "latitude": -19.9191, "longitude": -43.9386},
        {"id_local": "LJ_06", "nome": "Loja Betim", "tipo": "Loja", "latitude": -19.9678, "longitude": -44.1983},
        {"id_local": "LJ_07", "nome": "Loja Nova Lima", "tipo": "Loja", "latitude": -19.9856, "longitude": -43.8467},
        {"id_local": "LJ_08", "nome": "Loja Santa Luzia", "tipo": "Loja", "latitude": -19.7697, "longitude": -43.8514},
        {"id_local": "LJ_09", "nome": "Loja Ribeirão das Neves", "tipo": "Loja", "latitude": -19.7669, "longitude": -44.0869},
        {"id_local": "LJ_10", "nome": "Loja Sabará", "tipo": "Loja", "latitude": -19.8858, "longitude": -43.8069},
    ]

    for loc in locations[1:]:
        loc["estoque_atual"] = int(np.random.randint(80, 350))

    return pd.DataFrame(locations)


def generate_sales_history(
    locations_df: pd.DataFrame, days: int = 365, seed: int = 42
) -> pd.DataFrame:
    """Gera histórico diário de vendas de 1 ano para 5 SKUs por loja com sazonalidade e tendência.

    Args:
        locations_df: DataFrame de localizações contendo as lojas.
        days: Quantidade de dias de histórico a gerar.
        seed: Semente para reprodutibilidade.

    Returns:
        DataFrame com data, id_local, sku, categoria, quantidade_vendida e preco_unitario.
    """
    np.random.seed(seed)

    stores = locations_df[locations_df["tipo"] == "Loja"]["id_local"].tolist()
    skus = [
        {"sku": "SKU_01", "categoria": "Bebidas", "base_demanda": 35, "preco": 8.50},
        {"sku": "SKU_02", "categoria": "Alimentos", "base_demanda": 50, "preco": 14.90},
        {"sku": "SKU_03", "categoria": "Limpeza", "base_demanda": 22, "preco": 19.90},
        {"sku": "SKU_04", "categoria": "Higiene", "base_demanda": 28, "preco": 12.40},
        {"sku": "SKU_05", "categoria": "Padaria", "base_demanda": 40, "preco": 6.80},
    ]

    dates = pd.date_range(end=pd.Timestamp.today().normalize(), periods=days, freq="D")
    records: List[Dict[str, object]] = []

    # Fator de multiplicação por dia da semana (0=Seg ... 6=Dom): pico na sexta e sábado
    weekday_seasonality = {0: 0.85, 1: 0.90, 2: 0.95, 3: 1.00, 4: 1.20, 5: 1.35, 6: 1.10}

    for store in stores:
        store_factor = np.random.uniform(0.8, 1.3)
        for item in skus:
            trend_slope = np.random.uniform(0.0002, 0.0008)
            for day_idx, current_date in enumerate(dates):
                seasonal = weekday_seasonality[current_date.weekday()]
                trend = 1.0 + (trend_slope * day_idx)
                noise = np.random.normal(1.0, 0.12)

                qty = max(0, int(round(item["base_demanda"] * store_factor * seasonal * trend * noise)))
                records.append(
                    {
                        "data": current_date.strftime("%Y-%m-%d"),
                        "id_local": store,
                        "sku": item["sku"],
                        "categoria": item["categoria"],
                        "quantidade_vendida": qty,
                        "preco_unitario": item["preco"],
                    }
                )

    return pd.DataFrame(records)


def generate_fleet(seed: int = 42) -> pd.DataFrame:
    """Gera o cadastro da frota de caminhões com capacidades e custos por km.

    Args:
        seed: Semente para reprodutibilidade.

    Returns:
        DataFrame com id_veiculo, modelo, capacidade_unidades, custo_por_km e autonomia_km.
    """
    np.random.seed(seed)

    fleet_data = [
        {"id_veiculo": "VEI_01", "modelo": "VUC Urbano", "capacidade_unidades": 1200, "custo_por_km": 3.20, "autonomia_km": 350},
        {"id_veiculo": "VEI_02", "modelo": "VUC Urbano", "capacidade_unidades": 1200, "custo_por_km": 3.20, "autonomia_km": 350},
        {"id_veiculo": "VEI_03", "modelo": "Toco 3/4", "capacidade_unidades": 2500, "custo_por_km": 4.50, "autonomia_km": 500},
        {"id_veiculo": "VEI_04", "modelo": "Toco 3/4", "capacidade_unidades": 2500, "custo_por_km": 4.50, "autonomia_km": 500},
        {"id_veiculo": "VEI_05", "modelo": "Truck Pesado", "capacidade_unidades": 4500, "custo_por_km": 6.10, "autonomia_km": 700},
    ]

    return pd.DataFrame(fleet_data)


def run_data_generation(output_dir: Path = RAW_DATA_DIR) -> None:
    """Executa a geração completa dos dados sintéticos e salva os CSVs em data/raw/."""
    output_dir.mkdir(parents=True, exist_ok=True)

    locations_df = generate_locations()
    sales_df = generate_sales_history(locations_df)
    fleet_df = generate_fleet()

    locations_df.to_csv(output_dir / "lojas.csv", index=False)
    sales_df.to_csv(output_dir / "vendas_historicas.csv", index=False)
    fleet_df.to_csv(output_dir / "frota.csv", index=False)

    print(f"Dados gerados com sucesso em '{output_dir}':")
    print(f" - lojas.csv: {len(locations_df)} registros")
    print(f" - vendas_historicas.csv: {len(sales_df)} registros")
    print(f" - frota.csv: {len(fleet_df)} registros")


if __name__ == "__main__":
    run_data_generation()
