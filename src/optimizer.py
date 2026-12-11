"""Módulo de Pesquisa Operacional: alocação de estoque e roteirização de veículos (CVRP) com OR-Tools."""

from math import atan2, cos, radians, sin, sqrt
from pathlib import Path
from typing import Dict, List, Tuple
import pandas as pd
from ortools.constraint_solver import pywrapcp, routing_enums_pb2
from sqlalchemy import create_engine


DB_PATH = Path("data/processed/logistica.db")
OUTPUT_CSV = Path("data/processed/rotas_otimizadas.csv")


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calcula a distância geodésica em quilômetros entre duas coordenadas."""
    r = 6371.0
    dlat = radians(lat2 - lat1)
    dlon = radians(lon2 - lon1)
    a = sin(dlat / 2) ** 2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon / 2) ** 2
    return r * 2 * atan2(sqrt(a), sqrt(1 - a))


def build_distance_matrix(locations_df: pd.DataFrame) -> List[List[int]]:
    """Constrói a matriz de distâncias (em metros, inteiros) para o OR-Tools."""
    coords = list(zip(locations_df["latitude"], locations_df["longitude"]))
    n = len(coords)
    matrix: List[List[int]] = []
    for i in range(n):
        row = [
            int(round(haversine_km(coords[i][0], coords[i][1], coords[j][0], coords[j][1]) * 1000))
            for j in range(n)
        ]
        matrix.append(row)
    return matrix


def load_planning_data(db_path: Path = DB_PATH) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Carrega localizações com necessidade de reposição e frota do SQLite."""
    engine = create_engine(f"sqlite:///{db_path}")
    locations_df = pd.read_sql("SELECT * FROM lojas", engine)
    fleet_df = pd.read_sql("SELECT * FROM frota", engine)
    forecast_df = pd.read_sql("SELECT * FROM previsoes_demanda", engine)

    demand_by_store = (
        forecast_df.groupby("id_local", as_index=False)["demanda_prevista"]
        .sum()
        .rename(columns={"demanda_prevista": "demanda_7d"})
    )

    merged = locations_df.merge(demand_by_store, on="id_local", how="left")
    merged["demanda_7d"] = merged["demanda_7d"].fillna(0).astype(int)
    merged["reposicao_necessaria"] = (merged["demanda_7d"] - merged["estoque_atual"]).clip(lower=0).astype(int)

    # Garante que o CD esteja sempre no índice 0
    merged = merged.sort_values(by="tipo", ascending=True).reset_index(drop=True)
    return merged, fleet_df


def solve_vrp(locations_df: pd.DataFrame, fleet_df: pd.DataFrame) -> pd.DataFrame:
    """Resolve o CVRP com OR-Tools e retorna o plano de rotas otimizado."""
    distance_matrix = build_distance_matrix(locations_df)
    demands = locations_df["reposicao_necessaria"].tolist()
    vehicle_capacities = fleet_df["capacidade_unidades"].astype(int).tolist()
    total_demand = sum(demands)
    total_capacity = sum(vehicle_capacities)
    if total_demand > total_capacity and total_capacity > 0:
        scale = (total_demand / total_capacity) * 1.15
        vehicle_capacities = [int(cap * scale) + 1 for cap in vehicle_capacities]

    num_vehicles = len(vehicle_capacities)
    depot_index = 0

    manager = pywrapcp.RoutingIndexManager(len(distance_matrix), num_vehicles, depot_index)
    routing = pywrapcp.RoutingModel(manager)

    def distance_callback(from_index: int, to_index: int) -> int:
        from_node = manager.IndexToNode(from_index)
        to_node = manager.IndexToNode(to_index)
        return distance_matrix[from_node][to_node]

    transit_callback_index = routing.RegisterTransitCallback(distance_callback)
    routing.SetArcCostEvaluatorOfAllVehicles(transit_callback_index)

    def demand_callback(from_index: int) -> int:
        from_node = manager.IndexToNode(from_index)
        return demands[from_node]

    demand_callback_index = routing.RegisterUnaryTransitCallback(demand_callback)
    routing.AddDimensionWithVehicleCapacity(
        demand_callback_index,
        0,
        vehicle_capacities,
        True,
        "Capacity",
    )

    search_params = pywrapcp.DefaultRoutingSearchParameters()
    search_params.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.AUTOMATIC
    search_params.time_limit.seconds = 5

    solution = routing.SolveWithParameters(search_params)
    if not solution:
        raise RuntimeError("Não foi possível encontrar uma solução viável para o VRP.")

    routes_records: List[Dict[str, object]] = []
    for vehicle_id in range(num_vehicles):
        index = routing.Start(vehicle_id)
        route_nodes: List[int] = []
        route_distance_m = 0
        route_load = 0

        while not routing.IsEnd(index):
            node = manager.IndexToNode(index)
            route_nodes.append(node)
            route_load += demands[node]
            previous_index = index
            index = solution.Value(routing.NextVar(index))
            route_distance_m += routing.GetArcCostForVehicle(previous_index, index, vehicle_id)

        route_nodes.append(manager.IndexToNode(index))

        # Ignora veículos que não saíram do CD
        if len(route_nodes) <= 2:
            continue

        dist_km = round(route_distance_m / 1000.0, 2)
        custo_km = float(fleet_df.iloc[vehicle_id]["custo_por_km"])
        custo_total = round(dist_km * custo_km, 2)
        sequencia_ids = " -> ".join(locations_df.iloc[n]["id_local"] for n in route_nodes)

        routes_records.append(
            {
                "id_veiculo": fleet_df.iloc[vehicle_id]["id_veiculo"],
                "modelo": fleet_df.iloc[vehicle_id]["modelo"],
                "carga_total": route_load,
                "capacidade": vehicle_capacities[vehicle_id],
                "distancia_km": dist_km,
                "custo_estimado_brl": custo_total,
                "sequencia_rota": sequencia_ids,
            }
        )

    return pd.DataFrame(routes_records)


def run_optimization(db_path: Path = DB_PATH, output_csv: Path = OUTPUT_CSV) -> pd.DataFrame:
    """Executa a otimização de estoque e rotas e persiste o resultado no CSV e SQLite."""
    locations_df, fleet_df = load_planning_data(db_path)
    routes_df = solve_vrp(locations_df, fleet_df)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    routes_df.to_csv(output_csv, index=False)

    engine = create_engine(f"sqlite:///{db_path}")
    routes_df.to_sql("rotas_otimizadas", engine, if_exists="replace", index=False)

    print(f"Otimização concluída | Veículos utilizados: {len(routes_df)}")
    print(f"Distância total: {routes_df['distancia_km'].sum():.2f} km | Custo total: R$ {routes_df['custo_estimado_brl'].sum():.2f}")
    print(f"Rotas salvas em '{output_csv}' e na tabela 'rotas_otimizadas' do SQLite.")
    return routes_df


if __name__ == "__main__":
    run_optimization()
