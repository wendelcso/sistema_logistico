# 🚚 Copiloto de Planejamento Logístico e Estoque

Sistema ponta a ponta de operações logísticas que combina **Machine Learning** (previsão de demanda), **Pesquisa Operacional** (otimização de estoque e roteirização de veículos) e **IA Generativa** (assistente em linguagem natural para consultas e simulações).

---

## 🏗️ Arquitetura do Projeto

```text
sistema_logistico/
├── data/
│   ├── raw/                 # Dados sintéticos gerados (lojas, vendas, frota)
│   └── processed/           # Previsões, rotas otimizadas e banco SQLite
├── src/
│   ├── __init__.py
│   ├── data_generator.py    # Geração de dados realistas (BH/MG, 1 ano de vendas, frota)
│   ├── forecasting.py       # Previsão de demanda com LightGBM + carga no SQLite
│   ├── optimizer.py         # Otimização de reposição e CVRP com Google OR-Tools
│   └── ai_agent.py          # Agente LangChain com tools SQL e simulação de cenários
├── app.py                   # Dashboard interativo em Streamlit (KPIs, Folium, Plotly, Chat)
├── .env.example             # Template de variáveis de ambiente
├── .gitignore
└── requirements.txt
```

## 🛠️ Stack Tecnológica
- **Dados & Banco:** Python 3.10+, Pandas, NumPy, SQLite, SQLAlchemy
- **Machine Learning:** Scikit-Learn, LightGBM
- **Otimização (VRP):** Google OR-Tools
- **IA Generativa:** LangChain (Google Gemini / OpenAI via Function Calling)
- **Visualização:** Streamlit, Plotly, Folium

---

## 🚀 Como Executar Localmente

1. **Crie e ative o ambiente virtual:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Configure as variáveis de ambiente:**
   ```bash
   cp .env.example .env
   # Adicione sua GOOGLE_API_KEY ou OPENAI_API_KEY no arquivo .env
   ```

3. **Execute o pipeline de ponta a ponta:**
   ```bash
   python -m src.data_generator
   python -m src.forecasting
   python -m src.optimizer
   ```

4. **Inicie o dashboard Streamlit:**
   ```bash
   streamlit run app.py
   ```
