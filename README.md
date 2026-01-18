# AI-real-estate-agent

An intelligent decision-support system for real estate assets, built with **LangGraph**, **OpenAI**, and **Streamlit**.

## 🚀 Overview
This agent analyzes real estate data from Parquet files to provide financial insights, performance metrics (P&L), and investment recommendations.

## 🤖 Architecture (Multi-Agent System)
The solution uses a directed graph (LangGraph) to manage state and logic:
1. **Router Agent**: Uses GPT-4o-mini to classify user intent and extract property names/entities.
2. **Data Processor**: A Python agent that filters and calculates metrics from the `.parquet` database using Pandas.
3. **Responder Agent**: A specialized LLM agent that synthesizes data into a professional Hebrew/English response.

## 🛠️ Setup & Installation
1. Clone the repo: `git clone https://github.com/YOUR_USER/Real-Estate-AI-Agent.git`
2. Install dependencies: `pip install -r requirements.txt`
3. Set your OpenAI API Key in `app.py`.
4. Run the app: `streamlit run app.py`

## 📊 Sample Queries
- "What is my total profit for 2024?"
- "Compare Building 180 and Building 120."
- "Which properties are most recommended for purchase?"
