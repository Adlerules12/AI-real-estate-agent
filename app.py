import streamlit as st
import pandas as pd
import os
from typing import TypedDict, Union
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, END


os.environ["OPENAI_API_KEY"] = ""

# --- 1. Data upload ---
@st.cache_data
def load_data():
    file_name = "cortex (2) (1) (1).parquet"
    if os.path.exists(file_name):
        return pd.read_parquet(file_name)
    return None

df = load_data()

# --- 2.  (State) ---
class AgentState(TypedDict):
    query: str
    intent: str
    target_property: str # שדה חדש לשם הנכס הספציפי
    data_results: Union[dict, float, str, list, None]
    final_answer: str

# --- 3. agents ---

def smart_router_agent(state: AgentState):
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    
    prompt = f"""
    Analyze the query: '{state['query']}'
    1. Intent: 'p_and_l', 'investment_advice', 'property_detail', or 'general'.
    2. Target Property: If the user mentions a specific building/property (e.g., 'Building 180'), extract its name. Otherwise, return 'None'.
    
    Return ONLY as: Intent | Property Name
    """
    response = llm.invoke([HumanMessage(content=prompt)]).content.strip()
    parts = response.split("|")
    intent = parts[0].strip().lower()
    prop = parts[1].strip()
    
    return {"intent": intent, "target_property": prop if prop != 'None' else None}

def data_processor_agent(state: AgentState):
    intent = state['intent']
    prop_name = state['target_property']
    if df is None: return {"data_results": "Data missing"}


    if prop_name:
        specific_data = df[df['property_name'].str.contains(prop_name, case=False, na=False)]
        if not specific_data.empty:
            return {"data_results": specific_data.to_dict(orient='records')}
        else:
            return {"data_results": f"לא מצאתי נתונים על נכס בשם {prop_name}"}

    if "investment_advice" in intent:
        top_properties = df.groupby('property_name')['profit'].sum().nlargest(3).to_dict()
        return {"data_results": top_properties}
    
    elif "p_and_l" in intent:
        total = df['profit'].sum()
        return {"data_results": total}
    
    return {"data_results": "General data context"}

def smart_responder_agent(state: AgentState):
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)
    
    prompt = f"""
    User Query: {state['query']}
    Data Context: {state['data_results']}
    Intent: {state['intent']}
    
    Based on this data, provide a professional real estate expert response in Hebrew.
    If details for a specific property were found, summarize its performance.
    """
    
    response = llm.invoke([HumanMessage(content=prompt)])
    return {"final_answer": response.content}

# --- 4. (LangGraph) ---
workflow = StateGraph(AgentState)
workflow.add_node("router", smart_router_agent)
workflow.add_node("processor", data_processor_agent)
workflow.add_node("responder", smart_responder_agent)

workflow.set_entry_point("router")
workflow.add_edge("router", "processor")
workflow.add_edge("processor", "responder")
workflow.add_edge("responder", END)
app_engine = workflow.compile()

# --- 5. Streamlit ---
st.title("🏙️ Real Estate AI Expert Assistant")
st.markdown("שאל אותי על נכסים ספציפיים (למשל: 'מה המצב של Building 180?') או בקש המלצות.")

user_query = st.text_input("הקלד את שאלתך:")

if user_query:
    with st.spinner("הסוכנים מעבדים נתונים..."):
        result = app_engine.invoke({"query": user_query, "intent": "", "target_property": "", "data_results": None, "final_answer": ""})
        st.subheader("תשובה:")
        st.info(result["final_answer"])
        
        with st.expander("לוג תהליך מחשבה (Multi-Agent Chain)"):
            st.json(result)