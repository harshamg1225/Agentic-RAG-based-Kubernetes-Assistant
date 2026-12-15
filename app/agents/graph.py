from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from app.agents.State import AgentState
from app.agents.nodes.palnner import planner_node
from app.agents.nodes.responder import generate_node
from app.agents.nodes.retriever import retrieve_node


# 1. Initialize the state Graph
workflow = StateGraph(AgentState)


# 2. Define the Nodes

workflow.add_node("planner", planner_node)
workflow.add_node("retriever", retrieve_node)
workflow.add_node("responder", generate_node)


# 3 Define the Edgea and routing logic
def route_planner(state: AgentState):
    """
    Routes the worflow based on the panner's decision

    """
    if state["current_query"] == "CONVERSATIONAL":
        return "responder"
    return "retriever"


workflow.set_entry_point("planner")


# Conditional Edge : Planner -> Router -> (Retriever or Responder)
workflow.add_conditional_edges(
    "planner", route_planner, {"retriever": "retriever", "responder": "responder"}
)


workflow.add_edge("retriever", "responder")
workflow.add_edge("responder", END)


# ------ Memory upgrade -----
# Memoerysaver allow the agent to remember conversation based on "thread_id"
checkpointer = MemorySaver()


# 4 Compile the graph with memory
rag_agent = workflow.compile(checkpointer=checkpointer)


'''config = {"configurable": {"thread_id": "12342"}}
query = "what is vpa in kubernetees?"
initial_state = {
    "messages": [{"role": "user", "content": query}],
    "current_query": query,
    "documents": [],
    "plan": ["start"],
    "status": "Initializing Graph...",
}
result = rag_agent.invoke(initial_state, config=config)

print(result)'''