import math
from typing import TypedDict, List
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

# ==========================================
# 1. State Design (Mandatory First Step)
# ==========================================
class CapstoneState(TypedDict):
    question: str
    messages: List[dict]
    route: str
    retrieved: str
    sources: List[str]
    tool_result: str
    answer: str
    faithfulness: float
    eval_retries: int
    calculation_performed: bool # Domain-specific field

# ==========================================
# 2. Agent Builder Function
# ==========================================
def create_physics_agent(llm, collection, embedder):
    """
    Builds and compiles the LangGraph agent for the Physics Study Buddy.
    Requires the initialized LLM, ChromaDB collection, and embedder.
    """
    FAITHFULNESS_THRESHOLD = 0.7
    MAX_EVAL_RETRIES = 2

    # --- Node 1: Memory ---
    def memory_node(state: CapstoneState) -> dict:
        msgs = state.get("messages", [])
        msgs = msgs + [{"role": "user", "content": state["question"]}]
        if len(msgs) > 6:
            msgs = msgs[-6:]
        return {"messages": msgs}

    # --- Node 2: Router ---
    def router_node(state: CapstoneState) -> dict:
        question = state["question"]
        messages = state.get("messages", [])
        recent = "; ".join(f"{m['role']}: {m['content'][:60]}" for m in messages[-3:-1]) or "none"

        prompt = f"""You are a routing assistant for a B.Tech Physics Study Buddy.

        Available options:
        - retrieve: search the knowledge base for physics concepts, laws, and definitions.
        - memory_only: answer from conversation history (e.g. 'what did you just say?').
        - tool: use the calculator tool ONLY when the user explicitly asks to calculate or solve a math equation involving numbers (e.g. 'calculate 5 * 10').

        Recent conversation: {recent}
        Current question: {question}

        Reply with ONLY one word: retrieve / memory_only / tool"""

        response = llm.invoke(prompt)
        decision = response.content.strip().lower()

        if "memory" in decision: decision = "memory_only"
        elif "tool" in decision: decision = "tool"
        else: decision = "retrieve"

        return {"route": decision}

    # --- Node 3: Retrieval ---
    def retrieval_node(state: CapstoneState) -> dict:
        q_emb = embedder.encode([state["question"]]).tolist()
        results = collection.query(query_embeddings=q_emb, n_results=3)
        chunks = results["documents"][0]
        topics = [m["topic"] for m in results["metadatas"][0]]
        context = "\n\n---\n\n".join(f"[{topics[i]}]\n{chunks[i]}" for i in range(len(chunks)))
        return {"retrieved": context, "sources": topics}

    def skip_retrieval_node(state: CapstoneState) -> dict:
        return {"retrieved": "", "sources": []}

    # --- Node 4: Tool (Calculator) ---
    def tool_node(state: CapstoneState) -> dict:
        question = state["question"]
        try:
            # Ask LLM to extract just the math equation
            extract_prompt = f"Extract ONLY the mathematical expression from this text, nothing else. Text: {question}"
            equation = llm.invoke(extract_prompt).content.strip()
            
            # Safely evaluate it
            allowed_names = {"__builtins__": None, "math": math}
            result = eval(equation, allowed_names, {})
            tool_result = f"The calculation result of {equation} is {result}."
        except Exception as e:
            tool_result = "Calculator tool error: Could not process the equation. Please provide clear numbers and operators (+, -, *, /)."

        return {"tool_result": tool_result, "calculation_performed": True}

    # --- Node 5: Answer ---
    def answer_node(state: CapstoneState) -> dict:
        question = state["question"]
        retrieved = state.get("retrieved", "")
        tool_result = state.get("tool_result", "")
        messages = state.get("messages", [])
        eval_retries = state.get("eval_retries", 0)

        context_parts = []
        if retrieved: context_parts.append(f"KNOWLEDGE BASE:\n{retrieved}")
        if tool_result: context_parts.append(f"TOOL RESULT:\n{tool_result}")
        context = "\n\n".join(context_parts)

        if context:
            system_content = f"""You are a Study Buddy for B.Tech Physics students.
            Answer using ONLY the information provided in the context below.
            Do not invent or hallucinate formulas that are not explicitly stated in the context.
            If the answer is not in the context, say: I don't have that information in my syllabus knowledge base.

            {context}"""
        else:
            system_content = "You are a helpful assistant. Answer based on the conversation history."

        if eval_retries > 0:
            system_content += "\n\nIMPORTANT: Your previous answer failed quality checks. Answer using ONLY information explicitly stated in the context above."

        lc_msgs = [SystemMessage(content=system_content)]
        for msg in messages[:-1]:
            lc_msgs.append(HumanMessage(content=msg["content"]) if msg["role"] == "user" else AIMessage(content=msg["content"]))
        lc_msgs.append(HumanMessage(content=question))

        response = llm.invoke(lc_msgs)
        return {"answer": response.content}

    # --- Node 6: Eval ---
    def eval_node(state: CapstoneState) -> dict:
        answer = state.get("answer", "")
        context = state.get("retrieved", "")[:500]
        retries = state.get("eval_retries", 0)

        if not context:
            return {"faithfulness": 1.0, "eval_retries": retries + 1}

        prompt = f"""Rate faithfulness: does this answer use ONLY information from the context?
        Reply with ONLY a number between 0.0 and 1.0.
        1.0 = fully faithful. 0.5 = some hallucination. 0.0 = mostly hallucinated.

        Context: {context}
        Answer: {answer[:300]}"""

        result = llm.invoke(prompt).content.strip()
        try:
            score = float(result.split()[0].replace(",", "."))
            score = max(0.0, min(1.0, score))
        except:
            score = 0.5
        return {"faithfulness": score, "eval_retries": retries + 1}

    # --- Node 7: Save ---
    def save_node(state: CapstoneState) -> dict:
        messages = state.get("messages", [])
        messages = messages + [{"role": "assistant", "content": state["answer"]}]
        return {"messages": messages}

    # --- Routing Edges ---
    def route_decision(state: CapstoneState) -> str:
        route = state.get("route", "retrieve")
        if route == "tool": return "tool"
        if route == "memory_only": return "skip"
        return "retrieve"

    def eval_decision(state: CapstoneState) -> str:
        score = state.get("faithfulness", 1.0)
        retries = state.get("eval_retries", 0)
        if score >= FAITHFULNESS_THRESHOLD or retries >= MAX_EVAL_RETRIES:
            return "save"
        return "answer"

    # --- Graph Assembly ---
    graph = StateGraph(CapstoneState)
    graph.add_node("memory", memory_node)
    graph.add_node("router", router_node)
    graph.add_node("retrieve", retrieval_node)
    graph.add_node("skip", skip_retrieval_node)
    graph.add_node("tool", tool_node)
    graph.add_node("answer", answer_node)
    graph.add_node("eval", eval_node)
    graph.add_node("save", save_node)

    graph.set_entry_point("memory")
    graph.add_edge("memory", "router")
    graph.add_conditional_edges("router", route_decision, {"retrieve": "retrieve", "skip": "skip", "tool": "tool"})
    graph.add_edge("retrieve", "answer")
    graph.add_edge("skip", "answer")
    graph.add_edge("tool", "answer")
    graph.add_edge("answer", "eval")
    graph.add_conditional_edges("eval", eval_decision, {"answer": "answer", "save": "save"})
    graph.add_edge("save", END)

    app = graph.compile(checkpointer=MemorySaver())
    return app
    