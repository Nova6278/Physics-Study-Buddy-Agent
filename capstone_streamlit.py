import streamlit as st
import uuid
import os
import math
import chromadb
from dotenv import load_dotenv
from typing import TypedDict, List
from sentence_transformers import SentenceTransformer
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
 
load_dotenv()
 
st.set_page_config(page_title="B.Tech Physics Study Buddy", page_icon="⚛️", layout="centered")
st.title("⚛️ B.Tech Physics Study Buddy")
st.caption("Answers physics syllabus questions faithfully. No hallucinations. Powered by ChromaDB + LangGraph.")
 
DOCUMENTS = [
    {"id": "doc_001", "topic": "Ohm's Law", "text": "Ohm's Law states that the current through a conductor between two points is directly proportional to the voltage across the two points, provided temperature and other physical conditions remain constant. The mathematical formula is V = IR, where V is the voltage measured in volts (V), I is the current measured in amperes (A), and R is the resistance measured in ohms (Ω). This law was formulated by German physicist Georg Simon Ohm in 1827. A material that obeys Ohm's Law is called an ohmic conductor. Non-ohmic conductors, such as diodes and transistors, do not follow this linear relationship. Ohm's Law is fundamental in analyzing electrical circuits. Using it, you can find the voltage if current and resistance are known (V = IR), find the current if voltage and resistance are known (I = V/R), or find the resistance if voltage and current are known (R = V/I). Power dissipated in a resistor can also be derived: P = IV = I²R = V²/R."},
    {"id": "doc_002", "topic": "P-N Junction Diode", "text": "A p-n junction is formed when p-type and n-type semiconductor materials are joined together. The p-type side has an excess of holes (positive charge carriers) due to trivalent dopants, while the n-type side has an excess of electrons due to pentavalent dopants. At the junction, electrons from the n-side diffuse into the p-side and recombine with holes, creating a depletion region that is devoid of free charge carriers. This creates a built-in electric field and a contact potential barrier (approximately 0.7 V for silicon, 0.3 V for germanium). In forward bias, the external voltage reduces the barrier and allows current to flow easily. In reverse bias, the external voltage increases the barrier and only a very small leakage (reverse saturation) current flows. A p-n junction diode is the most basic semiconductor device and is the foundation of rectifiers, LEDs, solar cells, and transistors. The current-voltage relationship is described by the diode equation: I = I₀(e^(V/ηVₜ) - 1), where I₀ is the reverse saturation current, η is the ideality factor, and Vₜ is the thermal voltage (~26 mV at room temperature)."},
    {"id": "doc_003", "topic": "Kepler's Laws of Planetary Motion", "text": "Johannes Kepler described three laws governing the motion of planets around the Sun. Kepler's First Law (Law of Ellipses) states that every planet's orbit is an ellipse with the Sun at one of the two foci. This means planetary orbits are not perfect circles. Kepler's Second Law (Law of Equal Areas) states that a line segment joining a planet and the Sun sweeps out equal areas during equal intervals of time. This means a planet moves faster when it is closer to the Sun (at perihelion) and slower when it is farther (at aphelion). Kepler's Third Law (Law of Harmonics) states that the square of the orbital period T of a planet is directly proportional to the cube of the semi-major axis a of its orbit: T² ∝ a³. Mathematically, T² = (4π²/GM) × a³, where G is the gravitational constant and M is the mass of the Sun. Kepler's laws were later explained theoretically by Newton's law of universal gravitation."},
    {"id": "doc_004", "topic": "Coulomb's Law", "text": "Coulomb's Law describes the electrostatic force between two point charges. It states that the electric force between two stationary point charges is directly proportional to the product of the magnitudes of the charges and inversely proportional to the square of the distance between them. The formula is F = k × (q₁ × q₂) / r², where F is the force in newtons (N), q₁ and q₂ are the charges in coulombs (C), r is the distance between the charges in metres (m), and k is Coulomb's constant equal to 8.99 × 10⁹ N·m²/C² (also written as 1/4πε₀ where ε₀ = 8.85 × 10⁻¹² C²/N·m² is the permittivity of free space). The force is repulsive when the charges have the same sign, and attractive when the charges have opposite signs. Coulomb's Law is the electrostatic analogue of Newton's Law of Gravitation and is foundational to understanding electric fields, electric potential, and capacitance. It applies strictly to point charges in vacuum and is an inverse square law."},
    {"id": "doc_005", "topic": "Faraday's Law of Electromagnetic Induction", "text": "Faraday's Law of Electromagnetic Induction states that the induced electromotive force (EMF) in any closed circuit is equal to the negative rate of change of the magnetic flux through the circuit. Mathematically: EMF = -dΦ/dt, where Φ is the magnetic flux (Φ = B·A·cosθ, with B being the magnetic field strength in tesla, A the area of the loop in m², and θ the angle between the field and the normal to the surface). The negative sign reflects Lenz's Law, which states that the induced current always opposes the change in flux that caused it — this is a consequence of conservation of energy. Faraday's Law has two parts: first, an EMF is induced whenever the magnetic flux through a circuit changes; second, the magnitude of the EMF is proportional to the rate of that change. This principle is the operating basis for electric generators, transformers, inductors, and induction motors. In a generator, mechanical rotation of a coil in a magnetic field produces a continuously changing flux, thereby generating alternating current (AC)."},
    {"id": "doc_006", "topic": "Photoelectric Effect", "text": "The photoelectric effect is the emission of electrons from a metal surface when electromagnetic radiation of sufficient frequency shines on it. This phenomenon was explained by Albert Einstein in 1905, for which he was awarded the Nobel Prize in Physics in 1921. The key observations are: (1) electrons are only emitted if the frequency of the incident light exceeds a threshold frequency (ν₀), specific to the metal; (2) the kinetic energy of the emitted electrons increases linearly with the frequency of the light but does not depend on the light's intensity; (3) the number of emitted electrons is proportional to the intensity of light. Einstein explained this by treating light as consisting of discrete packets of energy called photons, each with energy E = hν, where h is Planck's constant (6.626 × 10⁻³⁴ J·s) and ν is the frequency. The work function (φ) is the minimum energy needed to remove an electron from the surface. The maximum kinetic energy of the emitted electron is: KE_max = hν - φ. The photoelectric effect provided direct evidence for the quantization of light and was pivotal to the development of quantum mechanics."},
    {"id": "doc_007", "topic": "Logic Gates and CMOS Technology", "text": "Logic gates are the fundamental building blocks of digital electronic circuits. They perform basic Boolean operations on binary inputs (0 or 1) and produce a single binary output. The basic gates are AND, OR, NOT, NAND, NOR, XOR, and XNOR. At a physical level, these gates are implemented using transistors acting as electronic switches. In CMOS (Complementary Metal-Oxide-Semiconductor) technology, both NMOS (n-channel) and PMOS (p-channel) MOSFETs are used in complementary pairs. In a CMOS inverter (NOT gate), when the input is HIGH (logic 1), the NMOS turns ON and PMOS turns OFF, pulling the output to LOW. When the input is LOW (logic 0), PMOS turns ON and NMOS turns OFF, pulling the output to HIGH. CMOS technology is dominant in modern digital circuits because it consumes very low static power (current only flows during switching), offers high noise margins, and is highly scalable. A NAND gate is the universal gate in CMOS — any logic function can be built from NAND gates alone. Integrated circuits implement millions of such gates on a single silicon chip."},
    {"id": "doc_008", "topic": "Capacitance and Capacitors", "text": "Capacitance is the ability of a system to store electric charge. A capacitor is a passive electronic component consisting of two conducting plates separated by an insulating material called a dielectric. The capacitance C is defined as C = Q/V, where Q is the charge stored (in coulombs) and V is the voltage across the capacitor (in volts). The unit of capacitance is the farad (F). For a parallel-plate capacitor, capacitance is given by C = ε₀εᵣ(A/d), where ε₀ = 8.85 × 10⁻¹² F/m is the permittivity of free space, εᵣ is the relative permittivity (dielectric constant) of the material, A is the area of the plates in m², and d is the separation between the plates in metres. Capacitance increases when plate area increases or separation decreases. The energy stored in a capacitor is E = ½CV². Capacitors in series: 1/C_total = 1/C₁ + 1/C₂ + ... Capacitors in parallel: C_total = C₁ + C₂ + ... Capacitors are widely used in filters, oscillators, power supplies, and timing circuits."},
    {"id": "doc_009", "topic": "Kirchhoff's Laws", "text": "Kirchhoff's Circuit Laws are two equalities that describe the conservation of current and energy in electrical circuits. Kirchhoff's Current Law (KCL) states that the total current entering a node (junction) in a circuit equals the total current leaving it. Mathematically: ΣI_in = ΣI_out. This is based on the conservation of electric charge. Kirchhoff's Voltage Law (KVL) states that the directed sum of the electrical potential differences (voltages) around any closed loop in a circuit is zero. Mathematically: ΣV = 0 around any closed loop. This is based on the conservation of energy. Together, KCL and KVL allow us to write and solve systems of equations to find unknown voltages and currents in complex circuits with multiple loops and branches. KCL is applied at each node and KVL at each mesh (loop). These laws apply to DC circuits and also to AC circuits at frequencies where the wavelength is much larger than the circuit dimensions."},
    {"id": "doc_010", "topic": "Lorentz Force", "text": "The Lorentz Force is the combined force experienced by a charged particle moving through both electric and magnetic fields. It is expressed as: F = q(E + v × B), where F is the total force in newtons, q is the charge of the particle in coulombs, E is the electric field vector in N/C, v is the velocity of the particle in m/s, and B is the magnetic field vector in tesla (T). The electric component qE acts along the direction of the electric field. The magnetic component q(v × B) acts perpendicular to both the velocity and the magnetic field, causing the particle to move in a circular or helical path. The magnetic force does no work on the particle because it is always perpendicular to the velocity. The Lorentz force is the foundation of the operation of cathode ray tubes, mass spectrometers, cyclotrons, electric motors, and Hall effect sensors. When a charged particle moves in a uniform magnetic field with velocity perpendicular to the field, it undergoes uniform circular motion with radius r = mv/(qB)."},
    {"id": "doc_011", "topic": "Newton's Laws of Motion", "text": "Newton's three laws of motion form the foundation of classical mechanics. Newton's First Law (Law of Inertia) states that a body remains at rest or in uniform motion in a straight line unless acted upon by an external unbalanced force. This property of a body to resist changes in its state of motion is called inertia. Newton's Second Law states that the rate of change of linear momentum of a body is proportional to the applied force and takes place in the direction of the force. Mathematically: F = ma, where F is the net force in newtons (N), m is the mass in kilograms (kg), and a is the acceleration in m/s². Newton's Third Law states that for every action, there is an equal and opposite reaction. When body A exerts a force on body B, then body B simultaneously exerts a force equal in magnitude but opposite in direction on body A. These laws apply to inertial frames of reference. At velocities approaching the speed of light, Newtonian mechanics must be replaced by Einstein's Special Theory of Relativity."},
    {"id": "doc_012", "topic": "Wave Optics — Interference and Diffraction", "text": "Wave optics (physical optics) treats light as a wave and explains phenomena that geometric optics cannot. Interference is the superposition of two or more coherent waves, producing regions of high intensity (constructive interference) and low intensity (destructive interference). Young's Double Slit Experiment demonstrated light's wave nature: two slits illuminated by a coherent source produce bright and dark fringes on a screen. Fringe width β = λD/d, where λ is the wavelength of light, D is the distance from slits to the screen, and d is the slit separation. Constructive interference occurs when path difference = nλ (n = 0, 1, 2, ...). Destructive interference occurs when path difference = (n + ½)λ. Diffraction is the bending of waves around obstacles or through apertures. Single-slit diffraction produces a central bright maximum flanked by weaker secondary maxima. The condition for dark fringes in single-slit diffraction is a·sinθ = nλ, where a is the slit width and θ is the diffraction angle. Both interference and diffraction confirm the wave nature of light."},
]
 
KB_TOPICS = [d["topic"] for d in DOCUMENTS]
 
@st.cache_resource
def load_agent():
    llm      = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
 
    client = chromadb.Client()
    try:
        client.delete_collection("capstone_kb")
    except:
        pass
    collection = client.create_collection("capstone_kb")
 
    texts = [d["text"] for d in DOCUMENTS]
    collection.add(
        documents=texts,
        embeddings=embedder.encode(texts).tolist(),
        ids=[d["id"] for d in DOCUMENTS],
        metadatas=[{"topic": d["topic"]} for d in DOCUMENTS]
    )
 
    class CapstoneState(TypedDict):
        question:              str
        messages:              List[dict]
        route:                 str
        retrieved:             str
        sources:               List[str]
        tool_result:           str
        answer:                str
        faithfulness:          float
        eval_retries:          int
        calculation_performed: bool
 
    FAITHFULNESS_THRESHOLD = 0.7
    MAX_EVAL_RETRIES = 2
 
    def memory_node(state):
        msgs = state.get("messages", []) + [{"role": "user", "content": state["question"]}]
        if len(msgs) > 6:
            msgs = msgs[-6:]
        return {"messages": msgs}
 
    def router_node(state):
        q      = state["question"]
        msgs   = state.get("messages", [])
        recent = "; ".join(f"{m['role']}: {m['content'][:60]}" for m in msgs[-3:-1]) or "none"
        prompt = f"""Route for B.Tech Physics Study Buddy.
options: retrieve (physics KB), memory_only (repeat/recall), tool (explicit math calculation with numbers).
recent: {recent}
question: {q}
Reply ONE word only: retrieve / memory_only / tool"""
        d = llm.invoke(prompt).content.strip().lower()
        if "memory" in d:   d = "memory_only"
        elif "tool" in d:   d = "tool"
        else:               d = "retrieve"
        return {"route": d}
 
    def retrieval_node(state):
        q_emb  = embedder.encode([state["question"]]).tolist()
        res    = collection.query(query_embeddings=q_emb, n_results=3)
        chunks = res["documents"][0]
        topics = [m["topic"] for m in res["metadatas"][0]]
        ctx    = "\n\n---\n\n".join(f"[{topics[i]}]\n{chunks[i]}" for i in range(len(chunks)))
        return {"retrieved": ctx, "sources": topics}
 
    def skip_retrieval_node(state):
        return {"retrieved": "", "sources": []}
 
    def tool_node(state):
        try:
            eq = llm.invoke(
                f"Extract ONLY the math expression, nothing else. Text: {state['question']}"
            ).content.strip().replace("```", "").strip()
            allowed = {
                "__builtins__": None, "math": math,
                "sqrt": math.sqrt, "pi": math.pi, "e": math.e,
                "sin": math.sin, "cos": math.cos, "tan": math.tan,
                "log": math.log, "log10": math.log10,
                "exp": math.exp, "abs": abs
            }
            res = eval(eq, allowed, {})
            return {"tool_result": f"The calculation result of {eq} is {res}.", "calculation_performed": True}
        except:
            return {"tool_result": "Calculator error: provide a clear math expression.", "calculation_performed": True}
 
    def answer_node(state):
        ctx_parts = []
        if state.get("retrieved"):   ctx_parts.append(f"KNOWLEDGE BASE:\n{state['retrieved']}")
        if state.get("tool_result"): ctx_parts.append(f"TOOL RESULT:\n{state['tool_result']}")
        ctx = "\n\n".join(ctx_parts)
        sys_content = (
            "You are a Study Buddy for B.Tech Physics students.\n"
            "Answer using ONLY the information provided in the context below.\n"
            "Do not hallucinate. If the answer is not in context, say: "
            "I don't have that information in my syllabus knowledge base.\n\n" + ctx
        ) if ctx else "You are a helpful Physics assistant. Answer from conversation history only."
        if state.get("eval_retries", 0) > 0:
            sys_content += "\nIMPORTANT: Use ONLY context above."
        lc_msgs = [SystemMessage(content=sys_content)]
        for m in state.get("messages", [])[:-1]:
            lc_msgs.append(HumanMessage(content=m["content"]) if m["role"] == "user"
                           else AIMessage(content=m["content"]))
        lc_msgs.append(HumanMessage(content=state["question"]))
        return {"answer": llm.invoke(lc_msgs).content}
 
    def eval_node(state):
        ctx     = state.get("retrieved", "")[:500]
        retries = state.get("eval_retries", 0)
        if not ctx:
            return {"faithfulness": 1.0, "eval_retries": retries + 1}
        try:
            s = float(llm.invoke(
                f"Rate faithfulness 0.0-1.0, reply with number only.\nContext:{ctx}\nAnswer:{state.get('answer','')[:300]}"
            ).content.strip().split()[0])
            s = max(0.0, min(1.0, s))
        except:
            s = 0.5
        return {"faithfulness": s, "eval_retries": retries + 1}
 
    def save_node(state):
        return {"messages": state.get("messages", []) + [{"role": "assistant", "content": state["answer"]}]}
 
    def route_decision(state):
        r = state.get("route", "retrieve")
        return "tool" if r == "tool" else "skip" if r == "memory_only" else "retrieve"
 
    def eval_decision(state):
        return ("save"
                if state.get("faithfulness", 1.0) >= FAITHFULNESS_THRESHOLD
                or state.get("eval_retries", 0) >= MAX_EVAL_RETRIES
                else "answer")
 
    g = StateGraph(CapstoneState)
    for name, fn in [
        ("memory",   memory_node),   ("router",  router_node),
        ("retrieve", retrieval_node), ("skip",   skip_retrieval_node),
        ("tool",     tool_node),      ("answer", answer_node),
        ("eval",     eval_node),      ("save",   save_node),
    ]:
        g.add_node(name, fn)
 
    g.set_entry_point("memory")
    g.add_edge("memory", "router")
    g.add_conditional_edges("router", route_decision,
                            {"retrieve": "retrieve", "skip": "skip", "tool": "tool"})
    for n in ["retrieve", "skip", "tool"]:
        g.add_edge(n, "answer")
    g.add_edge("answer", "eval")
    g.add_conditional_edges("eval", eval_decision, {"answer": "answer", "save": "save"})
    g.add_edge("save", END)
 
    return g.compile(checkpointer=MemorySaver()), embedder, collection
 
 
try:
    agent_app, embedder, collection = load_agent()
    st.success(f"✅ Knowledge base loaded — {collection.count()} documents")
except Exception as e:
    st.error(f"Failed to load agent: {e}")
    st.stop()
 
if "messages"  not in st.session_state: st.session_state.messages  = []
if "thread_id" not in st.session_state: st.session_state.thread_id = str(uuid.uuid4())[:8]
 
with st.sidebar:
    st.header("About")
    st.write("Answers B.Tech Physics questions faithfully from the syllabus knowledge base. Powered by ChromaDB RAG + LangGraph self-reflection.")
    st.write(f"Session ID: `{st.session_state.thread_id}`")
    st.divider()
    st.write("**Topics covered:**")
    for t in KB_TOPICS:
        st.write(f"• {t}")
    if st.button("🗑️ New conversation"):
        st.session_state.messages  = []
        st.session_state.thread_id = str(uuid.uuid4())[:8]
        st.rerun()
 
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
 
if prompt := st.chat_input("Ask a physics question..."):
    with st.chat_message("user"):
        st.write(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})
 
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            config = {"configurable": {"thread_id": st.session_state.thread_id}}
            result = agent_app.invoke({"question": prompt}, config=config)
            answer = result.get("answer", "Sorry, I could not generate an answer.")
        st.write(answer)
        faith = result.get("faithfulness", 0.0)
        if faith > 0:
            st.caption(f"Faithfulness: {faith:.2f} | Sources: {result.get('sources', [])}")
 
    st.session_state.messages.append({"role": "assistant", "content": answer})