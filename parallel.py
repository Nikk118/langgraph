from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from langgraph.graph import StateGraph, START, END
from dotenv import load_dotenv
from typing import TypedDict, Annotated
from pydantic import BaseModel, Field
from langchain_core.output_parsers import PydanticOutputParser
import operator
import os 
load_dotenv()

os.environ["LANGCHAIN_PROJECT"]="langgraph"

llm=HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct"
)

model=ChatHuggingFace(llm=llm)
class EvaluationSchema(BaseModel):
    feedback: str = Field(description="detailed feedback for the essay")
    score: int = Field(description="score out of 10")

parser = PydanticOutputParser(pydantic_object=EvaluationSchema)
prompt = PromptTemplate(
    template="""
You are an evaluator.

Evaluate the language quality of this essay and assign a score out of 10.
{user_input}

Strictly return ONLY valid JSON. No extra text.

{format_instructions}
""",
    input_variables=["user_input"],
    partial_variables={"format_instructions": parser.get_format_instructions()},
)

class UPSCState(TypedDict):
    essay: str
    language_feedback: str
    analysis_feedback: str
    clarity_feedback: str
    overall_feedback: str
    score: Annotated[list[int], operator.add]
    avg_score: float

def evaluate_language(state: UPSCState) -> UPSCState:
    prompt = PromptTemplate(
        template="""
You are an evaluator.

Evaluate the language quality of this essay and assign a score out of 10.
{user_input}

Strictly return ONLY valid JSON. No extra text.

{format_instructions}
""",
        input_variables=["user_input"],
        partial_variables={"format_instructions": parser.get_format_instructions()},
    )

    chain = prompt | model | parser
    result = chain.invoke({"user_input": state["essay"]})
    return {"language_feedback": result.feedback, "score": [result.score]}

def evaluate_analysis(state: UPSCState) -> UPSCState:
    prompt = PromptTemplate(
        template="""
You are an evaluator.

Evaluate the analysis quality of this essay and assign a score out of 10.
{user_input}

Strictly return ONLY valid JSON. No extra text.

{format_instructions}
""",
        input_variables=["user_input"],
        partial_variables={"format_instructions": parser.get_format_instructions()},
    )

    chain = prompt | model | parser
    result = chain.invoke({"user_input": state["essay"]})
    return {"analysis_feedback": result.feedback, "score": [result.score]}

def evaluate_clarity(state: UPSCState) -> UPSCState:
    prompt = PromptTemplate(
        template="""
You are an evaluator.

Evaluate the clarity quality of this essay and assign a score out of 10.
{user_input}

Strictly return ONLY valid JSON. No extra text.

{format_instructions}
""",
        input_variables=["user_input"],
        partial_variables={"format_instructions": parser.get_format_instructions()},
    )

    chain = prompt | model | parser
    result = chain.invoke({"user_input": state["essay"]})
    return {"clarity_feedback": result.feedback, "score": [result.score]}
def evaluate_overall(state: UPSCState) -> UPSCState:
    summary_prompt = (
        "Based on the following feedback, give a concise overall summary of the essay:\n"
        f"Language: {state['language_feedback']}\n"
        f"Analysis: {state['analysis_feedback']}\n"
        f"Clarity: {state['clarity_feedback']}\n"
    )
    overall = model.invoke(summary_prompt).content
    avg = sum(state["score"]) / len(state["score"])
    return {"overall_feedback": overall, "avg_score": avg}

graph = StateGraph(UPSCState)
graph.add_node("evaluate_language", evaluate_language)
graph.add_node("evaluate_analysis", evaluate_analysis)
graph.add_node("evaluate_clarity", evaluate_clarity)
graph.add_node("evaluate_overall", evaluate_overall)

graph.add_edge(START, "evaluate_language")
graph.add_edge(START, "evaluate_analysis")
graph.add_edge(START, "evaluate_clarity")
graph.add_edge("evaluate_language", "evaluate_overall")
graph.add_edge("evaluate_analysis", "evaluate_overall")
graph.add_edge("evaluate_clarity", "evaluate_overall")
graph.add_edge("evaluate_overall", END)

workflow=graph.compile()

initila_state={
    "essay": "The quick brown fox jumps over the lazy dog."}

result=workflow.invoke(initila_state)

print(result)