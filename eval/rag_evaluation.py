from parking_chatbot.rag import RAGChain
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from pydantic import BaseModel, Field
from typing import TypedDict, List
from parking_chatbot.setup_utils import setup_store
import asyncio

class GroundTruth(TypedDict):
    question: str
    answer: str
    relevant_docs: List[str]

class EvaluationMetrics(BaseModel):
    relevance: float = Field(description="Relevance score (0 to 1).")
    similarity: float = Field(description="Similarity score (0 to 1).")
    faithfulness: float = Field(description="Faithfulness score (0 to 1).")

ground_truth = [
    GroundTruth(
        question="What is the hourly parking rate?",
        relevant_docs=["Hourly parking rate is $5 per hour."],
        answer="The hourly parking rate is $5 per hour."
    ),
    GroundTruth(
        question="Which parking lot is open 24/7?",
        relevant_docs=["Parking Lot A has 50 spaces and is open 24/7."],
        answer="Parking Lot A is open 24/7."
    ),
    GroundTruth(
        question="Is EV charging available?",
        relevant_docs=["Electric vehicle charging is available in Parking Lot A."],
        answer="Electric vehicle charging is available in Parking Lot A."
    ),
    GroundTruth(
        question="Can I pay with cryptocurrency?",
        relevant_docs=[],
        answer="This information is not available."
    ),
    GroundTruth(
        question="Can I cancel my reservation?",
        relevant_docs=["Reservations can be canceled up to 1 hour before start time."],
        answer="Reservations can be canceled up to 1 hour before the start time."
    )
]

def precision_at_k(retrieved, relevant, k):
    if len(relevant) == 0:
        return 1.0 if len(retrieved) == 0 else 0.0
    return len(set(retrieved[:k]) & set(relevant)) / k

def recall_at_k(retrieved, relevant, k):
    if len(relevant) == 0:
        return 1.0 if len(retrieved) == 0 else 0.0
    return len(set(retrieved[:k]) & set(relevant)) / len(relevant)

EVALUATE_PROMPT = """
You are a careful, consistent evaluator.

Score each metric from 0 (poor) to 1 (excellent).
Metrics:
- relevance: Score how relevant and helpful the ANSWER is for the QUESTION.
- similarity: Compare the ANSWER to the GROUND_TRUTH (reference). Score semantic similarity and correctness with respect to the reference. 
- faithfullness: Determine if the ANSWER's claims are supported by the provided CONTEXT.

QUESTION:
{question}

ANSWER:
{answer}

GROUND_TRUTH:
{reference}

CONTEXT:
{context}
"""
prompt_template = PromptTemplate(
    template=EVALUATE_PROMPT,
    input_variables=["question", "answer", "reference", "context"]
)
llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)
K=1
store = setup_store()
rag_chain = RAGChain(store)

async def run_evaluation():
    for item in ground_truth:
        question = item["question"]
        relevant_docs = item["relevant_docs"]
        retrieved_docs = list(map(lambda d: d.page_content, rag_chain.retriever.invoke(question)))
        answer = await rag_chain.ask(question)

        p_at_k = precision_at_k(retrieved_docs, relevant_docs, K)
        r_at_k = recall_at_k(retrieved_docs, relevant_docs, K)
    
        context = "\n".join(retrieved_docs)
        reference = item["answer"]
    
        evaluation = llm.with_structured_output(EvaluationMetrics).invoke(prompt_template.format(
            question=question,
            answer=answer,
            reference=reference,
            context=context
        ))
        print(f"{question}\t{answer}\t{context}\t{reference}\t{evaluation.relevance}\t{evaluation.similarity}\t{evaluation.faithfulness}\t{p_at_k}\t{r_at_k}")

asyncio.run(run_evaluation())
    