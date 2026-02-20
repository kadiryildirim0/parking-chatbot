from langchain_openai import ChatOpenAI
from langchain_classic.chains.retrieval_qa.base import RetrievalQA

class RAGChain:
    def __init__(self, vector_store):
        self.llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)
        self.vector_store = vector_store
        self.retriever = self.vector_store.as_retriever(search_type="mmr", search_kwargs={"k": 1})
        self.chain = RetrievalQA.from_llm(llm=self.llm, retriever=self.retriever)

    async def ask(self, question):
        response = await self.chain.ainvoke(question)
        return response["result"]