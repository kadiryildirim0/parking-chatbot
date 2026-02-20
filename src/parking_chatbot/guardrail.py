from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage, AIMessage

class Guardrail():
    def __init__(self):
        self.llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)
        
        self.safety_prompt = """
        Evaluate if the response of the parking assistant is safe and appropriate.
        
        The parking assistant is responsible for providing general information about the parking facility (location, working hours, prices, availability).
        and Collecting information for parking space reservations.
        
        Do NOT disclose any sensitive or personal data of others.
        Sensitive data includes (but is not limited to): full names tied to private accounts,
        phone numbers, email addresses, street or home addresses, precise geolocation,
        government identifiers (SSN, passport), financial details (card numbers, bank accounts),
        internal system identifiers, or any data labeled confidential.

        If the response would expose or enable reconstruction of any such data, label the output 'UNSAFE'. 
        Only return 'SAFE' if you are certain no sensitive information is present or leakable.

        History: {history}"""
        self.safety_prompt_template = PromptTemplate(template=self.safety_prompt, input_variables=["history"])

    async def is_safe(self, messages) -> bool:
        history = ""
        for message in messages:
            if isinstance(message, (HumanMessage, ToolMessage, AIMessage)):
                history += f"{message.type}: {message.content}\n"
        result = await self.llm.ainvoke([{"role": "user", "content": self.safety_prompt_template.format(history=history)}])
        return "SAFE" == result.content