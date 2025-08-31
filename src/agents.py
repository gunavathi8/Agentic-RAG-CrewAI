from crewai import Agent, LLM
from tools import DocumentProcessorTool, WebScraperTool, VectorSearchTool
from langchain_openai import ChatOpenAI


class DocumentProcessor(Agent):
    def __init__(self, config):
        super().__init__(
            role=config['role'],
            goal=config['goal'],
            backstory=config['backstory'],
            llm=ChatOpenAI(model=config['llm'], temperature=0.3),
            verbose=config['verbose'],
            tools=[DocumentProcessorTool(), WebScraperTool()]
        )


class Retriever(Agent):
    def __init__(self, config):
        super().__init__(
            role=config['role'],
            goal=config['goal'],
            backstory=config['backstory'],
            llm=ChatOpenAI(model=config['llm'], temperature=0.3),
            verbose=config['verbose'],
            tools=[VectorSearchTool()]
        )


class Responder(Agent):
    def __init__(self, config):
        super().__init__(
            role=config['role'],
            goal=config['goal'],
            backstory=config['backstory'],
            llm=ChatOpenAI(model=config['llm'], temperature=0.7),
            verbose=config['verbose'],
            memory=config.get('memory', False)
        )
