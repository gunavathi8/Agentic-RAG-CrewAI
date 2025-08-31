from crewai import Task
from tools import DocumentProcessorTool, WebScraperTool, VectorSearchTool

def process_document_task(config: dict) -> Task:
    if not isinstance(config, dict):
        raise ValueError(f"Expected config to be a dictionary, got {type(config).__name__}: {config}")
    return Task(
        description=config.get('description', 'Process the provided document or URL and store its content in the vector database.'),
        expected_output=config.get('expected_output', 'Confirmation that the document content has been processed and stored.')
    )

def retrieve_context_task(config: dict) -> Task:
    if not isinstance(config, dict):
        raise ValueError(f"Expected config to be a dictionary, got {type(config).__name__}: {config}")
    return Task(
        description=config.get('description', 'Retrieve relevant context from the vector database based on the user query: {user_query}'),
        expected_output=config.get('expected_output', 'Relevant document snippets retrieved from the vector database.')
    )

def generate_response_task(config: dict) -> Task:
    if not isinstance(config, dict):
        raise ValueError(f"Expected config to be a dictionary, got {type(config).__name__}: {config}")
    return Task(
        description=config.get('description', 'Generate a conversational response to the user query: {user_query}'),
        expected_output=config.get('expected_output', 'A clear and accurate response to the user query.')
    )