from crewai import Crew, Process
from mem0 import Memory
import yaml
import os
from dotenv import load_dotenv
import sys
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class AgenticRAGCrew:
    def __init__(self):
        load_dotenv()
        # Use absolute path for config files
        base_dir = os.path.dirname(os.path.abspath(__file__))
        agents_yaml_path = os.path.join(base_dir, '..', 'config', 'agents.yaml')
        tasks_yaml_path = os.path.join(base_dir, '..', 'config', 'tasks.yaml')
        self.agents_config = self.load_yaml(agents_yaml_path)
        self.tasks_config = self.load_yaml(tasks_yaml_path)

        # Check if configs loaded successfully and are dictionaries
        if self.agents_config is None or not isinstance(self.agents_config, dict):
            logger.error(f"Failed to load agents.yaml or invalid format. Expected a dictionary, got {type(self.agents_config).__name__}.")
            sys.exit(1)
        if self.tasks_config is None or not isinstance(self.tasks_config, dict):
            logger.error(f"Failed to load tasks.yaml or invalid format. Expected a dictionary, got {type(self.tasks_config).__name__}.")
            sys.exit(1)
            
            
        # Initialize Mem0 with ChromaDB in-memory for conversation memory
        try:
            self.memory = Memory.from_config({
                "vector_store": {
                    "provider": "chroma",
                    "config": {
                        "collection_name": "conversation_memory"
                    }
                },
                "embedder": {
                    "provider": "openai",
                    "config": {
                        "model": "text-embedding-3-small",
                        "api_key": os.getenv("OPENAI_API_KEY")
                    }
                }
            })
        except Exception as e:
            logger.error(f"Failed to initialize Mem0: {str(e)}")
            sys.exit(1)
        
        # Create agents and tasks
        self.agents = self.create_agents()
        self.tasks = self.create_tasks()
        self.crew = Crew(
            agents=self.agents,
            tasks=self.tasks,
            process=Process.sequential,
            verbose=True
        )


    def load_yaml(self, file_path):
        try:
            print(f"Loading YAML from {os.path.abspath(file_path)}")
            with open(file_path, 'r', encoding='utf-8') as file:
                data = yaml.safe_load(file)
                return data
        except Exception as e:
            logger.error(f"Error loading YAML file {file_path}: {str(e)}")
            return None
        
    def create_agents(self):
        try:
            from agents import DocumentProcessor, Retriever, Responder
            return [
                DocumentProcessor(self.agents_config['assistant']),
                Retriever(self.agents_config['retriever']),
                Responder(self.agents_config['responder'])
            ]
        except Exception as e:
            logger.error(f"Failed to create agents: {str(e)}")
            sys.exit(1)

    
    def create_tasks(self):
        try:
            from tasks import process_document_task, retrieve_context_task, generate_response_task
            # Create tasks without agents
            tasks = [
                process_document_task(self.tasks_config['process_document']),
                retrieve_context_task(self.tasks_config['retrieve_context']),
                generate_response_task(self.tasks_config['generate_response'])
            ]
            # Assign agents to tasks
            tasks[0].agent = self.agents[0]  # DocumentProcessor for process_document_task
            tasks[1].agent = self.agents[1]  # Retriever for retrieve_context_task
            tasks[2].agent = self.agents[2]  # Responder for generate_response_task
            return tasks
        except Exception as e:
            logger.error(f"Failed to create tasks: {str(e)}")
            sys.exit(1)
    # ---------- NEW: central context builder ---------- 
    def build_context(self, user_query: str) -> str:
        # 1) conversational memory (mem0)
        mems = self.memory.search(user_query, user_id="user", limit=5)
        mem_text = "\n".join([
            m["memory"] if isinstance(m, dict) and "memory" in m else str(m)
            for m in mems
        ])

        # 2) document memory (qdrant)
        # Call the tool directly to guarantee we always combine both
        try:
            from tools import VectorSearchTool
            vs = VectorSearchTool()
            doc_ctx = (vs._run(user_query) or "").strip()
        except Exception as e:
            logger.warning(f"Failed to retrieve document context: {str(e)}")
            doc_ctx = ""

        # 3) Merge + trim
        merged = []
        if mem_text:
            merged.append("### Conversation Memory\n" + mem_text)
        if doc_ctx:
            merged.append("### Document Context\n" + doc_ctx)

        final_ctx = "\n\n".join(merged).strip()
        # Hard cap to avoid prompt bloat (rough heuristic)
        if len(final_ctx) > 8000:
            final_ctx = final_ctx[-8000:]
        return final_ctx
    
    
    def process_document(self, input_data):
        try:
            if isinstance(input_data, dict) and "description" in input_data:
                input_data = input_data["description"]

            # Prepare task text
            task = self.crew.tasks[0]
            task.description = task.description.format(input_data=input_data)

            # Kickoff with inputs to satisfy templates
            result = self.crew.kickoff(inputs={'input_data': input_data, 'user_query': ''})

            # Store a simple trace into mem0 (optional)
            self.memory.add(f"Processed document or URL: {input_data}",
                            user_id="user", metadata={"type": "document"})
            logger.info(f"Successfully processed document: {input_data}")
            return result
        except Exception as e:
            logger.error(f"Failed to process document {input_data}: {e}")
            raise

    def answer_query(self, user_query):
        try:
            context = self.build_context(user_query)

            # Update task descriptions with query + context
            self.crew.tasks[1].description = self.crew.tasks[1].description.format(
                user_query=f"{user_query}\n\n{context}"
            )
            self.crew.tasks[2].description = self.crew.tasks[2].description.format(
                user_query=f"{user_query}\n\n{context}"
            )

            result = self.crew.kickoff(inputs={'user_query': user_query, 'context': context})

            # Persist the conversation turn into mem0 AFTER we have a result
            self.memory.add(
                f"User: {user_query}\nAssistant: {result}",
                user_id="user",
                metadata={"type": "conversation"}
            )
            logger.info(f"Successfully answered query: {user_query}")
            return result
        except Exception as e:
            logger.error(f"Failed to answer query '{user_query}': {e}")
            raise
    
    