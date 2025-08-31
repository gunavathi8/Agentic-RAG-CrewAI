from crew import AgenticRAGCrew
import os
from dotenv import load_dotenv

def main():
    load_dotenv()
    crew = AgenticRAGCrew()

    input_data = input("Enter the path to a PDF file or a web URL: ").strip()

    if not (os.path.exists(input_data) or input_data.startswith('http')):
        print("Invalid input. Please provide a valid PDF path or Web URL.")
        return

    print("Processing the input...")
    result = crew.process_document(input_data)
    print(result)

    print("\nChatBot Ready! Type 'exit' to terminate the convo.\n")

    while True:
        user_query = input("You 🙍🏻‍♂️: ").strip()
        if user_query.lower() == 'exit':
            print("GoodBye!")
            break
        if not user_query:
            print("Bot 🤖: Ask me anything about your document!")
            continue
        response = crew.answer_query(user_query)
        print(f"Bot 🤖: {response}\n")

if __name__ == "__main__":
    main()