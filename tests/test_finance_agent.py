
from app.agents.finance_agent import create_finance_agent


def main():
    agent = create_finance_agent()

    questions = [
        "What should individuals consider before investing?",
        "What is the current gold spot price in India per gram?",
        "Explain the difference between gold spot price and the retail price of a gold chain."
    ]

    for question in questions:
        print("\n" + "=" * 70)
        print("USER QUESTION:", question)
        print("=" * 70)

        response = agent.invoke({
            "messages": [{"role": "user", "content": question}]
        })

        # Inspect whether the agent called any tools.
        for message in response["messages"]:
            tool_calls = getattr(message, "tool_calls", [])

            for call in tool_calls:
                print("\nTOOL CALLED:", call["name"])
                print("TOOL ARGUMENTS:", call["args"])

            if message.__class__.__name__ == "ToolMessage":
                print("\nTOOL RESULT:")
                print(message.content)

        # Extract the final answer as readable text.
        final_message = response["messages"][-1]
        content = final_message.content

        if isinstance(content, list):
            answer = "\n".join(
                block["text"]
                for block in content
                if isinstance(block, dict) and block.get("type") == "text"
            )
        else:
            answer = content

        print("\nAI ADVISOR RESPONSE:")
        print(answer)


if __name__ == "__main__":
    main()
