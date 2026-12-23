def get_llm_decision(prompt: ChatPromptTemplate, **kwargs) -> bool:
    """Extract and evaluate YES/NO from Gemini or Ollama responses."""

    formatted_prompt = prompt.format(**kwargs)
    response = llm.invoke(formatted_prompt)

    content = response.content

    # Gemini may return structured content blocks.
    if isinstance(content, list):
        text_parts = []

        for block in content:
            if isinstance(block, dict):
                if block.get("type") == "text":
                    text_parts.append(str(block.get("text", "")))

            elif isinstance(block, str):
                text_parts.append(block)

        decision_text = " ".join(text_parts)

    # Ollama usually returns a normal string.
    else:
        decision_text = str(content)

    decision = decision_text.strip().upper()

    # Read the first response token.
    first_line = decision.splitlines()[0].strip() if decision else ""
    first_token = (
        first_line.split()[0].strip(".,:;!?")
        if first_line
        else ""
    )

    is_yes = first_token == "YES"

    # Debug information
    print("\n========== LLM DECISION DEBUG ==========")
    print("RAW CONTENT:", repr(content))
    print("EXTRACTED TEXT:", repr(decision_text))
    print("FINAL DECISION:", is_yes)
    print("========================================\n")

    return is_yes