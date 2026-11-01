def review_node(state):
    """Evaluate code changes using an external LLM and return review verdict."""
    try:
        # Validate LLM response format
        response = invoke_llm(state['review_prompt'])
        # Enhanced regex to handle formatting variations
        match = re.search(r'VERDICT\s*:\s*(PASS|NEEDS_CHANGES)', response, re.IGNORECASE)
        if not match:
            raise ValueError("LLM response format invalid: missing VERTIDCT field")
        verdict = match.group(1).upper()
        
        # Handle baseline status error
        if "BASELINE_STATUS_UNAVAILABLE" in response:
            raise RuntimeError("Baseline status unavailable: review cannot proceed")
        
        return {
            "review_passed": verdict == "PASS",
            "review_feedback": response,
            "review_attempts": state.get("review_attempts", 0) + 1
        }
    except Exception as e:
        logger.error(f"LLM review failed: {str(e)}")
        raise


def review_router(state):
    """Route code reviews with retry logic."""
    max_retries = state.get("max_retries", 3)
    for attempt in range(max_retries):
        try:
            return review_node(state)
        except Exception as e:
            if attempt == max_retries - 1:
                raise
            time.sleep(1)
    return {"review_passed": False, "review_feedback": "Max retries exceeded"}