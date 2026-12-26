def test_project_imports():
    # Run with: python -m compileall .
    import policy_copilot.config
    import policy_copilot.ingestion
    import policy_copilot.vectorstore
    import policy_copilot.rag
    import policy_copilot.claims
