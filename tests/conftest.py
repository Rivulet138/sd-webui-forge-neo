import os

# Forge's production parser is intentionally strict. Pytest owns the process
# arguments during isolated extension tests, so let the test harness ignore
# unrelated pytest flags when Forge modules are imported.
os.environ.setdefault("IGNORE_CMD_ARGS_ERRORS", "1")
# Offline contract tests must not start Gradio analytics/version threads.
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
