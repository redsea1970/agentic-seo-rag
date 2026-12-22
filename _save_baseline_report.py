import contextlib
import runpy

with open("baseline_retrieval_results.txt", "w", encoding="utf-8") as report:
    with contextlib.redirect_stdout(report):
        runpy.run_path("_evaluate_retrieval_baseline.py")
