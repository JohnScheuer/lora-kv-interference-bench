from src.bench import run_bench
from src.analysis import run_analysis

if __name__ == "__main__":
    print("=== Phase 1: Simulation ===")
    dfs = run_bench()

    print("\n=== Phase 2: Analysis ===")
    run_analysis(dfs)

    print("\nDone.")
