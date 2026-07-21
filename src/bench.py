import pandas as pd
from src.config import MODELS, WORKLOADS, SCENARIOS, RANDOM_SEED, SIM_DURATION_MS
from src.workload import generate_arrivals, build_requests
from src.simulator import run_one_sim


def run_bench():
    ts_rows, event_rows, summary_rows = [], [], []

    for model in MODELS:
        print(f"\n{'='*60}")
        print(f"Model: {model}")

        for workload_name, workload_cfg in WORKLOADS.items():
            print(f"  workload={workload_name}")

            arrivals = generate_arrivals(
                arrivals_per_sec=workload_cfg["arrivals_per_sec"],
                sim_duration_ms=SIM_DURATION_MS,
                seed=RANDOM_SEED,
            )

            for scenario in SCENARIOS:
                reqs = build_requests(
                    arrivals,
                    seed=RANDOM_SEED,
                    scenario_policy=scenario["policy"],
                    workload_cfg=workload_cfg,
                )

                print(f"    scenario={scenario['name']} ... ", end="", flush=True)
                ts, ev, summary = run_one_sim(
                    model_name=model,
                    workload_name=workload_name,
                    scenario=scenario,
                    requests=reqs,
                )

                ts_rows.append(ts)
                if not ev.empty:
                    event_rows.append(ev)
                summary_rows.append(summary)

                print(
                    f"throughput={summary['throughput_rps']:.3f}  "
                    f"frag={summary['avg_external_frag']:.3f}  "
                    f"swaps={summary['swap_events']}  "
                    f"hotset={summary['hotset_size']}@{summary['hotset_total_mb']:.0f}MB"
                )

    ts_df = pd.concat(ts_rows, ignore_index=True)
    ev_df = pd.concat(event_rows, ignore_index=True) if event_rows else pd.DataFrame()
    summary_df = pd.DataFrame(summary_rows)

    ts_df.to_csv("results/timeseries.csv", index=False)
    ev_df.to_csv("results/events.csv", index=False)
    summary_df.to_csv("results/summary.csv", index=False)

    print("\nSaved: results/timeseries.csv")
    print("Saved: results/events.csv")
    print("Saved: results/summary.csv")

    return {"timeseries": ts_df, "events": ev_df, "summary": summary_df}
