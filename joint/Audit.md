# Matched comparisons and exact screening
Use the pinned inputs and versions in README.md, from joint/:

    OPENBLAS_NUM_THREADS=1 python bridge.py ../pabutools/tests/pabulib/All
    python assess.py
    OPENBLAS_NUM_THREADS=1 python prune.py ../pabutools/tests/pabulib/All
    python boundary.py

bridge.csv: 28,800 rows. anchor=0 constructed capacity, 1 archived capacity with proportional counts, 2 archived capacity and counts with pilot membership, 3 archived membership. The same fresh permutation is used across these four designs. This numbering is specific to bridge.csv. Policy shortcut selects by the unrounded continuous lower bound before exact sizing. Policy identity copies the pilot reference if possible; otherwise it completes. Forecast, passflag and cost are pre-gate: apply assess.py for comparisons. The certificate column is the distance between best feasible planning cost and minimum relaxed cost, set to 0 when no eligible list exists. distance counts transfers to the reference.
contrasts.csv: matched mean savings in percent and gaps in points; adv and reverse give the proportions cheaper and dearer than shortcut.
screen.csv: eligible menu sizes and exact sizing requests, checked against the exhaustive planner. Calls are counts, not elapsed times. Winner -1 means completion. The script uses a small downward tolerance before rounding the lower bound.
boundary.csv: exact one-stratum binary checks. Positive shift places the population one success above the threshold.
The design is exploratory. Replays do not establish deployment, municipal costs or generalisation across cities.
