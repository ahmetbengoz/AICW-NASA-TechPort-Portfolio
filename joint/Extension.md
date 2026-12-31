Run frontier.py for Table 3. From the joint directory, after run.py (see README.md):

    OPENBLAS_NUM_THREADS=1 python extend.py ../pabutools/tests/pabulib/All
    python compare.py ../pabutools/tests/pabulib/All

extended.csv has 50,400 policy rows. anchor=1 starts from the archived selected flags (six editions); 0 uses constructed quotas (eight). sharp=1 uses the finite-population refinement; 0 uses the basic bound. price applies to both coordination and file opening. As in results.csv the cost column precedes the workload gate; use compare.py for actual gated costs. matched.csv reports mean percentage savings and paired percentage-point gaps. places.csv gives edition results. access.csv holds lists fixed and applies the retrieval price gate. The separate fourfold price redesign is printed by compare.py. A price of 25 in read units rescales action charges of 100 when the random read price is four. Completion uses the original action charges and sequential prices; failed checks pay the retrieval premium. The two designs are retrospective, not municipal trials.
