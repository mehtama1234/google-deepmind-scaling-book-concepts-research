# North-Star Product Bets — `google-deepmind-scaling-book-concepts-research`

Product bets (`north_star_bet.v1`) anchored in verified findings, first-principles MML briefs, and explicit kill criteria.

| ID | Bet Family | Product | Stage | Limit | Supporting Findings | Kill Criteria |
|---|---|---|---|---|---|---|
| `bet:distributed-parallelism-roofline-planner` | `bet_c_signal_desk_saas` | `Verify + Build` | `C_commercial_saas` | `waiting_or_movement` | `finding:f01-google-primary-limit` | Kill if roofline sharding predictions miss measured MFU regime transitions by > 15% on public cluster traces within 6 months. |
