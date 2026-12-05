# Historical Storm Exploration

This stage establishes the event definitions and sample-size constraints behind the repository's deep learning investigation. It distinguishes regional storm activity from Category 4–5 intensity at a Florida landfall.

- [Storm history notebook](../Storm_history.ipynb): calendar-window filtering, tracks, counts, and trend exploration.
- [Track map](task1_map.png) and [trend figure](task1_trend.png): historical visual summaries.
- `storm_year_table.csv` and `task1_storm_list.csv`: annual counts and selected storms.
- [Independent audit](../Task2/outputs/task1_audit.json): checks of the historical cohort and approximate Florida-box landfall filter.

The narrow landfall window contains too few observed positive cases to support the intended supervised rare-event experiment. This motivates examining environmental information and, ultimately, a storm-level intensity target with independently observed outcomes. The historical counts are not labels for the MLP.

**Continue:** [environmental representation](../Task2/README.md) · [full research path](../RESEARCH_PATH.md) · [deep learning experiment](../DeepLearning/README.md).
