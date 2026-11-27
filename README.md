Replication package: "No Crutch in the Exam Hall? Exam Stakes, Generative AI and Unassisted Writing in Vietnam" (Hoang Dao)

DATA
- Candidate-level scores (2017-2025) are published by Vietnam's Ministry of Education and Training. They are not redistributed here; registration numbers are used only to extract the two-digit province code.
- data/cells_*.csv, data/cell_*.csv: province x track x year cells (and subgroup cells) built by code/10_cells.py. All tables and figures are produced from these files.
- data/provinces.csv, data/trends_*.json, data/provinces_trends2.csv: Google Trends province indices for "ChatGPT" and the alternative and student-oriented queries described in the paper (downloaded November 2026; Google Trends values are sampled and can vary slightly between downloads).
- data/provinces_ict.csv, data/ict2022.tsv: 2021 broadband and mobile subscriptions per 100 inhabitants from the Vietnam ICT Index 2022.

CODE (Python 3, pandas, numpy, pyfixest, scipy, matplotlib)
- 10_cells.py builds the cells from the candidate file (requires the MOET data).
- 11_analysis.py, 12_more.py: main estimates, inference, Romano-Wolf, honest bounds.
- 13_figs.py: figures. 14_ctrl.py, 15_v3.py, 15b.py, 16_ict.py, 17_trend.py, 18_more.py, 19_ladder.py: controls, codings, SDID, broadband IV, trends, leave-one-out, ladder.
- 20_trends2.py: student-oriented exposure. 21_timing.py: cohort-specific exposure. 22_placebo.py: placebo post-periods.
Run scripts from the code/ folder in numeric order (11 onwards needs only the files in data/).
- 24_calib.py: calibrated illustration of Corollary 1. 25_mobility.py: province pandemic-mobility controls (needs Google's public Community Mobility Report CSVs for Vietnam; the derived province-cohort file is data/mobility_province_cohort.csv). 26_youtube.py: YouTube-search exposure (data/trends_youtube.json).
