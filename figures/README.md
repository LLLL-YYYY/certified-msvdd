# Reproduce the journal figures

From a checked-out release with Python, NumPy and Matplotlib installed, run:

    python figures/journal_figures.py

The script reads the fixed matched-panel CSV, linear-reference summary and proof-ledger summary already in this repository. It writes vector PDFs and 400-dpi PNGs beside the script. The cardinality-completion demonstration uses the explicitly defined integer-coordinate mathematical example in the script; it is not an empirical experiment. Numerical plots include all specified primary cases, and assertions check counts and reported mean gaps. No raw data acquisition or licensed solver is required to reproduce these plots.
