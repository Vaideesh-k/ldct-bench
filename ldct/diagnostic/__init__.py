"""Diagnostic: where inside CT-Mamba does a small liver tumour get lost? (branch `diagnostic`).

    cpu_scan.py   pure-PyTorch selective scan + runtime patches so CT-Mamba runs on a Mac
    trace.py      instrumented forward pass that records every stage
    patches.py    paired test patches (same noise, with / without a synthetic tumour)
    footprint.py  tumour-footprint measurements
Run: python scripts/diagnostic_run.py
"""
