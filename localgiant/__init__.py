"""LocalGiant: run very large open models on ordinary computers, fast and losslessly.

Reads the real GGUF layout, measures the machine, keeps the bytes every token needs
(dense weights, hot experts) in RAM/VRAM, and lets the rest stream from the SSD.
See docs/localgiant/README.md (Arabic) for the research and measurements.
"""
__version__ = "0.1.0"
