"""Run with: python -m forge  (from the backend/ folder).

On a GPU pod this starts the model server and the platform. On a machine
without a GPU, set FORGE_SKIP_MODEL=1 and point Model settings at another server.
"""
from .launch import main

main()
