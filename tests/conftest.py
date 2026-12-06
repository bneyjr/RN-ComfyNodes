"""Pytest path setup: put the node packs and test-only helper nodes on sys.path.

Unit tests are also runnable directly (python tests/test_film_restore.py etc.).
Tests that touch the ComfyUI runtime (folder_paths / live API) expect a running
ComfyUI install - see tests/README.md.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
for rel in ("test_only", "../film_restore", "../custom_length",
            "../mm_h3_ref_socket", "../path_io"):
    sys.path.insert(0, os.path.normpath(os.path.join(HERE, rel)))
