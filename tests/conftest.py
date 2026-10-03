# -*- coding: utf-8 -*-
import os

# Tests share session ids ("default", fixed headers): restoring one test's
# snapshot from disk in another would leak state. Tests that cover
# persistence switch it on with a temporary directory.
os.environ.setdefault("SESSION_PERSIST", "0")
