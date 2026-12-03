import os

# Tests measure real computations: never read atlases saved by earlier runs.
os.environ["MATHILLUSTRATOR_DISK_CACHE"] = "0"
