# Forward imports from the inner meltingpot package to the outer level
from meltingpot.meltingpot import *  # Import everything from the inner package

# Optional: Add additional metadata or functionality at the top level
__all__ = ["bot", "scenario", "substrate"]  # Explicitly list exported symbols