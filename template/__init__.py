# The MIT License (MIT) — based on the opentensor bittensor-subnet-template.
# Konnex drone planner subnet, protocol drone-planner-v3.

__version__ = "3.0.0"
version_split = __version__.split(".")
__spec_version__ = (1000 * int(version_split[0])) + (10 * int(version_split[1])) + (1 * int(version_split[2]))

from . import protocol  # noqa: E402,F401
from . import base  # noqa: E402,F401
from . import validator  # noqa: E402,F401
