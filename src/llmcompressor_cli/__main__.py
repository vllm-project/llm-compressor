# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""``python -m llmcompressor_cli`` -- the same entry point as the console script.

Kept so the CLI is reachable where the console script is not on ``PATH`` -- a
source checkout run in place, or a virtual environment that is not activated
-- and so the test suite can invoke it as a subprocess without depending on
the install step.
"""

import sys

from .main import main

if __name__ == "__main__":
    sys.exit(main())
