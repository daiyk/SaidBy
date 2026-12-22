"""Entry point of the packaged app."""

import multiprocessing
import sys

if __name__ == "__main__":
    # Lets helper processes started by the libraries run inside the package.
    multiprocessing.freeze_support()

    from speech_app.__main__ import main

    sys.exit(main())
