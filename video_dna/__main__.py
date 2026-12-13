"""Allow `python -m video_dna` invocation."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
