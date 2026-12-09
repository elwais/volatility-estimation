"""Build the deck: postprocess saved results, then compile `presentation.typ` to PDF.

Uses the `typst` Python package (Typst's compiler on PyPI), so no separate Typst install is
needed on Windows, macOS or Linux.

Usage
=====
    uv run python src/deck.py             # figures and presentation.pdf
    uv run python src/deck.py --pdf-only  # compile only; figures already built
"""

from __future__ import annotations

import argparse
from pathlib import Path

import typst

import postprocess

ROOT = Path(__file__).resolve().parent.parent
DECK = ROOT / "presentation.typ"
PDF = ROOT / "presentation.pdf"


def compile_deck() -> Path:
    """Compile `presentation.typ` to `presentation.pdf` with the project root as the Typst root.

    Returns
    =======
    Path
        The written PDF.
    """
    _ = typst.compile(str(DECK), output=str(PDF), root=str(ROOT))
    print(f"wrote {PDF.relative_to(ROOT)}")
    return PDF


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    _ = parser.add_argument(
        "--pdf-only",
        action="store_true",
        help="skip postprocessing; compile presentation.pdf from the existing figures",
    )
    args = parser.parse_args()
    if not args.pdf_only:
        postprocess.main()
    _ = compile_deck()


if __name__ == "__main__":
    main()
