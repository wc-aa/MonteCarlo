# Book code: Monte Carlo simulation methods in chemistry and physics

Code annex of the book: the Toolbox and Reference Laboratory scripts of Chapters 1–15,
the modules they import, and the other scripts that the book cites.
Each folder `codigo_chapter_NN` holds the scripts of Chapter NN, their reference terminal
outputs (`*.out`), the data files that the book figures are redrawn from (`*.csv`, `*.npz`,
`*.npy`), and a `README.md` that maps every Toolbox and Reference Laboratory of the chapter
to its script and gives its approximate running time.

## Requirements

Python 3 with NumPy, SciPy, and matplotlib. A few scripts also use seaborn
(Chapter 3), tqdm (Chapter 3), and numba (Chapter 6, `s3_wolf_vs_ewald.py`). See
`requirements.txt`. The reference outputs were produced with Python 3.13, NumPy 2.5,
SciPy 1.18, and matplotlib 3.11.

## Running a script

Run each script from inside its chapter folder, because the scripts import helper modules
of the same folder (for example `mcbook_style.py`):

    cd codigo_chapter_07
    python toolbox_ideal_chains.py

The scripts that have a `.out` file use fixed seeds, so a run reproduces the numbers of that
file (see `VERIFICATION.md`); lines that report wall-clock times differ from machine to machine.

## Corrected and original versions

Some laboratory scripts were corrected after the first version. The corrections are marked
in the code with the tag `CORREGIDO`. Where the book compares a corrected script with its
earlier version, the earlier version is kept with the suffix `_original.py`.

## Verification

`VERIFICATION.md` lists every script that has a reference output, the time it took, and
whether a fresh run reproduced its reference output.
