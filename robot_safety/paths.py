"""Where this project's files are.

The scripts sit in one folder for each job: core, evaluation, dataset, training, whitecircle and demo. They import
each other by plain name, and importing this module makes that work, because it puts each of those folders on
sys.path. So a script adds this folder to sys.path and imports `paths` before its other project imports.

ROOT is this folder. data/, results/, configs/ and the frozen test inputs are in it. find() gives the path of a
project file from its name. On Modal the files a job needs sit side by side in one folder with this module, and
find() looks there first.

Standard library only.
"""

import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
FOLDERS = ("core", "evaluation", "dataset", "training", "whitecircle", "demo")


def find(name, root=None):
    """The path of the project file `name`: in `root` (this folder by default) or in one of its folders. A name
    that is in none of them comes back as a path in `root`, so that the caller's error names it."""
    root = str(root or ROOT)
    for folder in ("",) + FOLDERS:
        path = os.path.join(root, folder, name)
        if os.path.exists(path):
            return path
    return os.path.join(root, name)


for _folder in FOLDERS:
    _path = os.path.join(ROOT, _folder)
    if os.path.isdir(_path) and _path not in sys.path:
        sys.path.insert(0, _path)
