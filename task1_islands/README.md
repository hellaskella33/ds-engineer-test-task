# Counting islands

Counts the islands on an M x N map, where `1` is land and `0` is ocean.

Land cells belong to the same island only if they touch up, down, left or right.
Cells that touch only at a corner are separate islands. That is why the second
test case gives 3, not 1.

## How it works

I go through the map cell by cell. When I find land, I count a new island and
then "sink" it: a BFS turns all of its cells into water, so the island is not
counted again.

Every cell is visited a fixed number of times, so the time is O(M * N). That is
the best you can do, because every cell has to be read at least once. I use BFS
with a queue instead of recursion, because recursion hits Python's recursion
limit on big islands.

## Run

Python 3.9+, no extra packages.

```bash
python islands.py < input.txt
```

Input:

```
M N
<M rows of N numbers, each 0 or 1>
```

Example:

```bash
$ printf "3 4\n0 0 0 1\n0 0 1 0\n0 1 0 0\n" | python islands.py
3
```

## Tests

```bash
pip install -r requirements.txt
pytest
```

The tests include the three cases from the task (answers 2, 3 and 2) plus some
edge cases: all water, all land, a checkerboard, one very big island, and bad
input.
