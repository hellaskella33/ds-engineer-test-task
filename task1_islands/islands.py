import sys
from collections import deque

Grid = list[list[int]]


def count_islands(grid: Grid) -> int:
    """Count groups of 1s connected up/down/left/right (diagonals don't count)."""
    if not grid or not grid[0]:
        return 0
    if any(len(row) != len(grid[0]) for row in grid):
        raise ValueError("all rows must have the same length")

    # Work on a copy so the caller's grid stays untouched.
    grid = [row[:] for row in grid]
    rows, cols = len(grid), len(grid[0])
    islands = 0

    for r in range(rows):
        for c in range(cols):
            if grid[r][c] == 1:
                islands += 1
                sink_island(grid, r, c)

    return islands


def sink_island(grid: Grid, r: int, c: int) -> None:
    """Turn the whole island containing (r, c) into water, so it's counted once.

    Uses BFS instead of recursion - a big island would blow Python's recursion limit.
    """
    rows, cols = len(grid), len(grid[0])
    grid[r][c] = 0
    queue = deque([(r, c)])

    while queue:
        r, c = queue.popleft()
        for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
            if 0 <= nr < rows and 0 <= nc < cols and grid[nr][nc] == 1:
                grid[nr][nc] = 0
                queue.append((nr, nc))


def parse_input(text: str) -> Grid:
    lines = text.split("\n")
    header = lines[0].split()
    if len(header) != 2 or not all(x.isdigit() for x in header):
        raise ValueError("first line must be 'M N'")

    m, n = int(header[0]), int(header[1])
    if m == 0 or n == 0:
        raise ValueError("M and N must be positive")

    rows = [line.split() for line in lines[1:] if line.strip()]
    if len(rows) != m:
        raise ValueError(f"expected {m} rows, got {len(rows)}")

    grid = []
    for i, row in enumerate(rows, start=1):
        if len(row) != n or any(x not in ("0", "1") for x in row):
            raise ValueError(f"row {i} must have exactly {n} values of 0 or 1")
        grid.append([int(x) for x in row])
    return grid


def main() -> None:
    try:
        grid = parse_input(sys.stdin.read().strip())
    except ValueError as e:
        sys.exit(f"Invalid input: {e}")
    print(count_islands(grid))


if __name__ == "__main__":
    main()
