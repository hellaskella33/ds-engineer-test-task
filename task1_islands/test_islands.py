import io

import pytest

from islands import count_islands, main, parse_input


# The three examples from the task description.
def test_example_1():
    text = """3 3
0 1 0
0 0 0
0 1 1"""
    assert count_islands(parse_input(text)) == 2


def test_example_2_diagonal_cells_are_separate_islands():
    text = """3 4
0 0 0 1
0 0 1 0
0 1 0 0"""
    assert count_islands(parse_input(text)) == 3


def test_example_3():
    text = """3 4
0 0 0 1
0 0 1 1
0 1 0 1"""
    assert count_islands(parse_input(text)) == 2


def test_only_ocean():
    assert count_islands([[0, 0], [0, 0]]) == 0


def test_only_land():
    assert count_islands([[1, 1], [1, 1]]) == 1


def test_single_row_and_single_column():
    assert count_islands([[1, 0, 1, 1, 0, 1]]) == 3
    assert count_islands([[1], [1], [0], [1]]) == 2


def test_checkerboard():
    grid = [[(r + c) % 2 for c in range(4)] for r in range(4)]
    assert count_islands(grid) == 8


def test_big_island_does_not_hit_recursion_limit():
    grid = [[1] * 1000 for _ in range(1000)]
    assert count_islands(grid) == 1


def test_input_grid_is_not_changed():
    grid = [[1, 0], [0, 1]]
    count_islands(grid)
    assert grid == [[1, 0], [0, 1]]


def test_wrong_row_length_raises():
    with pytest.raises(ValueError):
        parse_input("2 3\n0 1 0\n1 1")


def test_wrong_row_count_raises():
    with pytest.raises(ValueError):
        parse_input("3 2\n0 1\n1 1")


def test_values_other_than_0_and_1_raise():
    with pytest.raises(ValueError):
        parse_input("1 2\n0 2")


def test_bad_header_raises():
    with pytest.raises(ValueError):
        parse_input("3\n0 1 0")
    with pytest.raises(ValueError):
        parse_input("0 3\n")


def test_command_line(monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin", io.StringIO("3 3\n0 1 0\n0 0 0\n0 1 1\n"))
    main()
    assert capsys.readouterr().out.strip() == "2"


def test_command_line_bad_input_exits(monkeypatch):
    monkeypatch.setattr("sys.stdin", io.StringIO("2 2\n0 1\n"))
    with pytest.raises(SystemExit):
        main()


def test_jagged_grid_raises():
    with pytest.raises(ValueError, match="same length"):
        count_islands([[1, 1], [1]])
