from typing import NamedTuple


class ColourRange(NamedTuple):
    lower: tuple[int, int, int]
    upper: tuple[int, int, int]


BLUE = ColourRange(lower=(100, 150, 0), upper=(140, 255, 255))
YELLOW = ColourRange(lower=(20, 100, 100), upper=(30, 255, 255))
RED = ColourRange(lower=(168, 131, 200), upper=(188, 151, 24))
BLACK = ColourRange(lower=(0, 0, 0), upper=(180, 255, 30))
WHITE = ColourRange(lower=(0, 0, 200), upper=(180, 255, 255))
GREEN = ColourRange(lower=(89, 255, 255), upper=(36, 50, 70))
PURPLE = ColourRange(lower=(158, 255, 255), upper=(129, 50, 70))
ORANGE = ColourRange(lower=(24, 255, 255), upper=(10, 50, 70))
