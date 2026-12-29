from __future__ import print_function

import gymnasium as gym
from gymnasium import spaces

import numpy as np

from PIL import Image, ImageDraw, ImageFont

import logging
from io import StringIO
import sys

class IllegalMove(Exception):
    pass

_render_font = None

def get_render_font():
  """Return the font used for tile labels in rgb_array renders.

  Loaded once per process and shared by every env instance: render() is
  called per frame, and building the font each time is wasteful - more so
  on the fallback path, where it means raising and catching an exception
  and re-parsing the embedded default font on every frame.
  """
  global _render_font
  if _render_font is None:
    try:
      _render_font = ImageFont.truetype('Arial.ttf', 30)
    except OSError:
      _render_font = ImageFont.load_default()
  return _render_font

def stack(flat, layers=15):
  """Convert a [4, 4] board into [layers+1, 4, 4] one-hot representation.

  Layer 0 is 1 where the cell is empty (value 0).
  Layers 1..layers are 1 where the cell equals 2^1..2^layers respectively.
  Total output channels = layers + 1 = 16.
  """
  # Layer 0: empty cells
  empty_layer = (flat == 0).astype(int)[np.newaxis, :, :]

  # Layers 1..layers: one-hot for each tile value 2^1..2^layers
  representation = 2 ** (np.arange(layers, dtype=int) + 1)
  layered = np.repeat(flat[np.newaxis, :, :], layers, axis=0)
  value_layers = np.where(layered == representation[:, np.newaxis, np.newaxis], 1, 0)

  return np.concatenate([empty_layer, value_layers], axis=0)

class Game2048Env(gym.Env):
    metadata = {'render_modes': ['ansi', 'human', 'rgb_array'], 'render_fps': 4}
    _all_positions = [(r, c) for r in range(4) for c in range(4)]
    # Indices into the flattened (row-major) board, one tuple per line.
    # _columns are read top to bottom, _rows left to right.
    _columns = tuple(tuple(r * 4 + c for r in range(4)) for c in range(4))
    _rows = tuple(tuple(r * 4 + c for c in range(4)) for r in range(4))

    def __init__(self, render_mode: str | None = None, max_tile: int | None = None):
        # Definitions for game. Board must be square.
        self.size = 4
        self.w = self.size
        self.h = self.size
        self.squares = self.size * self.size

        # Maintain own idea of game score, separate from rewards
        self.score = 0

        # Members for gym implementation
        self.action_space = spaces.Discrete(4)
        # Suppose that the maximum tile is as if you have powers of 2 across the board.
        layers = self.squares  # layer 0 = empty, layers 1-15 = tile values 2^1..2^15
        self.observation_space = spaces.Box(0, 1, (layers, self.w, self.h), dtype=int)
        self.set_illegal_move_reward(0.)
        self.set_max_tile(max_tile)

        # Size of square for rendering
        self.grid_size = 70
        self.render_mode = render_mode


    def set_illegal_move_reward(self, reward):
        """Define the reward/penalty for performing an illegal move. Also need
            to update the reward range for this."""
        # Guess that the maximum reward is also 2**squares though you'll probably never get that.
        # (assume that illegal move reward is the lowest value that can be returned
        self.illegal_move_reward = reward
        self.reward_range = (self.illegal_move_reward, float(2**self.squares))

    def set_max_tile(self, max_tile):
        """Define the maximum tile that will end the game (e.g. 2048). None means no limit.
           This does not affect the state returned."""
        assert max_tile is None or isinstance(max_tile, int)
        self.max_tile = max_tile

    # Implement gym interface
    def step(self, action):
        """Perform one step of the game. This involves moving and adding a new tile."""
        logging.debug("Action {}".format(action))
        score = 0
        terminated = None
        info = {
            'illegal_move': False,
        }
        try:
            score = float(self.move(action))
            self.score += score
            assert score <= 2**(self.w*self.h)
            self.add_tile()
            terminated = self.isend()
            reward = float(score)
        except IllegalMove:
            logging.debug("Illegal move")
            info['illegal_move'] = True
            terminated = True
            reward = self.illegal_move_reward

        info['highest'] = self.highest()

        # Return observation (board state), reward, terminated, truncated and info dict
        return stack(self.Matrix), reward, terminated, False, info

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.Matrix = np.zeros((self.h, self.w), int)
        self.score = 0

        logging.debug("Adding tiles")
        self.add_tile()
        self.add_tile()

        return stack(self.Matrix), {}

    def render(self, mode=None):
        if mode is None:
            mode = self.render_mode or 'human'
        if mode == 'rgb_array':
            black = (0, 0, 0)
            grey = (128, 128, 128)
            white = (255, 255, 255)
            tile_colour_map = {
                2: (255, 0, 0),
                4: (224, 32, 0),
                8: (192, 64, 0),
                16: (160, 96, 0),
                32: (128, 128, 0),
                64: (96, 160, 0),
                128: (64, 192, 0),
                256: (32, 224, 0),
                512: (0, 255, 0),
                1024: (0, 224, 32),
                2048: (0, 192, 64),
                4096: (0, 160, 96),
                8192: (0, 128, 128),
            }
            grid_size = self.grid_size

            # Render with Pillow
            pil_board = Image.new("RGB", (grid_size * 4, grid_size * 4))
            draw = ImageDraw.Draw(pil_board)
            draw.rectangle([0, 0, 4 * grid_size, 4 * grid_size], grey)
            fnt = get_render_font()

            for y in range(4):
              for x in range(4):
                 o = self.get(y, x)
                 if o:
                     # Tiles above 8192 have no colour defined, and their labels
                     # are too wide for a tile at the current font size.
                     assert o <= 8192, 'Rendering tiles above 8192 is not supported'
                     draw.rectangle([x * grid_size, y * grid_size, (x + 1) * grid_size, (y + 1) * grid_size], tile_colour_map[o])
                     bbox = draw.textbbox((0, 0), str(o), font=fnt)
                     text_x_size = bbox[2] - bbox[0]
                     text_y_size = bbox[3] - bbox[1]
                     draw.text((x * grid_size + (grid_size - text_x_size) // 2, y * grid_size + (grid_size - text_y_size) // 2), str(o), font=fnt, fill=white)
                     assert text_x_size < grid_size
                     assert text_y_size < grid_size

            return np.asarray(pil_board)

        outfile = StringIO() if mode == 'ansi' else sys.stdout
        s = 'Score: {}\n'.format(self.score)
        s += 'Highest: {}\n'.format(self.highest())
        npa = np.array(self.Matrix)
        grid = npa.reshape((self.size, self.size))
        s += "{}\n".format(grid)
        outfile.write(s)
        return outfile

    # Implement 2048 game
    def add_tile(self):
        """Add a tile, probably a 2 but maybe a 4"""
        val = 2 if self.np_random.random() < 0.9 else 4
        positions = self._all_positions.copy()
        self.np_random.shuffle(positions)
        for r, c in positions:
            if self.Matrix[r, c] == 0:
                logging.debug("Adding %s at %s", val, (r, c))
                self.set(r, c, val)
                return
        assert False, "No empty cell found"

    def get(self, x, y):
        """Return the value of one square."""
        return self.Matrix[x, y]

    def set(self, x, y, val):
        """Set the value of one square."""
        self.Matrix[x, y] = val

    def empties(self):
        """Return a 2d numpy array with the location of empty squares."""
        return np.argwhere(self.Matrix == 0)

    def highest(self):
        """Report the highest tile on the board."""
        return np.max(self.Matrix)

    def action_mask(self):
        """Return a boolean mask of which actions would change the board.

        Index i is True if action i is legal, using the same direction
        numbering as move(): 0 up, 1 right, 2 down, 3 left. An illegal move
        ends the episode (see step), so a caller that chooses only among
        legal actions never terminates the game on a move that does nothing.

        All four entries are False exactly when the game is over.

        This answers legality only, so it does not transform the board the way
        move() does. Scanning one line (row or column), a move along it changes
        the board if and only if either

        * a tile has an empty cell ahead of it in the direction of travel, so
          it slides, or
        * two adjacent tiles hold equal values, so they merge.

        The second test only needs to look at *adjacent* cells: if no tile
        slides then the line is already packed against the far side, so
        compacting it cannot bring a new pair together. A row decides left and
        right, a column decides up and down, so one pass over the 16 cells
        settles all four directions.
        """
        board = self.Matrix.reshape(-1).tolist()
        # Directions are 0 up, 1 right, 2 down, 3 left. Travelling towards the
        # start of a column is up and towards its end is down; for a row they
        # are left and right.
        legal = [False, False, False, False]
        for lines, towards_start, towards_end in ((self._columns, 0, 2),
                                                  (self._rows, 3, 1)):
            for line in lines:
                previous = 0
                seen_empty = False
                seen_tile = False
                for i in line:
                    value = board[i]
                    if value:
                        if seen_empty:
                            # An empty cell nearer the start: this tile slides.
                            legal[towards_start] = True
                        if value == previous:
                            # Equal neighbours merge whichever way they move.
                            legal[towards_start] = legal[towards_end] = True
                        seen_tile = True
                    else:
                        if seen_tile:
                            # An empty cell past a tile: that tile slides here.
                            legal[towards_end] = True
                        seen_empty = True
                    previous = value
                if legal[towards_start] and legal[towards_end]:
                    # Nothing the remaining lines say can change the answer.
                    break
        return np.array(legal)

    def move(self, direction, trial=False):
        """Perform one move of the game. Shift things to one side then,
        combine. directions 0, 1, 2, 3 are up, right, down, left.
        Returns the score that [would have] got."""
        if not trial:
            if direction == 0:
                logging.debug("Up")
            elif direction == 1:
                logging.debug("Right")
            elif direction == 2:
                logging.debug("Down")
            elif direction == 3:
                logging.debug("Left")

        changed = False
        move_score = 0
        dir_div_two = int(direction / 2)
        dir_mod_two = int(direction % 2)
        shift_direction = dir_mod_two ^ dir_div_two # 0 for towards up left, 1 for towards bottom right

        if dir_mod_two == 0:
            # Up or down, split into columns
            for y in range(self.h):
                old = self.Matrix[:, y].tolist()
                if shift_direction:
                    old = old[::-1]
                (new, ms) = self.shift(old)
                move_score += ms
                if old != new:
                    changed = True
                    if not trial:
                        self.Matrix[:, y] = new[::-1] if shift_direction else new
        else:
            # Left or right, split into rows
            for x in range(self.w):
                old = self.Matrix[x, :].tolist()
                if shift_direction:
                    old = old[::-1]
                (new, ms) = self.shift(old)
                move_score += ms
                if old != new:
                    changed = True
                    if not trial:
                        self.Matrix[x, :] = new[::-1] if shift_direction else new
        if changed != True:
            raise IllegalMove

        return move_score

    def shift(self, row):
        """Compact and combine a row leftward in a single pass."""
        move_score = 0
        combined_row = [0] * self.size
        output_index = 0
        can_merge = False
        for val in row:
            if val == 0:
                continue
            if can_merge and combined_row[output_index - 1] == val:
                combined_row[output_index - 1] *= 2
                move_score += combined_row[output_index - 1]
                can_merge = False
            else:
                combined_row[output_index] = val
                output_index += 1
                can_merge = True
        return (combined_row, move_score)

    def isend(self):
        """Has the game ended. Game ends if there is a tile equal to the limit
           or there are no legal moves. If there are empty spaces then there
           must be legal moves."""

        if self.max_tile is not None and self.highest() == self.max_tile:
            return True

        if (self.Matrix == 0).any():
            return False

        # Not the end if we can do any move.
        return not self.action_mask().any()

    def get_board(self):
        """Retrieve the whole board, useful for testing."""
        return self.Matrix

    def set_board(self, new_board):
        """Retrieve the whole board, useful for testing."""
        self.Matrix = new_board
