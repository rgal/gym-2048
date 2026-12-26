#!/usr/bin/env python

from __future__ import absolute_import
import itertools
import random

import numpy as np

import env.envs.game2048_env as game2048_env
import pytest

class TestBoard():
    def test_shift(self):
        b = game2048_env.Game2048Env()
        # No combining
        assert b.shift([0, 0, 0, 0]) == ([0, 0, 0, 0], 0)
        assert b.shift([0, 2, 0, 0]) == ([2, 0, 0, 0], 0)
        assert b.shift([0, 2, 0, 4]) == ([2, 4, 0, 0], 0)
        assert b.shift([2, 4, 8, 16]) == ([2, 4, 8, 16], 0)
        # Zeros interspersed
        assert b.shift([2, 2, 8, 0]) == ([4, 8, 0, 0], 4)
        # Middle the same
        assert b.shift([4, 2, 2, 4]) == ([4, 4, 4, 0], 4)
        # Left and middle the same
        assert b.shift([2, 2, 2, 8]) == ([4, 2, 8, 0], 4)
        # Right the same
        assert b.shift([2, 8, 4, 4]) == ([2, 8, 8, 0], 8)
        # Left and right the same
        assert b.shift([2, 2, 4, 4]) == ([4, 8, 0, 0], 12)
        # Right and middle the same
        assert b.shift([2, 4, 4, 4]) == ([2, 8, 4, 0], 8)
        # All the same
        assert b.shift([4, 4, 4, 4]) == ([8, 8, 0, 0], 16)
        # Sparse input
        assert b.shift([0, 2, 2, 8]) == ([4, 8, 0, 0], 4)
        assert b.shift([2, 2, 2, 8]) == ([4, 2, 8, 0], 4)
        assert b.shift([2, 2, 4, 4]) == ([4, 8, 0, 0], 12)

    def test_move(self):
        # Test a bunch of lines all moving at once.
        b = game2048_env.Game2048Env()
        # Test shift up
        b.set_board(np.array([
            [0, 2, 0, 4],
            [2, 2, 8, 0],
            [2, 2, 2, 8],
            [2, 2, 4, 4]]))
        assert b.move(0) == 12
        assert np.array_equal(b.get_board(), np.array([
            [4, 4, 8, 4],
            [2, 4, 2, 8],
            [0, 0, 4, 4],
            [0, 0, 0, 0]]))
        # Test shift right
        b.set_board(np.array([
            [0, 2, 0, 4],
            [2, 2, 8, 0],
            [2, 2, 2, 8],
            [2, 2, 4, 4]]))
        assert b.move(1) == 20
        assert np.array_equal(b.get_board(), np.array([
            [0, 0, 2, 4],
            [0, 0, 4, 8],
            [0, 2, 4, 8],
            [0, 0, 4, 8]]))
        # Test shift down
        b.set_board(np.array([
            [0, 2, 0, 4],
            [2, 2, 8, 0],
            [2, 2, 2, 8],
            [2, 2, 4, 4]]))
        assert b.move(2) == 12
        assert np.array_equal(b.get_board(), np.array([
            [0, 0, 0, 0],
            [0, 0, 8, 4],
            [2, 4, 2, 8],
            [4, 4, 4, 4]]))
        # Test shift left
        b.set_board(np.array([
            [0, 2, 0, 4],
            [2, 2, 8, 0],
            [2, 2, 2, 8],
            [2, 2, 4, 4]]))
        assert b.move(3) == 20
        assert np.array_equal(b.get_board(), np.array([
            [2, 4, 0, 0],
            [4, 8, 0, 0],
            [4, 2, 8, 0],
            [4, 8, 0, 0]]))

        # Test that doing the same move again (without anything added) is illegal
        with pytest.raises(game2048_env.IllegalMove):
            b.move(3)

        # Test a follow on move from the first one
        assert b.move(2) == 8 # shift down
        assert np.array_equal(b.get_board(), np.array([
            [0, 4, 0, 0],
            [2, 8, 0, 0],
            [4, 2, 0, 0],
            [8, 8, 8, 0]]))

    def test_highest(self):
        b = game2048_env.Game2048Env()
        b.set_board(np.array([
            [0, 2, 0, 4],
            [2, 2, 8, 0],
            [2, 2, 2048, 8],
            [2, 2, 4, 4]]))
        assert b.highest() == 2048

    def test_isend(self):
        b = game2048_env.Game2048Env()

        # Full board with adjacent equal tiles — legal moves exist
        b.set_board(np.array([
            [2, 2, 2, 2],
            [2, 2, 2, 2],
            [2, 2, 2, 2],
            [2, 2, 2, 2]]))
        assert b.isend() == False

        # Full board with no adjacent equals — no legal moves
        b.set_board(np.array([
            [2, 4, 8, 16],
            [4, 8, 16, 2],
            [8, 16, 2, 4],
            [16, 2, 4, 8]]))
        assert b.isend() == True

        # Board with empty cells — must return False via early exit
        b.set_board(np.array([
            [2, 4, 8, 16],
            [4, 8, 16, 2],
            [8, 16, 2, 4],
            [16, 2, 4, 0]]))
        assert b.isend() == False

        # max_tile reached — must return True regardless of empty cells
        # Also verify constructor argument works the same way
        b = game2048_env.Game2048Env(max_tile=2048)
        b.set_board(np.array([
            [2048, 0, 0, 0],
            [0,    0, 0, 0],
            [0,    0, 0, 0],
            [0,    0, 0, 0]]))
        assert b.isend() == True

        # max_tile set but not yet reached — empty cells present, should be False
        b.set_board(np.array([
            [1024, 0, 0, 0],
            [0,    0, 0, 0],
            [0,    0, 0, 0],
            [0,    0, 0, 0]]))
        assert b.isend() == False

        # non-2048 max_tile (256) — ends when 256 is reached
        b = game2048_env.Game2048Env(max_tile=256)
        b.set_board(np.array([
            [256, 0, 0, 0],
            [0,   0, 0, 0],
            [0,   0, 0, 0],
            [0,   0, 0, 0]]))
        assert b.isend() == True

        # 256 max_tile not yet reached — should be False
        b.set_board(np.array([
            [128, 0, 0, 0],
            [0,   0, 0, 0],
            [0,   0, 0, 0],
            [0,   0, 0, 0]]))
        assert b.isend() == False

class TestStep():
    def test_step_returns_correct_shapes(self):
        b = game2048_env.Game2048Env()
        b.reset(seed=0)
        obs, reward, terminated, truncated, info = b.step(0)
        assert obs.shape == (16, 4, 4)
        assert isinstance(reward, float)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        assert 'illegal_move' in info
        assert 'highest' in info

    def test_step_reward_equals_merge_score(self):
        b = game2048_env.Game2048Env()
        b.reset(seed=0)
        # Set up a board where merging is guaranteed: two 2s in the same column
        b.set_board(np.array([
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [2, 0, 0, 0],
            [2, 0, 0, 0]]))
        obs, reward, terminated, truncated, info = b.step(0)  # shift up
        assert reward == 4.0

    def test_step_score_accumulates(self):
        b = game2048_env.Game2048Env()
        b.reset(seed=0)
        b.set_board(np.array([
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [2, 0, 0, 0],
            [2, 0, 0, 0]]))
        b.step(0)  # merges two 2s → score 4
        b.set_board(np.array([
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [4, 0, 0, 0],
            [4, 0, 0, 0]]))
        b.step(0)  # merges two 4s → score 8
        assert b.score == 12.0

    def test_step_illegal_move_terminates(self):
        b = game2048_env.Game2048Env()
        b.reset(seed=0)
        # Board that cannot shift up (all tiles already at top or blocked)
        b.set_board(np.array([
            [2, 4, 8, 16],
            [4, 8, 16, 2],
            [8, 16, 2, 4],
            [16, 2, 4, 8]]))
        obs, reward, terminated, truncated, info = b.step(0)
        assert terminated == True
        assert info['illegal_move'] == True

    def test_step_illegal_move_reward(self):
        b = game2048_env.Game2048Env()
        b.set_illegal_move_reward(-1.0)
        b.reset(seed=0)
        b.set_board(np.array([
            [2, 4, 8, 16],
            [4, 8, 16, 2],
            [8, 16, 2, 4],
            [16, 2, 4, 8]]))
        obs, reward, terminated, truncated, info = b.step(0)
        assert reward == -1.0

    def test_step_observation_is_valid_one_hot(self):
        b = game2048_env.Game2048Env()
        b.reset(seed=0)
        b.set_board(np.array([
            [2, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 4, 0]]))
        obs, _, _, _, _ = b.step(1)  # shift right
        # Each cell should be one-hot: at most one channel set per position
        assert obs.shape == (16, 4, 4)
        assert obs.sum(axis=0).max() <= 1
        assert set(obs.flatten().tolist()) == {0, 1}

class TestActionMask():
    def test_mask_for_single_corner_tile(self):
        b = game2048_env.Game2048Env()
        b.reset(seed=0)
        # One tile in the top-left corner: it cannot move up or left.
        b.set_board(np.array([[2, 0, 0, 0],
                              [0, 0, 0, 0],
                              [0, 0, 0, 0],
                              [0, 0, 0, 0]]))

        # Actions are 0 up, 1 right, 2 down, 3 left.
        assert b.action_mask().tolist() == [False, True, True, False]

    def test_mask_does_not_change_the_board(self):
        b = game2048_env.Game2048Env()
        b.reset(seed=0)
        b.set_board(np.array([[2, 4, 0, 0],
                              [0, 2, 0, 0],
                              [0, 0, 0, 0],
                              [0, 0, 0, 0]]))
        before = b.get_board().copy()

        b.action_mask()

        assert np.array_equal(b.get_board(), before)

    def test_mask_all_false_when_game_over(self):
        b = game2048_env.Game2048Env()
        b.reset(seed=0)
        # Full board with no equal neighbours: no move changes anything.
        b.set_board(np.array([[2, 4, 2, 4],
                              [4, 2, 4, 2],
                              [2, 4, 2, 4],
                              [4, 2, 4, 2]]))

        assert b.action_mask().tolist() == [False, False, False, False]
        assert b.isend()

    @pytest.mark.parametrize('action', [0, 1, 2, 3])
    def test_masked_out_actions_are_illegal_in_step(self, action):
        b = game2048_env.Game2048Env()
        b.reset(seed=0)
        board = np.array([[2, 0, 0, 0],
                          [0, 0, 0, 0],
                          [0, 0, 0, 0],
                          [0, 0, 0, 0]])
        b.set_board(board)
        legal = b.action_mask()[action]

        _, _, terminated, _, info = b.step(action)

        # A masked-out action is exactly one that step reports as illegal.
        assert info['illegal_move'] == (not legal)
        if not legal:
            assert terminated

def full_move_action_mask(b):
    """The action mask worked out by actually transforming the board.

    This is the straightforward reading of the rules - try each move and see
    whether it is rejected - and the reference that Game2048Env.action_mask
    has to agree with. action_mask itself uses a cheaper scan that never
    builds a transformed board, so the two need checking against each other.
    """
    mask = np.zeros(4, dtype=bool)
    for direction in range(4):
        try:
            b.move(direction, trial=True)
            mask[direction] = True
        except game2048_env.IllegalMove:
            pass
    return mask

class TestActionMaskMatchesFullMove():
    """action_mask must agree with transforming the board, on every board."""

    def assert_agrees(self, b, board):
        b.set_board(np.array(board).reshape(4, 4))
        expected = full_move_action_mask(b)
        actual = b.action_mask()
        assert actual.dtype == np.bool_
        assert actual.shape == (4,)
        assert actual.tolist() == expected.tolist(), np.array(board).reshape(4, 4)

    def test_agrees_on_every_board_of_twos_and_gaps(self):
        # Exhaustive: all 2 ** 16 boards whose cells are each empty or a 2.
        # These are the boards richest in both slides and merges.
        b = game2048_env.Game2048Env()
        b.reset(seed=0)
        for bits in range(1 << 16):
            self.assert_agrees(b, [2 if bits >> i & 1 else 0 for i in range(16)])

    @pytest.mark.parametrize('index', range(4))
    def test_agrees_on_every_single_row_and_column(self, index):
        # Exhaustive over one line: legality is decided a line at a time, so
        # every 4-tuple of values is worth trying in isolation, in a row and
        # in a column.
        b = game2048_env.Game2048Env()
        b.reset(seed=0)
        values = [0, 2, 4, 8, 16, 32]
        for line in itertools.product(values, repeat=4):
            board = np.zeros((4, 4), int)
            board[index, :] = line
            self.assert_agrees(b, board)

            board = np.zeros((4, 4), int)
            board[:, index] = line
            self.assert_agrees(b, board)

    @pytest.mark.parametrize('empties', range(17))
    def test_agrees_on_random_boards_at_every_fill_level(self, empties):
        # From the empty board through to a completely full one: cost and
        # behaviour both differ between sparse early boards and packed ones.
        b = game2048_env.Game2048Env()
        b.reset(seed=0)
        rng = random.Random(empties)
        values = [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048]
        for _ in range(500):
            board = np.zeros(16, int)
            for cell in rng.sample(range(16), 16 - empties):
                board[cell] = rng.choice(values)
            self.assert_agrees(b, board)

    def test_agrees_on_full_boards(self):
        # Full boards have no slides at all, so legality rests entirely on
        # finding a merge.
        b = game2048_env.Game2048Env()
        b.reset(seed=0)
        rng = random.Random(7)
        for _ in range(2000):
            self.assert_agrees(b, [rng.choice([2, 4, 8, 16]) for _ in range(16)])

    def test_agrees_on_boards_one_move_from_game_over(self):
        # Full boards with a single pair of equal neighbours: exactly one or
        # two directions are legal, and getting the scan's early exit wrong
        # would show up here.
        b = game2048_env.Game2048Env()
        b.reset(seed=0)
        rng = random.Random(11)
        checked = 0
        while checked < 500:
            board = np.array([rng.choice([2, 4, 8, 16, 32, 64])
                              for _ in range(16)]).reshape(4, 4)
            b.set_board(board.copy())
            if full_move_action_mask(b).any():
                continue
            row, col = rng.randrange(4), rng.randrange(3)
            board[row, col + 1] = board[row, col]
            self.assert_agrees(b, board)
            checked += 1

    def test_agrees_on_boards_from_real_play(self):
        # Boards actually reached by playing, which is the distribution that
        # matters during training.
        b = game2048_env.Game2048Env()
        play = game2048_env.Game2048Env()
        rng = np.random.default_rng(0)
        boards = 0
        seed = 0
        while boards < 5000:
            play.reset(seed=seed)
            seed += 1
            terminated = False
            while not terminated:
                board = play.get_board().copy()
                self.assert_agrees(b, board)
                boards += 1
                mask = play.action_mask()
                if not mask.any():
                    break
                action = int(rng.choice(np.flatnonzero(mask)))
                _, _, terminated, _, _ = play.step(action)

class TestActionMaskLegality():
    def test_slide_into_a_gap_is_legal_without_any_merge(self):
        b = game2048_env.Game2048Env()
        b.reset(seed=0)
        # No two equal tiles anywhere, but the top row has a gap in it, so
        # the row can close up leftward and the tiles above the gaps can fall.
        b.set_board(np.array([[2, 0, 4, 8],
                              [0, 0, 0, 0],
                              [0, 0, 0, 0],
                              [0, 0, 0, 0]]))

        # Up is illegal (everything is already at the top), the rest are not.
        assert b.action_mask().tolist() == [False, True, True, True]

    def test_merge_is_legal_on_a_packed_row(self):
        b = game2048_env.Game2048Env()
        b.reset(seed=0)
        # Rows are packed against both sides, so nothing slides sideways; the
        # only sideways move comes from the equal pair in the bottom row.
        b.set_board(np.array([[2, 4, 8, 16],
                              [4, 8, 16, 32],
                              [8, 16, 32, 64],
                              [2, 2, 4, 8]]))

        assert b.action_mask().tolist() == [False, True, False, True]

    def test_merge_available_only_down_a_column(self):
        b = game2048_env.Game2048Env()
        b.reset(seed=0)
        # Full board whose only equal neighbours are vertical.
        b.set_board(np.array([[2, 4, 2, 4],
                              [2, 8, 4, 8],
                              [4, 2, 8, 2],
                              [8, 4, 2, 4]]))

        assert b.action_mask().tolist() == [True, False, True, False]

    def test_merge_only_counts_between_neighbours_after_sliding(self):
        b = game2048_env.Game2048Env()
        b.reset(seed=0)
        # The two 2s in the top row are not adjacent, but sliding brings them
        # together, so left and right are legal.
        b.set_board(np.array([[2, 0, 2, 0],
                              [0, 0, 0, 0],
                              [0, 0, 0, 0],
                              [0, 0, 0, 0]]))

        assert b.action_mask().tolist() == [False, True, True, True]
        b.set_board(np.array([[2, 0, 2, 0],
                              [0, 0, 0, 0],
                              [0, 0, 0, 0],
                              [0, 0, 0, 0]]))
        assert b.move(3, trial=True) == 4

    def test_mask_is_all_false_only_when_isend_agrees(self):
        b = game2048_env.Game2048Env()
        b.reset(seed=0)
        rng = random.Random(3)
        for _ in range(2000):
            board = np.array([rng.choice([0, 2, 4, 2, 4])
                              for _ in range(16)]).reshape(4, 4)
            b.set_board(board)
            assert b.isend() == (not b.action_mask().any())

class TestRender():
    def test_render_rgb_array_returns_image(self):
        b = game2048_env.Game2048Env()
        b.reset(seed=0)

        image = b.render(mode='rgb_array')

        assert image.shape == (b.grid_size * b.h, b.grid_size * b.w, 3)
        assert image.dtype == np.uint8

if __name__ == '__main__':
    pytest.main()
