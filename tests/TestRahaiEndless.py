import unittest
from argparse import ArgumentTypeError
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

from scripts.mcp.rahai_endless import parse_target_score
from scripts.mcp import rahai_endless_task as endless
from src.task.rahai_blocks import Board, Move, Piece


class TestRahaiEndless(unittest.TestCase):
    def setUp(self):
        self.task = Mock(spec=endless.Task)
        self.task.target_score = 100_000
        self.task.wait_until.side_effect = lambda check, **kwargs: check()
        self.task.executor = SimpleNamespace(device_manager=SimpleNamespace(capture_method=None))
        self.interaction = Mock()
        self.interaction.clickable.return_value = True

    def test_target_score_inclusive_limits(self):
        self.assertEqual(parse_target_score("1"), 1)
        self.assertEqual(parse_target_score("100000"), 100_000)
        for text in ("0", "-1", "100001", "1.5", "abc"):
            with self.subTest(text=text), self.assertRaises(ArgumentTypeError):
                parse_target_score(text)

    def test_crossing_target_stops_before_another_placement(self):
        cells = ((0, 0),)
        first = Piece(0, cells, (0, 0))
        second = Piece(1, cells, (1, 0))
        before = Board(0, (first, second))
        after = Board(1, (second,))
        move = Move(0, 0, 0, 0, cells, 1)
        self.task._playable_board.side_effect = (before, after)
        self.task._read_board.return_value = after
        self.task.read_score.return_value = 99_900
        self.task._wait_for_board_score.side_effect = (99_900, 100_100, 100_100)
        self.task._place.return_value = True

        with patch.object(endless, "PynputInteraction", return_value=self.interaction), \
             patch.object(endless, "choose", return_value=move):
            endless.Task.run(self.task)

        self.task._place.assert_called_once_with(self.interaction, before, move)
        self.task._settle_target.assert_called_once_with(self.interaction, 1)

    def test_already_at_target_skips_placement(self):
        self.task._wait_for_board_score.return_value = self.task.target_score
        with patch.object(endless, "PynputInteraction", return_value=self.interaction):
            endless.Task.run(self.task)

        self.task._place.assert_not_called()
        self.task._settle_target.assert_called_once_with(self.interaction, 0)

    def test_settlement_requires_a_reached_score_in_the_game_dialog(self):
        button = SimpleNamespace(name="确认结算")
        self.task._read_labeled_score.side_effect = lambda region, pattern: (
            endless.Task._read_labeled_score(self.task, region, pattern)
        )
        self.task.ocr.side_effect = ([SimpleNamespace(name="是否结算挑战？当前积分：99999")], [button])

        with self.assertRaisesRegex(RuntimeError, "99999"):
            endless.Task._settle_target(self.task, self.interaction, 1)

        self.task.click.assert_called_once_with(.942, .060, down_time=.10, after_sleep=.5)

    def test_settlement_verifies_the_final_score(self):
        button = SimpleNamespace(name="确认结算")
        self.task._read_labeled_score.side_effect = lambda region, pattern: (
            endless.Task._read_labeled_score(self.task, region, pattern)
        )
        self.task._final_score.side_effect = lambda: endless.Task._final_score(self.task)
        self.task._target_result.side_effect = lambda count, score: endless.Task._target_result(self.task, count, score)
        self.task.ocr.side_effect = (
            [SimpleNamespace(name="是否结算挑战？当前积分：100100")], [button],
            [SimpleNamespace(name="最终积分：100,100")],
        )

        result = endless.Task._settle_target(self.task, self.interaction, 1)

        self.assertEqual(result, {"moves": 1, "score": 100_100, "target_score": 100_000, "settled": True})
        self.assertEqual(self.task.click.call_args_list, [
            call(.942, .060, down_time=.10, after_sleep=.5),
            call(button, down_time=.10, after_sleep=.9),
        ])
