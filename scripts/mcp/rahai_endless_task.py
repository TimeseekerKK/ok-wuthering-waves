"""Play the visible four-tray endless challenge without changing project settings."""

import re
import time
from collections import defaultdict
from functools import lru_cache
from heapq import nlargest

import cv2

from ok.device.interaction_methods.pynput import PynputInteraction
from src.task import rahai_blocks as rules
from src.task.RahaiBlocksTask import RahaiBlocksTask


TRAYS = (255, 495, 735, 975)
LINES = rules.ROWS + rules.COLS
LEFT = rules.COLS[0]
RIGHT = rules.COLS[-1]
WHITE_DIGITS = re.compile(r"\s*[\d,，]+\s*")


def read_endless(frame):
    if frame is None:
        return None
    if (frame[44:102, 50:110].min(axis=2) > 181).sum() < 210:
        return None
    if rules._value(frame, 1024, 73, 3) - rules._value(frame, 1024, 85, 2) <= 45:
        return None
    if any(rules._value(frame, 1710, (a+b)//2, 3) < 105 for a, b in zip(TRAYS, TRAYS[1:])):
        return None
    try:
        pieces = tuple(piece for slot, cy in enumerate(TRAYS)
                       if (piece := rules._read_piece(frame, slot, cy)) is not None)
    except ValueError:
        return None
    mask, fixed = rules._board_masks(frame)
    return rules.Board(mask, pieces, fixed)


def tray_signature(board):
    return tuple((piece.slot, piece.cells) for piece in board.pieces)


def horizontal_pairs(bits):
    return bits & (bits >> 1) & ~RIGHT


@lru_cache(maxsize=100000)
def capacity(mask):
    empty = rules.FULL ^ mask
    pairs = horizontal_pairs(empty)
    squares = pairs & (pairs >> 8)
    triples = horizontal_pairs(squares)
    large = triples & (triples >> 8)
    neighbors = (empty << 8) | (empty >> 8) | ((empty & ~RIGHT) << 1) | ((empty & ~LEFT) >> 1)
    isolation = (empty & ~neighbors).bit_count()
    edges = pairs.bit_count() + (empty & (empty >> 8)).bit_count()
    ready = sum(max(0, (line & mask).bit_count() - 4)**2 for line in LINES)
    return (2 * squares.bit_count() + 2 * large.bit_count() + edges
            + ready - 13 * isolation - 2 * mask.bit_count())


def choose(board, excluded):
    batch = {1 << piece.slot: rules.placements(piece.cells) for piece in board.pieces}
    states = [(board.mask, sum(batch), 0, None)]
    best = None
    for depth in range(len(batch)):
        candidates = defaultdict(dict)
        for mask, remaining, earned, first in states:
            for bit, placements in batch.items():
                if not remaining & bit:
                    continue
                slot = bit.bit_length() - 1
                rest = remaining ^ bit
                group = candidates[rest]
                for placement in placements:
                    footprint = placement[-1]
                    if footprint & mask or (first is None and (slot, footprint) in excluded):
                        continue
                    after, lines = rules.clear_lines(mask | footprint, board.fixed)
                    score = earned + 16 * lines + 15 * lines * lines
                    turns = first.turns if first else placement[0]
                    rank = (score + capacity(after), -turns)
                    previous = group.get(after)
                    if previous is None or rank > previous[0]:
                        move = first or rules.Move(slot, *placement)
                        group[after] = (rank, (after, rest, score, move))
        if not any(candidates.values()):
            break
        leading = [item for group in candidates.values()
                   for item in nlargest(24, group.values(), key=lambda item: item[0])]
        best = max(leading, key=lambda item: item[0])[1][-1]
        states = [state for _, state in leading]
    return best


class Task(RahaiBlocksTask):
    def reset_to_start(self):
        self.log_info("Continue the current endless score without resetting it.")

    def _read_board(self):
        return read_endless(rules.canonical_frame(self.frame))

    def verify_start_state(self):
        self.next_frame()
        assert self.hwnd and self.hwnd.exists and self._read_board(), "Endless board is not visible."
        marker = re.compile(r"9999|结算可得首通奖励|历史最高")
        assert self.ocr(.035, .210, .245, .305, match=marker), "Endless score panel is not visible."

    def save(self, name):
        path = self.artifact_directory / f"{name}.png"
        ok, data = cv2.imencode('.png', self.frame[:, :, :3])
        if ok:
            path.write_bytes(data.tobytes())

    def read_score(self):
        for box in self.ocr(.067, .126, .184, .172):
            if WHITE_DIGITS.fullmatch(box.name):
                return int(re.sub(r"\D", "", box.name))
        return None

    def run(self):
        interaction = PynputInteraction(self.executor.device_manager.capture_method, self.hwnd)
        if not interaction.clickable():
            self.hwnd.bring_to_front()
        if not self.wait_until(interaction.clickable, time_out=55):
            self.save('focus-blocked')
            raise RuntimeError("Game is not in foreground.")

        rejected = set()
        count = 0
        self.next_frame()
        score = self.read_score()
        self.log_info(f"Starting score={score}")
        while count < 1200:
            self.next_frame()
            board = self._playable_board() or self.wait_until(self._playable_board, time_out=3)
            if not board:
                self.save('board-ended-or-unrecognized')
                return {'moves': count, 'score': score, 'reason': 'board ended or unrecognized'}
            if not interaction.clickable():
                self.save('focus-lost')
                raise RuntimeError("Game lost foreground focus before placement.")
            move = choose(board, rejected)
            if move is None:
                self.save('no-placement')
                return {'moves': count, 'score': score, 'reason': 'no valid placement'}
            self.log_info(f"Trying slot={move.slot+1}, row={move.row+1}, col={move.col+1}, turns={move.turns}")
            if not self._place(interaction, board, move):
                self.save('preview-miss')
                rejected.add((move.slot, move.mask))
                if len(rejected) >= 3:
                    raise RuntimeError('Three placement previews failed; score preserved.')
                self.sleep(.2)
                continue
            expected, lines = rules.clear_lines(board.mask | move.mask, board.fixed)
            remaining = {p.slot for p in board.pieces} - {move.slot}
            self.sleep(.65 if lines else .20)
            actual = None
            previous = None
            stable_since = 0.0
            for _ in range(36):
                self.next_frame()
                candidate = self._read_board()
                slots = {p.slot for p in candidate.pieces} if candidate else set()
                ready = candidate is not None and (slots == remaining if remaining else len(slots) == 4)
                animating = ready and any(
                    candidate.mask & line == line and candidate.fixed & line != line for line in LINES
                )
                if ready and not animating:
                    if candidate.mask == expected and not lines and remaining:
                        actual = candidate
                        break
                    signature = (candidate.mask, candidate.fixed, tray_signature(candidate))
                    now = time.monotonic()
                    if signature != previous:
                        previous, stable_since = signature, now
                    elif now - stable_since >= (.52 if lines else .37):
                        actual = candidate
                        break
                else:
                    previous = None
                self.sleep(.12)
            if actual is None:
                self.save('unconfirmed-placement')
                return {'moves': count, 'score': score, 'reason': 'placement not visually confirmed'}

            if actual.mask != expected:
                self.log_info(f"Observed special clear: expected={expected:#018x} actual={actual.mask:#018x}")

            rejected.clear()
            count += 1
            if lines or count <= 4 or count % 10 == 0:
                current = self.read_score()
                if current is not None and (score is None or current >= score):
                    score = current
                self.log_info(f"Move {count}: lines={lines}, score={score}, tiles={actual.mask.bit_count()}")
            if count % 35 == 0:
                self.save(f'move-{count}')

        self.save('safety-limit')
        return {'moves': count, 'score': score, 'reason': 'move limit'}
