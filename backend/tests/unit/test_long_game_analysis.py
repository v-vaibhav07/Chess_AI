"""Step 30 worker tests; no Supabase writes and no Stockfish executable needed."""
from __future__ import annotations

import chess
import chess.pgn
import pytest

from app.services.analysis_pipeline import AnalysisBudgetError, PlayerIdentificationError
from app.services.chess_engine import PositionEvaluation
from app.services.long_game_analysis import (
    LongGameLimits,
    analyze_long_game,
    validate_long_game,
)
from app.services.pgn_parser import parse_pgn
from app.services import long_game_analysis as worker


def long_pgn(plies: int = 128) -> str:
    """Construct a legal numbered 128-ply PGN using python-chess."""
    assert plies % 4 == 0
    game = chess.pgn.Game()
    game.headers['Event'] = 'Long Chess.com Test'
    game.headers['White'] = 'Anushka292929'
    game.headers['Black'] = 'Vaibhav737373'
    game.headers['Result'] = '*'
    node = game
    for _ in range(plies // 4):
        for uci in ('g1f3', 'g8f6', 'f3g1', 'f6g8'):
            node = node.add_variation(chess.Move.from_uci(uci))
    return str(game)


@pytest.fixture
def engine_instances(monkeypatch):
    instances = []

    class FakeStockfish:
        def __init__(self, config):
            self.config = config
            self.calls = 0
            self.closed = False
            instances.append(self)

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            self.closed = True

        def analyze_position(self, board: chess.Board, *, perspective):
            self.calls += 1
            return PositionEvaluation(
                fen=board.fen(),
                perspective='white',
                centipawns=0,
                mate_in=None,
                mate_winner=None,
                best_move_uci=None,
                principal_variation_uci=(),
                depth=10,
                terminal=board.is_game_over(claim_draw=False),
            )

    monkeypatch.setattr(worker, 'StockfishService', FakeStockfish)
    return instances


def test_128_ply_game_is_allowed():
    game, name = validate_long_game(long_pgn(), 'Anushka292929')
    assert game.ply_count == 128
    assert name == 'anushka292929'


def test_128_ply_game_can_be_analyzed(engine_instances):
    callback_counts = []
    result = analyze_long_game(
        long_pgn(), 'Anushka292929',
        executable='test-stockfish.exe',
        on_validated=callback_counts.append,
    )
    assert callback_counts == [128]
    assert len(result.games) == 1
    assert result.total_plies == 128
    assert result.total_positions_evaluated == 129
    assert len(engine_instances) == 1
    assert engine_instances[0].calls == 129
    assert engine_instances[0].closed
    assert engine_instances[0].config.threads == 1


def test_stored_fingerprint_mismatch_prevents_engine(engine_instances):
    with pytest.raises(ValueError, match='fingerprint'):
        analyze_long_game(long_pgn(), 'Anushka292929',
                          expected_sha256='0' * 64,
                          executable='test-stockfish.exe')
    assert engine_instances == []


def test_matching_stored_fingerprint(engine_instances):
    pgn = long_pgn()
    fingerprint = parse_pgn(pgn, limits=worker.PGNImportLimits(max_games=1, max_plies_per_game=256))[0].pgn_sha256
    result = analyze_long_game(pgn, 'Anushka292929',
                               expected_sha256=fingerprint,
                               executable='test-stockfish.exe')
    assert result.total_plies == 128


def test_missing_player_stops_before_engine(engine_instances):
    with pytest.raises(PlayerIdentificationError):
        analyze_long_game(long_pgn(), 'NotAPlayer', executable='test-stockfish.exe')
    assert engine_instances == []


def test_excess_positions_stops_before_engine(engine_instances):
    with pytest.raises(AnalysisBudgetError):
        analyze_long_game(long_pgn(), 'Anushka292929',
                          executable='test-stockfish.exe',
                          limits=LongGameLimits(max_positions=60))
    assert engine_instances == []


def test_too_many_bytes_stops_before_engine(engine_instances):
    with pytest.raises(AnalysisBudgetError):
        analyze_long_game(long_pgn() + '\n' * 2000, 'Anushka292929',
                          executable='test-stockfish.exe',
                          limits=LongGameLimits(max_pgn_bytes=1024))
    assert engine_instances == []


def test_validation_occurs_before_engine(engine_instances):
    with pytest.raises(Exception):
        analyze_long_game('[White "Anushka292929"]\n[Black "Other"]\n\n1. e4 Kxh8 *',
                          'Anushka292929', executable='test-stockfish.exe')
    assert engine_instances == []


def test_invalid_resource_limits_are_rejected():
    with pytest.raises(ValueError):
        LongGameLimits(max_plies=0)
    with pytest.raises(ValueError):
        LongGameLimits(engine_threads=2)
    with pytest.raises(ValueError):
        LongGameLimits(engine_time_seconds=50)


def test_invalid_executable_stops_before_engine(engine_instances):
    with pytest.raises(ValueError, match='executable'):
        analyze_long_game(long_pgn(), 'Anushka292929', executable='')
    assert engine_instances == []
