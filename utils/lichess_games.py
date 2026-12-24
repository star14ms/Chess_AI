"""Fetch original Lichess games for puzzles (GameId "abcd1234#69" = game id + plies before the puzzle).

Only the game id, variant, initial FEN and the SAN moves up to the puzzle are kept.
"""
import http.client
import json
import os
import ssl
import time
import urllib.error
import urllib.request

import chess

LICHESS_EXPORT_URL = (
    "https://lichess.org/api/games/export/_ids"
    "?moves=true&tags=false&clocks=false&evals=false&opening=false&literate=false"
)
MAX_IDS_PER_REQUEST = 300
PLY_MARGIN = 4  # keep a few moves past the hinted ply in case the hint is off by one
HINT_SLACK = 2  # plies around the hint checked first when locating the puzzle in its game


def _ssl_context():
    """Use certifi's CA bundle when available (python.org builds on macOS ship without one)."""
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def split_game_id(game_id: str) -> tuple[str, int | None]:
    """"abcd1234#69" or "abcd1234/black#69" (puzzle shown from Black's side) -> ("abcd1234", 69)."""
    gid, _, ply = str(game_id).partition("#")
    return gid.split("/")[0], int(ply) if ply.isdigit() else None


def load_game_cache(path: str) -> dict:
    cache = {}
    if path and os.path.exists(path):
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:  # torn last line after an interrupted run
                    continue
                cache[row["id"]] = row
    return cache


def _post(ids: list[str], user_agent: str) -> str:
    request = urllib.request.Request(
        LICHESS_EXPORT_URL,
        data=",".join(ids).encode(),
        headers={"Accept": "application/x-ndjson", "User-Agent": user_agent},
        method="POST",
    )
    delay = 60
    for attempt in range(8):
        try:
            with urllib.request.urlopen(request, timeout=300, context=_ssl_context()) as response:
                return response.read().decode("utf-8")
        except urllib.error.HTTPError as error:
            if error.code == 429:  # Lichess: wait a full minute before retrying
                print(f"rate limited (429); waiting {delay}s", flush=True)
                time.sleep(delay)
                continue
            if error.code >= 500 and attempt < 7:
                time.sleep(10 * (attempt + 1))
                continue
            raise
        except (urllib.error.URLError, http.client.HTTPException, OSError) as error:
            # dropped connections, truncated chunked responses (IncompleteRead), timeouts
            if attempt < 7:
                print(f"network error ({error}); retrying", flush=True)
                time.sleep(10 * (attempt + 1))
                continue
            raise
    raise RuntimeError("Lichess export failed after retries")


def fetch_games(
    wanted: dict[str, int | None],
    cache: dict,
    cache_path: str,
    user_agent: str = "chess-ai-puzzle-history",
    log_every: int = 20,
) -> None:
    """Fetch games for {game_id: ply_hint} not in `cache`, appending rows to `cache_path`.

    Moves are trimmed to ply_hint + PLY_MARGIN. Unavailable games are cached with moves=None.
    """
    missing = [gid for gid in wanted if gid not in cache]
    started = time.time()
    done = 0
    for start in range(0, len(missing), MAX_IDS_PER_REQUEST):
        chunk = missing[start:start + MAX_IDS_PER_REQUEST]
        body = _post(chunk, user_agent)
        rows = {}
        for line in body.splitlines():
            if not line.strip():
                continue
            game = json.loads(line)
            gid = game["id"]
            moves = game.get("moves", "").split()
            hint = wanted.get(gid)
            if hint is not None:
                moves = moves[: hint + PLY_MARGIN]
            rows[gid] = {
                "id": gid,
                "variant": game.get("variant"),
                "initialFen": game.get("initialFen"),
                "moves": " ".join(moves),
            }
        for gid in chunk:
            rows.setdefault(gid, {"id": gid, "moves": None})
        with open(cache_path, "a", encoding="utf-8") as out:
            for gid in chunk:
                out.write(json.dumps(rows[gid]) + "\n")
                cache[gid] = rows[gid]
        done += len(chunk)
        if (start // MAX_IDS_PER_REQUEST) % log_every == 0 or done == len(missing):
            rate = done / max(time.time() - started, 1e-6)
            eta = (len(missing) - done) / max(rate, 1e-6)
            print(f"fetched {done}/{len(missing)} games | {rate:.0f} games/s | eta {eta / 3600:.1f}h", flush=True)


def board_at_puzzle(game: dict | None, puzzle_fen: str, ply_hint: int | None, board_factory=chess.Board):
    """Replay `game` and return (board_with_move_stack, ply) at the puzzle position, or (None, None).

    Matches piece placement and side to move. Plies within HINT_SLACK of the hint are
    checked in one pass; without a match there, the whole game is scanned.
    """
    if not game or not game.get("moves") or game.get("variant") not in (None, "standard"):
        return None, None
    target = puzzle_fen.split()[:2]
    start_fen = game.get("initialFen") or chess.STARTING_FEN
    sans = game["moves"].split()

    def matches(board):
        return board.fen().split()[:2] == target

    def replay(stop_after):
        board = board_factory(start_fen)
        for ply in range(min(stop_after, len(sans)) + 1):
            yield ply, board
            if ply == len(sans):
                return
            try:
                board.push_san(sans[ply])
            except ValueError:
                return

    best = None
    if ply_hint is not None:
        for ply, board in replay(ply_hint + HINT_SLACK):
            if abs(ply - ply_hint) <= HINT_SLACK and matches(board):
                if best is None or abs(ply - ply_hint) < abs(best[1] - ply_hint):
                    best = (board.copy(stack=True), ply)
        if best is not None:
            return best
    for ply, board in replay(len(sans)):
        if matches(board):
            if best is None or ply_hint is None or abs(ply - ply_hint) < abs(best[1] - ply_hint):
                best = (board.copy(stack=True), ply)
    return best if best is not None else (None, None)
