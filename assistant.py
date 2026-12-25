import sys
import os
import ctypes

# Enable Windows Per-Monitor V2 DPI awareness before initializing GUI/screen capture
# Ensures crisp native-resolution font rendering and 1:1 physical pixel coordinates for mss / SetCursorPos
try:
    ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
except Exception:
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass

import collections
import tkinter as tk
from tkinter import ttk, messagebox, font as tkfont
import threading
import queue
import subprocess

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), 'tools')))
import time
import chess
import chess.pgn
import traceback
import re

import math

try:
    from PIL import Image, ImageTk
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

try:
    import sv_ttk
    HAS_SV_TTK = True
except ImportError:
    HAS_SV_TTK = False

# --- Configuration & Constants ---
UNICODE_PIECES = {
    'r': '♜', 'n': '♞', 'b': '♝', 'q': '♛', 'k': '♚', 'p': '♟',
    'R': '♖', 'N': '♘', 'B': '♗', 'Q': '♕', 'K': '♔', 'P': '♙',
    None: ''
}

BOARD_COLORS = ["#B58863", "#F0D9B5"]  # Dark, Light squares (Wood theme)
HIGHLIGHT_COLOR = "#FFFF00"            # Yellow for best move
LAST_MOVE_COLOR = "#BBCB2B"            # Greenish for last move

# Dark Fluent Theme Palette (aligned with sv-ttk sun-valley-dark)
UI_BG = "#1C1C1C"
UI_SURFACE = "#242426"
UI_SURFACE_ALT = "#2C2C30"
UI_BORDER = "#3A3A3F"
UI_FG = "#F3F4F6"
UI_FG_MUTED = "#9CA3AF"
UI_ACCENT = "#57C8FF"
UI_BEST_MOVE = "#38BDF8"
UI_STATUS_READY = "#4ADE80"
UI_STATUS_BUSY = "#FBBF24"
UI_STATUS_WAIT = "#60A5FA"
UI_STATUS_ERR = "#F87171"
UI_STATUS_DONE = "#C084FC"

UI_FONT_FAMILY = "Microsoft JhengHei UI" if os.name == "nt" else "Segoe UI"
UI_MONO_FAMILY = "Consolas" if os.name == "nt" else "monospace"

# Crisp readable typography sizes (scaled cleanly with Per-Monitor V2 DPI)
UI_FONT_SIZE = 11
UI_FONT_SMALL = 10
UI_FONT_HEAD = 12
UI_MONO_SIZE = 10
UI_MONO_SMALL = 9


def _get_window_dpi(window) -> int:
    """Returns exact Windows monitor DPI for `window` (fallback 96)."""
    if os.name == "nt":
        try:
            window.update_idletasks()
            hwnd = ctypes.windll.user32.GetParent(window.winfo_id()) or window.winfo_id()
            dpi = ctypes.windll.user32.GetDpiForWindow(hwnd)
            if dpi and dpi >= 72:
                return int(dpi)
        except Exception:
            pass
        try:
            dpi = ctypes.windll.user32.GetDpiForSystem()
            if dpi and dpi >= 72:
                return int(dpi)
        except Exception:
            pass
    try:
        dpi = int(round(window.winfo_fpixels("1i")))
        if dpi >= 72:
            return dpi
    except Exception:
        pass
    return 96


def _apply_windows_dark_titlebar(window):
    """Enables native Windows 10/11 dark titlebar via DwmSetWindowAttribute."""
    if os.name != "nt":
        return
    try:
        window.update_idletasks()
        hwnd = ctypes.windll.user32.GetParent(window.winfo_id())
        if not hwnd:
            hwnd = window.winfo_id()
        value = ctypes.c_int(1)
        for attr in (20, 19):
            ctypes.windll.dwmapi.DwmSetWindowAttribute(
                hwnd, attr, ctypes.byref(value), ctypes.sizeof(value)
            )
    except Exception:
        pass


def _short_engine_label(backend: str) -> str:
    if "C++" in backend:
        return "C++ NNUE" if "NNUE" in backend else "C++ HCE"
    return "Py NNUE" if "NNUE" in backend else "Py HCE"


def sanitize_fen_input(text, field_type):
    """
    Sanitizes user input for FEN fields to prevent UCI command injection.
    """
    stripped = text.strip()

    if field_type == 'castling':
        if stripped == "-":
            return "-"
        if re.match(r"^[KQkq]+$", stripped) and len(stripped) <= 4:
            return stripped
        return "-"

    elif field_type == 'ep':
        if stripped == "-":
            return "-"
        if re.match(r"^[a-h][36]$", stripped):
            return stripped
        return "-"

    return "-"


class ToolTip(object):
    """
    Creates a dark-themed tooltip for a given widget.
    """
    def __init__(self, widget, text='widget info'):
        self.widget = widget
        self.text = text
        self.widget.bind("<Enter>", self.enter)
        self.widget.bind("<Leave>", self.close)
        self.widget.bind("<ButtonPress>", self.close)
        self.tw = None

    def enter(self, event=None):
        if self.tw:
            return
        x = self.widget.winfo_rootx() + 18
        y = self.widget.winfo_rooty() + self.widget.winfo_height() + 4

        self.tw = tk.Toplevel(self.widget)
        self.tw.wm_overrideredirect(True)
        try:
            self.tw.attributes("-topmost", True)
        except Exception:
            pass
        self.tw.configure(bg=UI_BORDER)
        label = tk.Label(
            self.tw, text=self.text, justify='left',
            background=UI_SURFACE_ALT, foreground=UI_FG,
            relief='flat', borderwidth=0,
            font=(UI_FONT_FAMILY, UI_FONT_SMALL, "normal"),
            wraplength=360,
        )
        label.pack(padx=1, pady=1, ipadx=7, ipady=4)
        self.tw.update_idletasks()
        tw_w = self.tw.winfo_reqwidth()
        tw_h = self.tw.winfo_reqheight()
        scr_w = self.widget.winfo_screenwidth()
        scr_h = self.widget.winfo_screenheight()
        if x + tw_w > scr_w - 8:
            x = max(8, scr_w - tw_w - 8)
        if y + tw_h > scr_h - 8:
            y = max(8, self.widget.winfo_rooty() - tw_h - 4)
        self.tw.wm_geometry(f"+{x}+{y}")

    def close(self, event=None):
        if self.tw:
            self.tw.destroy()
            self.tw = None


ENGINE_BACKEND_CPP_HCE = "C++ (cpp_engine)"
ENGINE_BACKEND_CPP_NNUE = "C++ NNUE (cpp_engine)"
ENGINE_BACKEND_PY_HCE = "Python/Numba (main.py)"
ENGINE_BACKEND_PY_NNUE = "Python/Numba NNUE (main.py)"
ENGINE_BACKEND_CHOICES = [
    ENGINE_BACKEND_CPP_HCE,
    ENGINE_BACKEND_CPP_NNUE,
    ENGINE_BACKEND_PY_HCE,
    ENGINE_BACKEND_PY_NNUE,
]


def _default_cpp_engine_path(script_dir: str) -> str:
    exe_name = "chess_cpp.exe" if os.name == "nt" else "chess_cpp"
    return os.path.join(script_dir, "cpp_engine", exe_name)


def _default_nnue_path(script_dir: str) -> str:
    env_path = os.environ.get("CHESS_NNUE_EVAL_FILE", "").strip()
    if env_path:
        if os.path.isabs(env_path):
            return env_path
        if os.path.isfile(env_path):
            return os.path.abspath(env_path)
        return os.path.abspath(os.path.join(script_dir, env_path))
    return os.path.join(script_dir, "chess_engine", "nnue", "weights", "net.nnue")


def _nnue_init_commands(script_dir: str, label: str):
    nnue_path = _default_nnue_path(script_dir)
    if nnue_path and os.path.isfile(nnue_path):
        return (
            [f"setoption name EvalFile value {nnue_path}"],
            f"{label} 使用訓練權重 (trained net.nnue): {nnue_path}",
        )
    return (
        ["setoption name EvalFile value fallback"],
        f"找不到訓練權重 ({nnue_path})，{label} 改用內建 fallback 網路 (fallback)",
    )


def _resolve_backend_launch(backend: str, script_dir: str):
    """
    Resolves (engine_path, init_commands, note) for the selected backend label.
    Maintains a thin UCI adapter boundary over cpp_engine and unified main.py.
    """
    is_nnue = "NNUE" in backend
    if "C++" in backend:
        cpp_path = _default_cpp_engine_path(script_dir)
        if os.path.isfile(cpp_path):
            if is_nnue:
                init_cmds, note = _nnue_init_commands(script_dir, "C++ NNUE")
                return cpp_path, init_cmds, note
            return cpp_path, [], "C++ HCE (cpp_engine)"
        py_path = os.path.join(script_dir, "main.py")
        if is_nnue:
            init_cmds, _ = _nnue_init_commands(script_dir, "Python/Numba NNUE")
            return py_path, init_cmds, f"找不到 C++ 執行檔 ({cpp_path})，回退至 Python/Numba NNUE (main.py)"
        return py_path, [], f"找不到 C++ 執行檔 ({cpp_path})，回退至 Python/Numba (main.py)"
    py_path = os.path.join(script_dir, "main.py")
    if is_nnue:
        init_cmds, note = _nnue_init_commands(script_dir, "Python/Numba NNUE")
        return py_path, init_cmds, note
    return py_path, [], "Python/Numba HCE (main.py)"


class EngineProcess:
    """
    Manages the subprocess for the chess engine (main.py, main_nn.py, or cpp_engine/chess_cpp).
    Handles UCI communication via stdin/stdout with strict search_id tracking
    so stale bestmove/info outputs from interrupted searches never leak into new searches.
    """
    def __init__(self, callback_queue, engine_script="main.py", init_commands=None):
        self.callback_queue = callback_queue
        self.process = None
        self.running = False
        self.threads = []
        self._lock = threading.Lock()
        self._inflight_search_ids = collections.deque()
        self.init_commands = list(init_commands) if init_commands else []

        script_dir = os.path.dirname(os.path.abspath(__file__))
        self.engine_path = engine_script if os.path.isabs(engine_script) else os.path.join(script_dir, engine_script)

    def start(self):
        if self.running:
            return

        if not os.path.isfile(self.engine_path):
            self.callback_queue.put({"type": "error", "message": f"找不到引擎執行檔: {self.engine_path}"})
            return

        try:
            is_python = self.engine_path.lower().endswith(".py")
            cmd = [sys.executable, "-u", self.engine_path] if is_python else [self.engine_path]
            popen_kwargs = {}
            if not is_python and os.name == "nt":
                popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            self.process = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=os.path.dirname(self.engine_path),
                text=True,
                bufsize=1,
                **popen_kwargs,
            )
            self.running = True

            t_out = threading.Thread(target=self._read_stdout, daemon=True)
            t_err = threading.Thread(target=self._read_stderr, daemon=True)
            self.threads = [t_out, t_err]
            for t in self.threads:
                t.start()

            # Initialize UCI; main.py/main_nn.py run warmup_search_jit() on first `isready`, C++ replies immediately
            self.send_command("uci")
            for init_cmd in self.init_commands:
                if init_cmd:
                    self.send_command(init_cmd)
            self.send_command("isready")

        except Exception as e:
            self.callback_queue.put({"type": "error", "message": f"Failed to start engine: {e}"})

    def start_search(self, position_cmd: str, go_cmd: str, search_id: int, own_book: bool = True, multi_pv: int = 1):
        """Atomically configures OwnBook & MultiPV, sets position (with full move history), and starts `go`."""
        if not (self.running and self.process):
            return
        try:
            mpv = max(1, min(256, int(multi_pv)))
        except Exception:
            mpv = 1
        with self._lock:
            self._inflight_search_ids.append(search_id)
            try:
                self.process.stdin.write(f"setoption name OwnBook value {'true' if own_book else 'false'}\n")
                self.process.stdin.write(f"setoption name MultiPV value {mpv}\n")
                self.process.stdin.write(position_cmd + "\n")
                self.process.stdin.write(go_cmd + "\n")
                self.process.stdin.flush()
            except BrokenPipeError:
                self.running = False

    def stop_calculation(self):
        """Sends 'stop' command to engine to gracefully end current search."""
        if self.running and self.process:
            self.send_command("stop")

    def quit_engine(self):
        """Terminates the engine process."""
        if self.running and self.process:
            self.send_command("quit")
            time.sleep(0.1)
            if self.process.poll() is None:
                self.process.terminate()
            self.running = False

    def send_command(self, cmd):
        if self.running and self.process:
            with self._lock:
                try:
                    self.process.stdin.write(cmd + "\n")
                    self.process.stdin.flush()
                except BrokenPipeError:
                    self.running = False

    def _read_stdout(self):
        while self.running and self.process:
            try:
                line = self.process.stdout.readline()
                if not line:
                    break
                line = line.strip()
                if not line:
                    continue

                print(line, flush=True)
                self.callback_queue.put({"type": "raw_log", "message": line})
                self._parse_uci_output(line)
            except Exception:
                break

    def _read_stderr(self):
        while self.running and self.process:
            try:
                line = self.process.stderr.readline()
                if not line:
                    break
                line = line.strip()
                self.callback_queue.put({"type": "raw_log", "message": f"[STDERR] {line}"})
            except Exception:
                break

    def _parse_uci_output(self, line):
        parts = line.split()
        if not parts:
            return

        cmd = parts[0]

        if cmd == "readyok":
            self.callback_queue.put({"type": "readyok"})

        elif cmd == "info":
            with self._lock:
                cur_sid = self._inflight_search_ids[0] if self._inflight_search_ids else None
            info_data = {"type": "info", "search_id": cur_sid}

            if "string" in parts:
                idx = parts.index("string")
                info_data["string"] = " ".join(parts[idx + 1:])

            if "multipv" in parts:
                idx = parts.index("multipv")
                if idx + 1 < len(parts):
                    try:
                        info_data["multipv"] = int(parts[idx + 1])
                    except ValueError:
                        pass

            if "score" in parts:
                idx = parts.index("score")
                if idx + 2 < len(parts):
                    info_data["score_type"] = parts[idx + 1]
                    info_data["score_val"] = parts[idx + 2]
                    if idx + 3 < len(parts) and parts[idx + 3] in ("lowerbound", "upperbound"):
                        info_data["score_bound"] = parts[idx + 3]

            for key in ("depth", "seldepth", "nodes", "nps", "time"):
                if key in parts:
                    idx = parts.index(key)
                    if idx + 1 < len(parts):
                        info_data[key] = parts[idx + 1]

            castling_map = {"e1h1": "e1g1", "e1a1": "e1c1", "e8h8": "e8g8", "e8a8": "e8c8"}
            if "pv" in parts:
                idx = parts.index("pv")
                pv_moves = parts[idx + 1:]
                mapped_pv = [castling_map.get(m, m) for m in pv_moves]
                info_data["pv"] = " ".join(mapped_pv)

            self.callback_queue.put(info_data)

        elif cmd == "bestmove":
            move = parts[1] if len(parts) > 1 else "0000"
            with self._lock:
                sid = self._inflight_search_ids.popleft() if self._inflight_search_ids else None
            self.callback_queue.put({"type": "bestmove", "move": move, "search_id": sid})


class ChessVisionApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("西洋棋視覺助理")

        # Sync exact native monitor DPI scaling for sharp fonts & high-res layout
        self._dpi = _get_window_dpi(self)
        self._dpi_scale = max(1.0, self._dpi / 96.0)
        try:
            self.tk.call("tk", "scaling", self._dpi / 72.0)
        except Exception:
            pass

        # High-resolution DPI-scaled sidebar size, clamped to usable desktop work area (excluding taskbar)
        scr_w = self.winfo_screenwidth()
        scr_h = self.winfo_screenheight()
        work_h = scr_h - 64
        if os.name == "nt":
            try:
                from ctypes import wintypes
                wa = wintypes.RECT()
                if ctypes.windll.user32.SystemParametersInfoW(0x0030, 0, ctypes.byref(wa), 0):
                    work_h = max(600, (wa.bottom - wa.top) - 36)
            except Exception:
                pass
        init_w = min(max(520, int(round(415 * self._dpi_scale))), max(520, scr_w - 80))
        init_h = min(max(820, int(round(640 * self._dpi_scale))), work_h)
        self.geometry(f"{init_w}x{init_h}")
        self.minsize(min(480, init_w), min(700, init_h))
        self.configure(bg=UI_BG)

        # Apply Windows 11 Fluent Dark theme (with dark clam fallback) + dark titlebar
        self._apply_theme()
        self.after(20, lambda: _apply_windows_dark_titlebar(self))

        # Defer topmost to avoid locking the window on startup
        self.after(500, lambda: self.attributes('-topmost', True))

        # State
        self.board = chess.Board()
        self.game_pgn = chess.pgn.Game.from_board(self.board)
        self.game_node = self.game_pgn
        self.message_queue = queue.Queue()

        self._recognizer_lock = threading.Lock()
        self.recognizer = None

        self.analyzing = False
        self.warming_up = True
        self.current_search_id = 0
        self.is_first_analysis = True
        self.auto_detecting_opponent = False
        self._auto_detect_token = 0
        self._active_board_tab = 0
        self._search_origin_tabs = {}
        self.last_detected_fen = ""
        self.autoplay_mode_var = tk.StringVar(value="fixed")  # "fixed" or "self"
        self.use_book_var = tk.BooleanVar(value=True)
        self.threads_var = tk.StringVar(value="1")
        self.multipv_var = tk.StringVar(value="1")
        self.default_hash_mb = 512  # 4x engine default TT_SIZE_MB (128 MB)
        self._multipv_lines = {}
        self.multipv_arrows = []
        self._eval_white_cp = 0.0
        self._eval_white_mate = None
        self._eval_has_score = False

        # Manual Mode & Arrow States
        self.redo_stack = []
        self.selected_square = None
        self.best_move_arrow = None
        self.dragging = False

        script_dir = os.path.dirname(os.path.abspath(__file__))
        default_backend = (
            ENGINE_BACKEND_CPP_HCE
            if os.path.isfile(_default_cpp_engine_path(script_dir))
            else ENGINE_BACKEND_PY_HCE
        )
        self.engine_backend_var = tk.StringVar(value=default_backend)

        # Logs Initialization
        self.logs_dir = os.path.join(script_dir, "logs")
        if not os.path.exists(self.logs_dir):
            os.makedirs(self.logs_dir)
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        self.log_filename = os.path.join(self.logs_dir, f"game_eval_{timestamp}.log")

        # UI Components
        self._ui_state = {}
        self._cached_hwnd = None
        self._create_ui()
        self._refresh_ui_snapshot()

        # Start engine after UI is ready so `readyok` updates status label cleanly
        eng_path, init_commands = self._resolve_engine_launch()
        self.engine = EngineProcess(self.message_queue, eng_path, init_commands=init_commands)
        self.engine.start()

        # Initialize recognizer asynchronously in background so buttons never hit NoneType
        threading.Thread(target=self._ensure_recognizer, daemon=True).start()

        # Start message polling
        self.after(20, self._process_queue)

    def _post_ui(self, fn, *args):
        """
        Thread-safe UI callback dispatch:
        - Executes synchronously if already on the Tkinter main thread.
        - Otherwise enqueues onto `self.message_queue` so worker threads never touch Tcl locks.
        """
        if threading.current_thread() is threading.main_thread():
            fn(*args)
        else:
            self.message_queue.put({"type": "ui_call", "fn": fn, "args": args})

    def _refresh_ui_snapshot(self, event=None):
        """Captures Tkinter variable values & HWND onto plain Python attributes on the main thread."""
        if threading.current_thread() is not threading.main_thread():
            return
        d = self.__dict__
        state = d.setdefault("_ui_state", {})
        for key, attr in (
            ("my_color", "my_color_var"),
            ("side", "side_var"),
            ("auto_detect", "auto_detect_var"),
            ("auto_detect_opponent", "auto_detect_opponent_var"),
            ("auto_play", "auto_play_var"),
            ("autoplay_mode", "autoplay_mode_var"),
            ("use_book", "use_book_var"),
            ("multipv", "multipv_var"),
            ("limit_by_depth", "limit_by_depth_var"),
            ("depth_limit", "depth_limit_var"),
            ("limit_by_nodes", "limit_by_nodes_var"),
            ("nodes_limit", "nodes_limit_var"),
            ("time_limit", "time_var"),
        ):
            var = d.get(attr)
            if var is not None:
                try:
                    state[key] = var.get()
                except Exception:
                    pass
        try:
            state["go_cmd"] = self._build_go_cmd()
        except Exception:
            pass
        try:
            if d.get("tk") is not None:
                d["_cached_hwnd"] = self.winfo_id()
        except Exception:
            pass

    def _ui_get(self, key: str, var_attr: str, default=None):
        """Reads UI state safely from either main thread or background worker threads."""
        d = self.__dict__
        if threading.current_thread() is threading.main_thread():
            var = d.get(var_attr)
            if var is not None:
                try:
                    val = var.get()
                    state = d.setdefault("_ui_state", {})
                    state[key] = val
                    return val
                except Exception:
                    pass
        state = d.get("_ui_state")
        if state and key in state:
            return state[key]
        var = d.get(var_attr)
        if var is not None:
            try:
                return var.get()
            except Exception:
                pass
        return default

    def _ensure_recognizer(self):
        """Thread-safe lazy initialization of ScreenRecognizer."""
        if self.recognizer is not None:
            return self.recognizer
        with self._recognizer_lock:
            if self.recognizer is None:
                from tools import screen_recognizer
                rec = screen_recognizer.ScreenRecognizer(mode="universal")
                self.recognizer = rec
                if rec.mode != "universal":
                    self._post_ui(lambda: self.piece_style_var.set("Default"))
        return self.recognizer

    @staticmethod
    def build_uci_position_cmd(board: chess.Board) -> str:
        """
        Builds a full-history UCI `position` command (`position startpos moves ...` or
        `position fen <root> moves ...`) so the engine accurately tracks 3-fold repetition
        and the 50-move rule throughout the game.
        """
        root_board = board.root()
        moves_uci = [m.uci() for m in board.move_stack]
        if moves_uci:
            replayed_turn = root_board.turn if (len(moves_uci) % 2 == 0) else (not root_board.turn)
            if replayed_turn != board.turn:
                return f"position fen {board.fen()}"
        root_fen = root_board.fen()
        base = "startpos" if root_fen == chess.STARTING_FEN else f"fen {root_fen}"
        if moves_uci:
            return f"position {base} moves {' '.join(moves_uci)}"
        return f"position {base}"

    def _build_go_cmd(self) -> str:
        d = self.__dict__
        limit_depth_var = d.get("limit_by_depth_var")
        if limit_depth_var is not None and limit_depth_var.get():
            try:
                depth_limit = max(1, min(128, int(d["depth_limit_var"].get())))
            except Exception:
                depth_limit = 12
            return f"go depth {depth_limit}"
        limit_nodes_var = d.get("limit_by_nodes_var")
        if limit_nodes_var is not None and limit_nodes_var.get():
            try:
                nodes_limit = max(100, int(d["nodes_limit_var"].get()))
            except Exception:
                nodes_limit = 100000
            return f"go nodes {nodes_limit}"
        try:
            time_var = d.get("time_var")
            time_limit = max(50, int(float(time_var.get()) * 1000)) if time_var is not None else 10000
        except Exception:
            time_limit = 10000
        return f"go movetime {time_limit}"

    def get_pgn_string(self):
        """Returns the current game in standard PGN format."""
        if self.game_pgn is None:
            return ""
        exporter = chess.pgn.StringExporter(headers=True, variations=False, comments=False)
        return self.game_pgn.accept(exporter)

    def copy_pgn_to_clipboard(self):
        """Copies the current game PGN to system clipboard."""
        pgn_str = self.get_pgn_string()
        if not pgn_str:
            messagebox.showinfo("PGN", "目前尚無對局紀錄 (No PGN history yet)")
            return
        self.clipboard_clear()
        self.clipboard_append(pgn_str)
        messagebox.showinfo("PGN", "PGN 已複製到剪貼簿 (PGN copied to clipboard)")

    def _sync_ui_vars_from_board(self):
        """Must be called on the Tkinter main thread."""
        ep = chess.square_name(self.board.ep_square) if self.board.ep_square is not None else "-"
        self.ep_var.set(ep)
        self.castling_var.set(self.board.fen().split()[2])
        self.side_var.set("w" if self.board.turn == chess.WHITE else "b")

    def init_game_from_board(self, board):
        """Initializes a new game / PGN rooted at the given board position (Main thread)."""
        self.board = chess.Board(board.fen())
        self.game_pgn = chess.pgn.Game.from_board(self.board)
        self.game_node = self.game_pgn
        self.best_move_arrow = None
        self._sync_ui_vars_from_board()

    def find_matching_legal_move(self, target_board):
        """1-ply convenience wrapper."""
        seq = self.find_matching_move_sequence(target_board, max_plies=1)
        return seq[0] if seq and len(seq) == 1 else None

    def find_matching_move_sequence(self, target_board, max_plies=2):
        """
        Finds a 1-ply or 2-ply legal move sequence from `self.board` that produces
        `target_board`'s exact piece placement.
          - Returns `[]` if `target_board` already matches `self.board`.
          - Returns `[m1]` if 1 legal move matches.
          - Returns `[m1, m2]` if 2 legal moves (e.g. our move + opponent reply) match.
          - Returns `None` if no legal <=max_plies sequence matches.
        """
        if target_board is None:
            return None
        if isinstance(target_board, str):
            target_board = chess.Board(target_board)

        target_pieces = target_board.board_fen()
        if self.board.board_fen() == target_pieces:
            return []

        b_work = self.board.copy(stack=False)

        # Changed squares filter: any move m1's from_square MUST differ between b_work and target_board
        diff_squares = {
            sq for sq in chess.SQUARES
            if b_work.piece_at(sq) != target_board.piece_at(sq)
        }

        # 1. Check 1-ply legal moves first
        for m1 in b_work.legal_moves:
            if m1.from_square not in diff_squares:
                continue
            b_work.push(m1)
            if b_work.board_fen() == target_pieces:
                b_work.pop()
                return [m1]
            b_work.pop()

        if max_plies < 2:
            return None

        # 2. Check 2-ply legal move sequences (our move + fast opponent reply / manual pair)
        for m1 in b_work.legal_moves:
            if m1.from_square not in diff_squares:
                continue
            b_work.push(m1)
            diff_after_m1 = {
                sq for sq in chess.SQUARES
                if b_work.piece_at(sq) != target_board.piece_at(sq)
            }
            for m2 in b_work.legal_moves:
                if m2.from_square not in diff_after_m1:
                    continue
                b_work.push(m2)
                if b_work.board_fen() == target_pieces:
                    b_work.pop()
                    b_work.pop()
                    return [m1, m2]
                b_work.pop()
            b_work.pop()

        return None

    def apply_move(self, move: chess.Move):
        """
        Applies a legal move to `self.board` and records it into the PGN game tree (Main thread).
        """
        if move not in self.board.legal_moves:
            print(f"[WARN] Move {move} is not legal in position {self.board.fen()}")
            return False

        self.board.push(move)
        if self.game_node is not None:
            self.game_node = self.game_node.add_variation(move)

        self._sync_ui_vars_from_board()
        return True

    def _is_text_input_focused(self) -> bool:
        focused = self.focus_get()
        if focused is None:
            return False
        return isinstance(focused, (tk.Entry, ttk.Entry, ttk.Combobox, tk.Text))

    def _apply_theme(self):
        """Configures sv-ttk Fluent Dark theme (or clean dark clam fallback) and compact typography."""
        style = ttk.Style(self)
        if HAS_SV_TTK:
            try:
                sv_ttk.set_theme("dark")
            except Exception:
                style.theme_use("clam")
        else:
            try:
                style.theme_use("clam")
            except Exception:
                pass
            style.configure(".", background=UI_BG, foreground=UI_FG, fieldbackground=UI_SURFACE_ALT)
            style.configure("TFrame", background=UI_BG)
            style.configure("TLabel", background=UI_BG, foreground=UI_FG)
            style.configure("TCheckbutton", background=UI_BG, foreground=UI_FG)
            style.configure("TRadiobutton", background=UI_BG, foreground=UI_FG)
            style.configure("TButton", background=UI_SURFACE_ALT, foreground=UI_FG)
            style.configure("Accent.TButton", background=UI_ACCENT, foreground="#111111")
            style.configure("TNotebook", background=UI_BG, borderwidth=0)
            style.configure("TNotebook.Tab", background=UI_SURFACE, foreground=UI_FG_MUTED)
            style.map("TNotebook.Tab", background=[("selected", UI_SURFACE_ALT)], foreground=[("selected", UI_FG)])

        # Override Tk & sv-ttk named fonts (sv-ttk defaults to -14px which renders tiny/soft at 150% DPI)
        font_overrides = {
            "TkDefaultFont": (UI_FONT_FAMILY, UI_FONT_SIZE, "normal"),
            "TkTextFont": (UI_FONT_FAMILY, UI_FONT_SIZE, "normal"),
            "TkMenuFont": (UI_FONT_FAMILY, UI_FONT_SIZE, "normal"),
            "TkHeadingFont": (UI_FONT_FAMILY, UI_FONT_SIZE, "bold"),
            "TkCaptionFont": (UI_FONT_FAMILY, UI_FONT_SMALL, "normal"),
            "TkFixedFont": (UI_MONO_FAMILY, UI_MONO_SIZE, "normal"),
            "SunValleyBodyFont": (UI_FONT_FAMILY, UI_FONT_SIZE, "normal"),
            "SunValleyBodyStrongFont": (UI_FONT_FAMILY, UI_FONT_SIZE, "bold"),
            "SunValleyBodyLargeFont": (UI_FONT_FAMILY, UI_FONT_HEAD, "bold"),
            "SunValleyCaptionFont": (UI_FONT_FAMILY, UI_FONT_SMALL, "normal"),
        }
        for fname, (fam, sz, wt) in font_overrides.items():
            try:
                tkfont.nametofont(fname).configure(family=fam, size=sz, weight=wt)
            except Exception:
                pass

        # Crisp, high-legibility typography & balanced spacing across all controls
        style.configure(".", font=(UI_FONT_FAMILY, UI_FONT_SIZE))
        style.configure("TLabel", font=(UI_FONT_FAMILY, UI_FONT_SIZE))
        style.configure("Muted.TLabel", font=(UI_FONT_FAMILY, UI_FONT_SMALL), foreground=UI_FG_MUTED)
        style.configure("Card.TFrame", background=UI_SURFACE)
        style.configure("Card.TLabel", background=UI_SURFACE, foreground=UI_FG, font=(UI_FONT_FAMILY, UI_FONT_SIZE))
        style.configure("CardMuted.TLabel", background=UI_SURFACE, foreground=UI_FG_MUTED, font=(UI_FONT_FAMILY, UI_FONT_SMALL))
        style.configure("CardBest.TLabel", background=UI_SURFACE, foreground=UI_BEST_MOVE, font=(UI_FONT_FAMILY, UI_FONT_HEAD, "bold"))
        style.configure("CardScore.TLabel", background=UI_SURFACE, foreground=UI_FG, font=(UI_FONT_FAMILY, UI_FONT_HEAD, "bold"))
        style.configure("CardMeta.TLabel", background=UI_SURFACE, foreground=UI_FG_MUTED, font=(UI_MONO_FAMILY, UI_MONO_SMALL))
        style.configure("CardPV.TLabel", background=UI_SURFACE, foreground="#D1D5DB", font=(UI_MONO_FAMILY, UI_MONO_SIZE))
        style.configure("HeaderBadge.TLabel", background=UI_SURFACE_ALT, foreground=UI_ACCENT, font=(UI_FONT_FAMILY, UI_FONT_SMALL, "bold"), padding=(8, 2))
        style.configure("TNotebook.Tab", font=(UI_FONT_FAMILY, UI_FONT_SIZE, "bold"), padding=(12, 5))
        style.configure("TButton", font=(UI_FONT_FAMILY, UI_FONT_SIZE), padding=(8, 4))
        style.configure("Accent.TButton", font=(UI_FONT_FAMILY, UI_FONT_SIZE, "bold"), padding=(10, 5))
        style.configure("Tool.TButton", font=(UI_FONT_FAMILY, UI_FONT_SMALL), padding=(6, 3))
        style.configure("TRadiobutton", font=(UI_FONT_FAMILY, UI_FONT_SIZE), padding=(3, 1))
        style.configure("TCheckbutton", font=(UI_FONT_FAMILY, UI_FONT_SIZE), padding=(3, 1))
        style.configure("TEntry", font=(UI_FONT_FAMILY, UI_FONT_SIZE))
        style.configure("TCombobox", font=(UI_FONT_FAMILY, UI_FONT_SIZE))
        if HAS_SV_TTK:
            style.configure("Switch.TCheckbutton", font=(UI_FONT_FAMILY, UI_FONT_SIZE))

        # Style Combobox dropdown listbox in dark colors & matching crisp font on Windows
        self.option_add("*TCombobox*Listbox.font", (UI_FONT_FAMILY, UI_FONT_SIZE))
        self.option_add("*TCombobox*Listbox.background", UI_SURFACE_ALT)
        self.option_add("*TCombobox*Listbox.foreground", UI_FG)
        self.option_add("*TCombobox*Listbox.selectBackground", "#2F60D8")
        self.option_add("*TCombobox*Listbox.selectForeground", "#FFFFFF")

    def _create_ui(self):
        switch_style = "Switch.TCheckbutton" if HAS_SV_TTK else "TCheckbutton"
        accent_style = "Accent.TButton"

        # 0. Compact Header Bar (Status + Engine Badge + Always-on-Top Pin)
        header_bar = ttk.Frame(self, padding=(10, 6, 10, 2))
        header_bar.pack(fill="x")

        self.lbl_status = ttk.Label(
            header_bar,
            text="狀態: 引擎熱機中...",
            font=(UI_FONT_FAMILY, UI_FONT_SIZE, "bold"),
            foreground=UI_STATUS_BUSY,
        )
        self.lbl_status.pack(side="left", fill="x", expand=True)

        self.lbl_engine_badge = ttk.Label(
            header_bar,
            text=_short_engine_label(self.engine_backend_var.get()),
            style="HeaderBadge.TLabel",
            foreground=UI_ACCENT,
        )
        self.lbl_engine_badge.pack(side="right", padx=(6, 0))
        ToolTip(self.lbl_engine_badge, "目前使用之引擎後端（可至「引擎」分頁切換）")

        self.always_on_top_var = tk.BooleanVar(value=True)
        chk_top = ttk.Checkbutton(
            header_bar,
            text="📌 置頂",
            variable=self.always_on_top_var,
            command=self.toggle_topmost,
        )
        chk_top.pack(side="right", padx=(6, 0))
        ToolTip(chk_top, "維持視窗永遠顯示在最上層 (Always on Top)")

        # 1. Compact 4-Tab Notebook (Auto | Manual | Engine | Console)
        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill="x", padx=10, pady=(2, 4))
        self.notebook.bind("<<NotebookTabChanged>>", self.on_tab_changed)

        # --- Tab 0: Auto Capture (High-frequency game controls only) ---
        self.tab_auto = ttk.Frame(self.notebook, padding=(10, 6, 10, 6))
        self.notebook.add(self.tab_auto, text="自動")
        self.tab_auto.columnconfigure(0, weight=1)

        # Row 0: Side to Move + My Color side-by-side
        row_sides = ttk.Frame(self.tab_auto)
        row_sides.grid(row=0, column=0, sticky="ew", pady=(0, 3))

        ttk.Label(row_sides, text="輪到:").pack(side="left")
        self.side_var = tk.StringVar(value="w")
        ttk.Radiobutton(
            row_sides, text="白", variable=self.side_var, value="w",
            command=self._on_side_radio_changed,
        ).pack(side="left", padx=(3, 2))
        ttk.Radiobutton(
            row_sides, text="黑", variable=self.side_var, value="b",
            command=self._on_side_radio_changed,
        ).pack(side="left", padx=(0, 12))

        ttk.Separator(row_sides, orient="vertical").pack(side="left", fill="y", padx=(0, 12), pady=2)

        ttk.Label(row_sides, text="我方:").pack(side="left")
        self.my_color_var = tk.StringVar(value="w")
        ttk.Radiobutton(
            row_sides, text="白", variable=self.my_color_var, value="w",
            command=self._on_my_color_changed,
        ).pack(side="left", padx=(3, 2))
        ttk.Radiobutton(
            row_sides, text="黑", variable=self.my_color_var, value="b",
            command=self._on_my_color_changed,
        ).pack(side="left")

        # Row 1: Auto-detect rights & orientation (+ collapsible manual Castling/EP row)
        self.auto_detect_var = tk.BooleanVar(value=True)
        chk_auto = ttk.Checkbutton(
            self.tab_auto,
            text="自動偵測易位權與視角",
            variable=self.auto_detect_var,
            command=self._sync_manual_rights_visibility,
        )
        chk_auto.grid(row=1, column=0, sticky="w", pady=2)
        ToolTip(chk_auto, "自動推斷王車易位權、吃過路兵與開局黑白視角；\n取消勾選可手動覆寫易位權與過路兵格。")

        self.manual_rights_frame = ttk.Frame(self.tab_auto)
        ttk.Label(self.manual_rights_frame, text="易位:").pack(side="left")
        self.castling_var = tk.StringVar(value="KQkq")
        castling_choices = ["KQkq", "KQ", "kq", "K", "Q", "k", "q", "Kk", "Kq", "Qk", "Qq", "KQk", "KQq", "Kkq", "Qkq", "-"]
        cb_castling = ttk.Combobox(self.manual_rights_frame, textvariable=self.castling_var, values=castling_choices, width=7)
        cb_castling.pack(side="left", padx=(4, 12))
        ToolTip(cb_castling, "手動覆寫王車易位權 (例如: KQkq, -)")

        ttk.Label(self.manual_rights_frame, text="過路兵:").pack(side="left")
        self.ep_var = tk.StringVar(value="-")
        ep_choices = ["-", "a3", "b3", "c3", "d3", "e3", "f3", "g3", "h3", "a6", "b6", "c6", "d6", "e6", "f6", "g6", "h6"]
        cb_ep = ttk.Combobox(self.manual_rights_frame, textvariable=self.ep_var, values=ep_choices, width=5, state="readonly")
        cb_ep.pack(side="left", padx=(4, 0))
        ToolTip(cb_ep, "手動覆寫吃過路兵目標格 (例如: e3, -)")
        # Hidden by default when auto_detect_var is True

        # Row 3: Auto-Play Switch + Fixed / Self-Play
        auto_play_frame = ttk.Frame(self.tab_auto)
        auto_play_frame.grid(row=3, column=0, sticky="ew", pady=2)

        self.auto_play_var = tk.BooleanVar(value=False)
        chk_autoplay = ttk.Checkbutton(
            auto_play_frame,
            text="自動下棋",
            variable=self.auto_play_var,
            command=self.on_toggle_auto_play,
            style=switch_style,
        )
        chk_autoplay.pack(side="left")
        ToolTip(chk_autoplay, "自動在螢幕上點擊滑鼠下棋 (Auto-click best move)")

        ttk.Radiobutton(
            auto_play_frame, text="固定方", variable=self.autoplay_mode_var,
            value="fixed", command=self.on_autoplay_mode_changed,
        ).pack(side="left", padx=(12, 2))
        ttk.Radiobutton(
            auto_play_frame, text="自己對戰", variable=self.autoplay_mode_var,
            value="self", command=self.on_autoplay_mode_changed,
        ).pack(side="left", padx=(2, 0))

        # Row 4: Auto-Detect Opponent Switch
        self.auto_detect_opponent_var = tk.BooleanVar(value=False)
        chk_autodetect_opp = ttk.Checkbutton(
            self.tab_auto,
            text="自動偵測對手落子",
            variable=self.auto_detect_opponent_var,
            command=self.on_toggle_auto_detect_opponent,
            style=switch_style,
        )
        chk_autodetect_opp.grid(row=4, column=0, sticky="w", pady=2)
        ToolTip(chk_autodetect_opp, "推薦步顯示後自動偵測我方與對手落子，輪到我方時自動啟動分析")

        # Row 5: Board Location & Calibration
        calib_frame = ttk.Frame(self.tab_auto)
        calib_frame.grid(row=5, column=0, sticky="ew", pady=(4, 0))
        self.btn_redetect = ttk.Button(calib_frame, text="🎯 重新定位棋盤", command=self.redetect_board_now)
        self.btn_redetect.pack(side="left", fill="x", expand=True, padx=(0, 4))
        ToolTip(self.btn_redetect, "移動或捲動網頁視窗後，一鍵重新自動搜尋 8x8 棋盤格網")

        self.btn_calibrate = ttk.Button(calib_frame, text="🔍 手動校正", command=self.open_calibration_window)
        self.btn_calibrate.pack(side="left", fill="x", expand=True, padx=(4, 0))
        ToolTip(self.btn_calibrate, "開啟螢幕截圖預覽並手動微調四個棋盤角點")

        # --- Tab 1: Manual Analysis Mode ---
        self.tab_manual = ttk.Frame(self.notebook, padding=(10, 6, 10, 6))
        self.notebook.add(self.tab_manual, text="手動")
        self.tab_manual.columnconfigure(0, weight=1)

        fen_row = ttk.Frame(self.tab_manual)
        fen_row.grid(row=0, column=0, sticky="ew", pady=(0, 6))
        ttk.Label(fen_row, text="FEN:").pack(side="left", padx=(0, 6))
        self.manual_fen_var = tk.StringVar(value=chess.STARTING_FEN)
        self.entry_manual_fen = ttk.Entry(fen_row, textvariable=self.manual_fen_var)
        self.entry_manual_fen.pack(side="left", fill="x", expand=True, padx=(0, 6))
        self.entry_manual_fen.bind("<Return>", lambda e: self.load_manual_fen())
        ttk.Button(fen_row, text="載入", width=6, command=self.load_manual_fen).pack(side="right")

        manual_btn_row = ttk.Frame(self.tab_manual)
        manual_btn_row.grid(row=1, column=0, sticky="ew", pady=(0, 6))
        ttk.Button(manual_btn_row, text="↺ 起始盤面", command=self.reset_manual_board).pack(side="left", fill="x", expand=True, padx=(0, 3))
        ttk.Button(manual_btn_row, text="✕ 清空棋盤", command=self.clear_manual_board).pack(side="left", fill="x", expand=True, padx=3)
        ttk.Button(manual_btn_row, text="⇅ 翻轉視角", command=self.flip_board).pack(side="left", fill="x", expand=True, padx=(3, 0))

        self.live_eval_var = tk.BooleanVar(value=True)
        chk_live = ttk.Checkbutton(
            self.tab_manual,
            text="落子自動即時分析",
            variable=self.live_eval_var,
            style=switch_style,
        )
        chk_live.grid(row=2, column=0, sticky="w", pady=2)
        ToolTip(chk_live, "在手動分析模式下，每次移動棋子後立即自動開始分析")

        ttk.Label(
            self.tab_manual,
            text="快捷鍵：← 悔棋 · → 重做 · Space 開始/停止（引擎參數請至「引擎」分頁調整）",
            style="Muted.TLabel",
            wraplength=560,
        ).grid(row=3, column=0, sticky="w", pady=(6, 0))

        # --- Tab 2: Shared Engine & Recognition Settings ---
        self.tab_engine = ttk.Frame(self.notebook, padding=(10, 6, 10, 6))
        self.notebook.add(self.tab_engine, text="引擎")
        self.tab_engine.columnconfigure(1, weight=1)

        # Row 0: Engine Backend
        ttk.Label(self.tab_engine, text="引擎後端:").grid(row=0, column=0, sticky="w", pady=(0, 4), padx=(0, 8))
        cb_engine = ttk.Combobox(
            self.tab_engine,
            textvariable=self.engine_backend_var,
            values=ENGINE_BACKEND_CHOICES,
            state="readonly",
        )
        cb_engine.grid(row=0, column=1, sticky="ew", pady=(0, 4))
        cb_engine.bind("<<ComboboxSelected>>", self.on_engine_backend_changed)
        ToolTip(cb_engine, "切換 C++ 原生引擎（HCE / AVX2 NNUE，秒開無 JIT）或 Python/Numba 引擎")

        # Row 1: Consolidated single-row Search Limit Mode (Time / Fixed Depth / Nodes)
        ttk.Label(self.tab_engine, text="搜尋限制:").grid(row=1, column=0, sticky="w", pady=3, padx=(0, 8))
        limit_row = ttk.Frame(self.tab_engine)
        limit_row.grid(row=1, column=1, sticky="ew", pady=3)

        self.time_var = tk.StringVar(value="10")
        self.limit_by_nodes_var = tk.BooleanVar(value=False)
        self.nodes_limit_var = tk.StringVar(value="100000")
        self.limit_by_depth_var = tk.BooleanVar(value=False)
        self.depth_limit_var = tk.StringVar(value="12")
        self.search_limit_mode_var = tk.StringVar(value="time")

        def _select_limit_mode(mode: str):
            self.search_limit_mode_var.set(mode)
            if mode == "depth":
                self.limit_by_depth_var.set(True)
                self.on_toggle_limit_depth()
            elif mode == "nodes":
                self.limit_by_nodes_var.set(True)
                self.on_toggle_limit_nodes()
            else:
                self.limit_by_depth_var.set(False)
                self.limit_by_nodes_var.set(False)
                self._sync_search_limit_widgets()
                self._refresh_ui_snapshot()

        ttk.Radiobutton(
            limit_row, text="時間", variable=self.search_limit_mode_var, value="time",
            command=lambda: _select_limit_mode("time"),
        ).pack(side="left", padx=(0, 1))
        ttk.Radiobutton(
            limit_row, text="深度", variable=self.search_limit_mode_var, value="depth",
            command=lambda: _select_limit_mode("depth"),
        ).pack(side="left", padx=1)
        ttk.Radiobutton(
            limit_row, text="節點", variable=self.search_limit_mode_var, value="nodes",
            command=lambda: _select_limit_mode("nodes"),
        ).pack(side="left", padx=(1, 6))

        self.limit_value_holder = ttk.Frame(limit_row)
        self.limit_value_holder.pack(side="left", fill="x", expand=True)

        self.cb_time_limit = ttk.Combobox(
            self.limit_value_holder,
            textvariable=self.time_var,
            values=["0.5", "1", "2", "5", "10", "30", "60"],
            width=5,
        )
        self.cb_time_limit.bind("<<ComboboxSelected>>", self._refresh_ui_snapshot)
        self.cb_time_limit.bind("<FocusOut>", self._refresh_ui_snapshot)
        ToolTip(self.cb_time_limit, "單步思考時間上限（秒）")

        self.cb_depth_limit = ttk.Combobox(
            self.limit_value_holder,
            textvariable=self.depth_limit_var,
            values=["4", "6", "8", "10", "12", "14", "16", "18", "20", "24"],
            width=5,
        )
        self.cb_depth_limit.bind("<<ComboboxSelected>>", self._refresh_ui_snapshot)
        self.cb_depth_limit.bind("<FocusOut>", self._refresh_ui_snapshot)
        ToolTip(self.cb_depth_limit, "固定搜尋深度 (1..128，可直接輸入數字)")

        self.entry_nodes_limit = ttk.Entry(
            self.limit_value_holder,
            textvariable=self.nodes_limit_var,
            width=8,
        )
        self.entry_nodes_limit.bind("<FocusOut>", self._refresh_ui_snapshot)
        ToolTip(self.entry_nodes_limit, "搜尋節點數上限 (預設 100000)")

        self.lbl_limit_unit = ttk.Label(self.limit_value_holder, text="秒", style="Muted.TLabel")
        self._sync_search_limit_widgets()

        # Row 2: Threads + MultiPV side-by-side
        ttk.Label(self.tab_engine, text="搜尋核心:").grid(row=2, column=0, sticky="w", pady=3, padx=(0, 8))
        perf_row = ttk.Frame(self.tab_engine)
        perf_row.grid(row=2, column=1, sticky="ew", pady=3)

        ttk.Label(perf_row, text="執行緒").pack(side="left", padx=(0, 4))
        cb_threads = ttk.Combobox(
            perf_row,
            textvariable=self.threads_var,
            values=["1", "2", "4", "6", "8", "12", "16"],
            width=4,
            state="readonly",
        )
        cb_threads.pack(side="left", padx=(0, 12))
        cb_threads.bind("<<ComboboxSelected>>", self.on_threads_changed)
        ToolTip(cb_threads, "Lazy SMP 多核心平行搜尋執行緒數 (CPU Threads)")

        ttk.Label(perf_row, text="MultiPV").pack(side="left", padx=(0, 4))
        cb_multipv = ttk.Combobox(
            perf_row,
            textvariable=self.multipv_var,
            values=["1", "2", "3", "4", "5", "6", "8", "10"],
            width=4,
        )
        cb_multipv.pack(side="left")
        cb_multipv.bind("<<ComboboxSelected>>", self.on_multipv_changed)
        cb_multipv.bind("<FocusOut>", self.on_multipv_changed)
        ToolTip(cb_multipv, "同時分析前 K 條最佳變例 (1..256；>1 時跳過開局書並顯示多條主線)")

        # Row 3: Opening Book Switch
        chk_book = ttk.Checkbutton(
            self.tab_engine,
            text="使用 Polyglot 開局書",
            variable=self.use_book_var,
            command=self.on_toggle_book,
            style=switch_style,
        )
        chk_book.grid(row=3, column=0, columnspan=2, sticky="w", pady=3)
        ToolTip(chk_book, "開啟時在開局階段直接查閱 Polyglot 開局書快速出子")

        # Row 4: Piece Recognition Mode + Learn
        ttk.Label(self.tab_engine, text="辨識模式:").grid(row=4, column=0, sticky="w", pady=(3, 0), padx=(0, 8))
        recog_row = ttk.Frame(self.tab_engine)
        recog_row.grid(row=4, column=1, sticky="ew", pady=(3, 0))

        self.piece_style_var = tk.StringVar(value="Universal (AI)")
        cb_style = ttk.Combobox(
            recog_row,
            textvariable=self.piece_style_var,
            values=["Universal (AI)", "Default", "Custom"],
            width=14,
            state="readonly",
        )
        cb_style.pack(side="left", fill="x", expand=True, padx=(0, 6))
        cb_style.bind("<<ComboboxSelected>>", self.on_piece_style_selected)
        ToolTip(cb_style, "Universal (AI): 跨網站通用 CNN 免學習辨識\nDefault/Custom: 傳統圖示模板匹配")

        self.btn_learn = ttk.Button(recog_row, text="學習樣式", command=self.learn_piece_style, width=9)
        self.btn_learn.pack(side="right")
        ToolTip(self.btn_learn, "遇到特殊造型棋子時，設為起始盤面點此一鍵擷取自訂模板")

        # --- Tab 3: Diagnostic Log Console ---
        self.tab_console = ttk.Frame(self.notebook, padding=(10, 6, 10, 6))
        self.notebook.add(self.tab_console, text="日誌")

        console_frame = ttk.Frame(self.tab_console)
        console_frame.pack(fill="both", expand=True)
        self.console_text = tk.Text(
            console_frame,
            height=6,
            width=46,
            state="disabled",
            wrap="word",
            font=(UI_MONO_FAMILY, UI_MONO_SIZE),
            bg="#141416",
            fg="#D4D4D8",
            insertbackground=UI_FG,
            relief="flat",
            borderwidth=0,
            highlightthickness=1,
            highlightbackground=UI_BORDER,
        )
        self.console_text.pack(side="left", fill="both", expand=True)
        sb = ttk.Scrollbar(console_frame, orient="vertical", command=self.console_text.yview)
        sb.pack(side="right", fill="y")
        self.console_text.configure(yscrollcommand=sb.set)

        console_btns = ttk.Frame(self.tab_console)
        console_btns.pack(fill="x", pady=(6, 0))
        self.btn_open_logs = ttk.Button(console_btns, text="📂 開啟日誌夾", command=self.open_log_folder)
        self.btn_open_logs.pack(side="left", fill="x", expand=True, padx=(0, 4))
        self.btn_copy_pgn = ttk.Button(console_btns, text="📋 複製 PGN", command=self.copy_pgn_to_clipboard)
        self.btn_copy_pgn.pack(side="left", fill="x", expand=True, padx=(4, 0))

        # 2. Primary Action Bar
        btn_frame = ttk.Frame(self, padding=(10, 2, 10, 4))
        btn_frame.pack(fill="x")

        self.btn_analyze = ttk.Button(
            btn_frame, text="▶ 開始分析", command=self.start_analysis_thread, style=accent_style
        )
        self.btn_analyze.pack(side="left", fill="x", expand=True, padx=(0, 4))
        ToolTip(self.btn_analyze, "開始分析目前盤面 (快速鍵: Enter)")

        self.btn_stop = ttk.Button(btn_frame, text="⏹ 停止", command=self.stop_analysis, state="disabled")
        self.btn_stop.pack(side="left", fill="x", expand=True, padx=4)
        ToolTip(self.btn_stop, "停止搜尋與自動偵測 (快速鍵: Esc)")

        self.btn_new_game = ttk.Button(btn_frame, text="🔄 新遊戲", command=self.new_game)
        self.btn_new_game.pack(side="left", fill="x", expand=True, padx=(4, 0))
        ToolTip(self.btn_new_game, "重置引擎快取並開始新對局 (快速鍵: Ctrl+N)")

        # 3. Compact Elevated Analysis Card
        card_outer = tk.Frame(self, bg=UI_BORDER, bd=0, highlightthickness=0)
        card_outer.pack(fill="x", padx=10, pady=(0, 6))
        info_frame = ttk.Frame(card_outer, style="Card.TFrame", padding=(10, 7))
        info_frame.pack(fill="x", padx=1, pady=1)

        top_info = ttk.Frame(info_frame, style="Card.TFrame")
        top_info.pack(fill="x")

        self.lbl_bestmove = ttk.Label(
            top_info, text="最佳著法: --", style="CardBest.TLabel", foreground=UI_BEST_MOVE
        )
        self.lbl_bestmove.pack(side="left", padx=(0, 10))

        self.lbl_score = ttk.Label(
            top_info, text="評分: --", style="CardScore.TLabel", foreground=UI_FG
        )
        self.lbl_score.pack(side="left", padx=(0, 8))

        self.lbl_depth_meta = ttk.Label(
            top_info, text="", style="CardMeta.TLabel", foreground=UI_FG_MUTED
        )
        self.lbl_depth_meta.pack(side="right")

        self.lbl_pv = ttk.Label(
            info_frame, text="PV: --", style="CardPV.TLabel", foreground="#D1D5DB", wraplength=560
        )
        self.lbl_pv.pack(anchor="w", fill="x", pady=(4, 0))
        info_frame.bind(
            "<Configure>",
            lambda e: self.lbl_pv.config(wraplength=max(260, e.width - 24)),
        )

        self.txt_multipv = tk.Text(
            info_frame,
            height=3,
            state="disabled",
            wrap="none",
            font=(UI_MONO_FAMILY, UI_MONO_SIZE),
            bg="#18181B",
            fg="#E5E7EB",
            relief="flat",
            borderwidth=0,
            highlightthickness=1,
            highlightbackground=UI_BORDER,
        )
        self._multipv_visible = False

        # 4. Golden Visual Zone: Centered Eval Bar + Chessboard Pair + Compact Board Toolbar
        board_container = ttk.Frame(self, padding=(10, 0, 10, 4))
        board_container.pack(fill="both", expand=True)

        # Pack bottom toolbar FIRST so it is never pushed off-screen when resizing
        board_toolbar = ttk.Frame(board_container, padding=(0, 6, 0, 2))
        board_toolbar.pack(side="bottom", fill="x")

        self.btn_tool_undo = ttk.Button(
            board_toolbar, text="◀ 悔棋", style="Tool.TButton", command=self.manual_undo, state="disabled"
        )
        self.btn_tool_undo.pack(side="left", fill="x", expand=True, padx=(0, 3))
        ToolTip(self.btn_tool_undo, "手動模式：回到上一步 (←)")

        self.btn_tool_redo = ttk.Button(
            board_toolbar, text="▶ 重做", style="Tool.TButton", command=self.manual_redo, state="disabled"
        )
        self.btn_tool_redo.pack(side="left", fill="x", expand=True, padx=3)
        ToolTip(self.btn_tool_redo, "手動模式：前進下一步 (→)")

        self.btn_tool_flip = ttk.Button(
            board_toolbar, text="⇅ 翻轉", style="Tool.TButton", command=self.flip_board
        )
        self.btn_tool_flip.pack(side="left", fill="x", expand=True, padx=3)
        ToolTip(self.btn_tool_flip, "切換白方／黑方棋盤視角")

        self.btn_tool_pgn = ttk.Button(
            board_toolbar, text="📋 複製 PGN", style="Tool.TButton", command=self.copy_pgn_to_clipboard
        )
        self.btn_tool_pgn.pack(side="left", fill="x", expand=True, padx=(3, 0))
        ToolTip(self.btn_tool_pgn, "複製目前對局 PGN 到剪貼簿")

        self.board_stage = ttk.Frame(board_container)
        self.board_stage.pack(side="top", fill="both", expand=True)

        self.board_pair = ttk.Frame(self.board_stage)
        self.board_pair.place(relx=0.5, rely=0.5, anchor="center")

        self.eval_bar_width = int(round(26 * self._dpi_scale))
        self.canvas_size = 360
        self.square_size = self.canvas_size // 8
        self.load_piece_images()

        self.eval_canvas = tk.Canvas(
            self.board_pair,
            width=self.eval_bar_width,
            height=self.canvas_size,
            bg=UI_BG,
            bd=0,
            highlightthickness=0,
        )
        self.eval_canvas.pack(side="left", padx=(0, 8))

        self.canvas = tk.Canvas(
            self.board_pair,
            width=self.canvas_size,
            height=self.canvas_size,
            bg=UI_BG,
            bd=0,
            highlightthickness=0,
        )
        self.canvas.pack(side="left")
        self.board_stage.bind("<Configure>", self.on_board_stage_resize)

        # Global Shortcuts (guarded against hijacking text Entry / Combobox widgets)
        self.bind('<Return>', self._on_return_shortcut)
        self.bind('<Escape>', self._on_escape_shortcut)
        self.bind('<Control-n>', lambda e: self.new_game())

        self.draw_board()
        self.draw_eval_bar()

    def _sync_manual_rights_visibility(self):
        frame = self.__dict__.get("manual_rights_frame")
        if frame is None:
            return
        if self.auto_detect_var.get():
            frame.grid_forget()
        else:
            frame.grid(row=2, column=0, sticky="ew", pady=(1, 3))

    def _sync_search_limit_widgets(self):
        d = self.__dict__
        if d.get("limit_value_holder") is None:
            return
        mode = self.search_limit_mode_var.get()
        for w in (d.get("cb_time_limit"), d.get("cb_depth_limit"), d.get("entry_nodes_limit"), d.get("lbl_limit_unit")):
            if w is not None:
                w.pack_forget()
        if mode == "depth":
            d["cb_depth_limit"].pack(side="left")
            d["lbl_limit_unit"].config(text="層")
            d["lbl_limit_unit"].pack(side="left", padx=(4, 0))
        elif mode == "nodes":
            d["entry_nodes_limit"].pack(side="left")
            d["lbl_limit_unit"].config(text="節點")
            d["lbl_limit_unit"].pack(side="left", padx=(4, 0))
        else:
            d["cb_time_limit"].pack(side="left")
            d["lbl_limit_unit"].config(text="秒")
            d["lbl_limit_unit"].pack(side="left", padx=(4, 0))

    def _on_my_color_changed(self):
        self.draw_board()
        self.draw_eval_bar()

    def _set_depth_meta(self, text: str):
        lbl = self.__dict__.get("lbl_depth_meta")
        if lbl is not None:
            try:
                lbl.config(text=text)
            except Exception:
                pass

    def _reset_eval_bar(self):
        self._eval_white_cp = 0.0
        self._eval_white_mate = None
        self._eval_has_score = False
        self.draw_eval_bar()

    def _update_eval_bar_from_uci(self, score_type: str, score_val: str):
        try:
            raw_v = int(score_val)
        except Exception:
            return
        sign = 1 if self.board.turn == chess.WHITE else -1
        if score_type == "cp":
            self._eval_white_cp = float(raw_v * sign)
            self._eval_white_mate = None
        else:
            self._eval_white_mate = raw_v * sign
        self._eval_has_score = True
        self.draw_eval_bar()

    def draw_eval_bar(self):
        ec = self.__dict__.get("eval_canvas")
        if ec is None:
            return
        try:
            ec.delete("all")
            w = max(ec.winfo_width(), self.__dict__.get("eval_bar_width", 24))
            board_px = self.square_size * 8
            if board_px < 40:
                board_px = max(40, self.canvas_size)
            if self.__dict__.get("board_pair") is not None:
                offset_y = 0
            else:
                canvas = self.__dict__.get("canvas")
                ch = canvas.winfo_height() if (canvas is not None and canvas.winfo_height() >= 10) else self.canvas_size
                offset_y = max(0, (ch - board_px) // 2)
            y_top = offset_y
            y_bot = offset_y + board_px

            # Compute White share in [0.04, 0.96] (or near-full on mate)
            mate = self.__dict__.get("_eval_white_mate")
            has_score = bool(self.__dict__.get("_eval_has_score", False))
            if not has_score:
                white_frac = 0.5
                label_txt = "0.0"
                white_winning = True
            elif mate is not None:
                white_winning = mate > 0
                white_frac = 0.985 if white_winning else 0.015
                label_txt = f"M{abs(mate)}"
            else:
                cp = float(self.__dict__.get("_eval_white_cp", 0.0))
                white_winning = cp >= 0.0
                # Smooth logistic mapping: ±350 cp ≈ 73%
                prob = 1.0 / (1.0 + math.exp(-max(-3000.0, min(3000.0, cp)) / 350.0))
                white_frac = max(0.04, min(0.96, prob))
                pawns = abs(cp) / 100.0
                label_txt = f"{pawns:.1f}" if pawns < 10.0 else f"{int(round(pawns))}"

            is_flipped = (self.my_color_var.get() == 'b')
            # When White is at bottom (normal): White grows up from bottom; Black occupies top
            # When Black is at bottom (flipped): White grows down from top; Black occupies bottom
            white_col = "#EAEAE6"
            black_col = "#323238"

            if not is_flipped:
                split_y = int(round(y_bot - board_px * white_frac))
                ec.create_rectangle(1, y_top, w - 1, split_y, fill=black_col, outline="")
                ec.create_rectangle(1, split_y, w - 1, y_bot, fill=white_col, outline="")
                txt_at_bottom = white_winning
            else:
                split_y = int(round(y_top + board_px * white_frac))
                ec.create_rectangle(1, y_top, w - 1, split_y, fill=white_col, outline="")
                ec.create_rectangle(1, split_y, w - 1, y_bot, fill=black_col, outline="")
                txt_at_bottom = not white_winning

            # Subtle border & 50% center tick
            ec.create_rectangle(1, y_top, w - 1, y_bot, fill="", outline=UI_BORDER, width=1)
            mid_y = (y_top + y_bot) // 2
            ec.create_line(1, mid_y, w - 1, mid_y, fill="#6B7280", width=1)

            # Score micro-label at the winning side's end
            if has_score:
                txt_fg = "#18181B" if white_winning else "#F3F4F6"
                txt_y = (y_bot - 12) if txt_at_bottom else (y_top + 12)
                ec.create_text(
                    w // 2, txt_y, text=label_txt, fill=txt_fg,
                    font=(UI_MONO_FAMILY, UI_MONO_SMALL, "bold"),
                )
        except Exception:
            pass

    def _sync_board_toolbar_state(self):
        d = self.__dict__
        is_manual = (self._get_effective_board_tab() == 1)
        undo_btn = d.get("btn_tool_undo")
        redo_btn = d.get("btn_tool_redo")
        if undo_btn is not None:
            try:
                can_undo = is_manual and bool(self.board.move_stack)
                undo_btn.config(state="normal" if can_undo else "disabled")
            except Exception:
                pass
        if redo_btn is not None:
            try:
                can_redo = is_manual and bool(self.redo_stack)
                redo_btn.config(state="normal" if can_redo else "disabled")
            except Exception:
                pass

    def _on_return_shortcut(self, event=None):
        if self._is_text_input_focused():
            return
        self.start_analysis_thread()

    def _on_escape_shortcut(self, event=None):
        self.canvas.focus_set()
        self.stop_analysis()

    def _on_side_radio_changed(self):
        self.board.turn = (chess.WHITE if self.side_var.get() == 'w' else chess.BLACK)
        self._refresh_ui_snapshot()

    def _cancel_auto_detect(self):
        self.auto_detecting_opponent = False
        self._auto_detect_token = self.__dict__.get("_auto_detect_token", 0) + 1

    def on_toggle_limit_depth(self):
        d = self.__dict__
        depth_var = d.get("limit_by_depth_var")
        nodes_var = d.get("limit_by_nodes_var")
        if depth_var is not None and depth_var.get():
            if nodes_var is not None and nodes_var.get():
                nodes_var.set(False)
            if d.get("search_limit_mode_var") is not None:
                d["search_limit_mode_var"].set("depth")
        elif d.get("search_limit_mode_var") is not None and not (nodes_var is not None and nodes_var.get()):
            d["search_limit_mode_var"].set("time")
        self._sync_search_limit_widgets()
        self._refresh_ui_snapshot()

    def on_toggle_limit_nodes(self):
        d = self.__dict__
        depth_var = d.get("limit_by_depth_var")
        nodes_var = d.get("limit_by_nodes_var")
        if nodes_var is not None and nodes_var.get():
            if depth_var is not None and depth_var.get():
                depth_var.set(False)
            if d.get("search_limit_mode_var") is not None:
                d["search_limit_mode_var"].set("nodes")
        elif d.get("search_limit_mode_var") is not None and not (depth_var is not None and depth_var.get()):
            d["search_limit_mode_var"].set("time")
        self._sync_search_limit_widgets()
        self._refresh_ui_snapshot()

    def on_toggle_auto_play(self):
        if self.auto_play_var.get() and self.autoplay_mode_var.get() == "fixed":
            # In Fixed Auto-Play, users almost always want continuous play across opponent replies
            if not self.auto_detect_opponent_var.get():
                self.auto_detect_opponent_var.set(True)

    def on_autoplay_mode_changed(self):
        if self.autoplay_mode_var.get() == "self":
            # Selecting Self-Play radio button automatically enables Auto-Play
            if not self.auto_play_var.get():
                self.auto_play_var.set(True)

    def on_toggle_auto_detect_opponent(self):
        """Starts or stops background turn monitoring immediately when toggled."""
        if not self.auto_detect_opponent_var.get():
            self._cancel_auto_detect()
            if not self.analyzing and not self.warming_up:
                self.lbl_status.config(text="狀態: 準備就緒", foreground=UI_STATUS_READY)
            return

        if self.warming_up or self.analyzing:
            return
        try:
            if self.notebook.index("current") != 0:
                return
        except Exception:
            pass

        if self.autoplay_mode_var.get() == "fixed":
            if self.side_var.get() != self.my_color_var.get():
                if not self.auto_detecting_opponent:
                    threading.Thread(target=self._auto_detect_loop, daemon=True).start()
            elif self.best_move_arrow is not None and not self.auto_play_var.get():
                # Recommendation already shown for our turn -> wait for our move then opponent's
                if not self.auto_detecting_opponent:
                    threading.Thread(target=self._auto_detect_manual_play_loop, daemon=True).start()

    def toggle_topmost(self):
        self.attributes('-topmost', self.always_on_top_var.get())

    def on_toggle_book(self):
        val = self.use_book_var.get()
        if hasattr(self, "engine"):
            self.engine.send_command(f"setoption name OwnBook value {'true' if val else 'false'}")
        print(f"[INFO] 開局書設定為 (OwnBook set to): {val}")

    def _resolve_engine_launch(self, log_info: bool = True):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        backend = self.engine_backend_var.get()
        eng_path, init_commands, note = _resolve_backend_launch(backend, script_dir)
        if log_info and note:
            print(f"[INFO] 引擎後端設定: {note}")
        return eng_path, init_commands

    def _resolve_engine_path(self) -> str:
        eng_path, _ = self._resolve_engine_launch(log_info=False)
        return eng_path

    def on_engine_backend_changed(self, event=None):
        if self.analyzing:
            self.stop_analysis()
        if hasattr(self, "engine") and self.engine is not None:
            self.engine.quit_engine()
        self.warming_up = True
        self.lbl_status.config(text="狀態: 正在切換引擎...", foreground=UI_STATUS_BUSY)
        if self.__dict__.get("lbl_engine_badge") is not None:
            self.lbl_engine_badge.config(text=_short_engine_label(self.engine_backend_var.get()))
        eng_path, init_commands = self._resolve_engine_launch()
        self.engine = EngineProcess(self.message_queue, eng_path, init_commands=init_commands)
        self.engine.start()
        print(f"[INFO] 切換引擎後端至: {self.engine_backend_var.get()} ({eng_path})")

    def on_threads_changed(self, event=None):
        threads_val = self.threads_var.get()
        if hasattr(self, "engine"):
            self.engine.send_command(f"setoption name Threads value {threads_val}")
        print(f"[INFO] 搜尋執行緒數設定為 (Threads set to): {threads_val}")

    def _get_multipv_count(self) -> int:
        raw = self._ui_get("multipv", "multipv_var", "1")
        try:
            return max(1, min(256, int(str(raw).strip())))
        except Exception:
            return 1

    def _sync_multipv_widget_visibility(self):
        txt = self.__dict__.get("txt_multipv")
        if txt is None:
            return
        mpv = self._get_multipv_count()
        want_visible = mpv > 1
        cur_visible = bool(self.__dict__.get("_multipv_visible", False))
        if want_visible:
            target_h = min(max(2, mpv), 6)
            try:
                txt.configure(height=target_h)
            except Exception:
                pass
            if not cur_visible:
                txt.pack(anchor="w", fill="x", pady=(4, 0))
                self._multipv_visible = True
        elif cur_visible:
            txt.pack_forget()
            self._multipv_visible = False

    @staticmethod
    def _format_multipv_score(score_type: str, score_val: str, score_bound: str = "") -> str:
        suffix = "≥" if score_bound == "lowerbound" else ("≤" if score_bound == "upperbound" else "")
        try:
            v = int(score_val)
            if score_type == "cp":
                return f"{v / 100.0:+.2f}{suffix}"
            return (f"+M{v}" if v > 0 else f"-M{abs(v)}") + suffix
        except Exception:
            return f"{score_val}{suffix}"

    def _reset_multipv_display(self):
        self._multipv_lines = {}
        self.multipv_arrows = []
        self._sync_multipv_widget_visibility()
        txt = self.__dict__.get("txt_multipv")
        if txt is not None:
            try:
                txt.configure(state="normal")
                txt.delete("1.0", tk.END)
                txt.configure(state="disabled")
            except Exception:
                pass

    def _render_multipv_display(self):
        self._sync_multipv_widget_visibility()
        lines_map = self.__dict__.get("_multipv_lines", {})
        sorted_ranks = sorted(lines_map.keys())
        formatted = []
        arrows = []
        board = self.__dict__.get("board")
        for rank in sorted_ranks:
            entry = lines_map[rank]
            depth_s = entry.get("depth", "?")
            sc_s = entry.get("score_short", "--")
            pv_s = entry.get("pv", "")
            formatted.append(f"#{rank} (d{depth_s:>2}) {sc_s:>7} | {pv_s}")
            first_mv = entry.get("first_move", "")
            if rank <= 3 and first_mv and board is not None:
                try:
                    mv_obj = chess.Move.from_uci(first_mv)
                    if mv_obj in board.legal_moves:
                        arrows.append((rank, mv_obj))
                except Exception:
                    pass
        self.multipv_arrows = arrows
        txt = self.__dict__.get("txt_multipv")
        if txt is not None:
            try:
                txt.configure(state="normal")
                txt.delete("1.0", tk.END)
                txt.insert("1.0", "\n".join(formatted))
                txt.configure(state="disabled")
            except Exception:
                pass

    def on_multipv_changed(self, event=None):
        mpv = self._get_multipv_count()
        var = self.__dict__.get("multipv_var")
        if var is not None:
            var.set(str(mpv))
        self._refresh_ui_snapshot()
        self._sync_multipv_widget_visibility()
        if hasattr(self, "engine"):
            self.engine.send_command(f"setoption name MultiPV value {mpv}")
        print(f"[INFO] 多主變例數設定為 (MultiPV set to): {mpv}")

    def on_board_stage_resize(self, event):
        eval_w = self.__dict__.get("eval_bar_width", 36)
        avail_w = max(80, event.width - eval_w - 10)
        avail_h = max(80, event.height - 4)
        side = max(128, (min(avail_w, avail_h) // 8) * 8)
        if abs(self.canvas_size - side) >= 4:
            self.canvas_size = side
            self.square_size = side // 8
            self.canvas.configure(width=side, height=side)
            self.eval_canvas.configure(width=eval_w, height=side)
            self.load_piece_images()
            self.draw_board()
            self.draw_eval_bar()

    def on_canvas_resize(self, event):
        new_size = min(event.width, event.height)
        if new_size > 50 and abs(self.canvas_size - new_size) > 2:
            self.canvas_size = new_size
            self.square_size = self.canvas_size // 8
            self.load_piece_images()
            self.draw_board()
            self.draw_eval_bar()
        else:
            self.draw_eval_bar()

    def load_piece_images(self):
        """Loads piece images for the assistant's preview canvas."""
        self.piece_images = {}
        if not HAS_PIL:
            return

        try:
            self.original_pil_images = {}
            script_dir = os.path.dirname(os.path.abspath(__file__))
            style_name = self.piece_style_var.get() if hasattr(self, 'piece_style_var') else "Universal (AI)"

            custom_dir = os.path.abspath(os.path.join(script_dir, "data", "templates", "custom"))
            default_dir = os.path.abspath(os.path.join(script_dir, "data", "templates"))
            if style_name == "Custom" and os.path.isdir(custom_dir):
                template_dir = custom_dir
            else:
                template_dir = default_dir

            pieces = ['wP', 'wN', 'wB', 'wR', 'wQ', 'wK', 'bP', 'bN', 'bB', 'bR', 'bQ', 'bK']
            for p in pieces:
                path = os.path.join(template_dir, f"{p}.png")
                if os.path.exists(path):
                    self.original_pil_images[p] = Image.open(path)

            for p, img in self.original_pil_images.items():
                img_resized = img.resize((self.square_size, self.square_size), Image.Resampling.LANCZOS)
                self.piece_images[p] = ImageTk.PhotoImage(img_resized)
        except Exception as e:
            print(f"[WARN] Failed to load piece images: {e}")
            self.piece_images = {}

    def redetect_board_now(self):
        """Force re-detecting the 8x8 chessboard on screen."""
        if self.warming_up:
            messagebox.showwarning("Warning", "引擎正在熱機中，請稍候... (Engine Warming Up)")
            return
        try:
            rec = self._ensure_recognizer()
            rec.invalidate_board_cache()
            screenshot = rec.capture_screen()
            board_img = rec.find_board(screenshot, exclude_rect=self.get_exclude_rect(), verbose=True)
            if board_img is None:
                self.lbl_status.config(text="狀態: 找不到棋盤，請使用手動校正", foreground=UI_STATUS_ERR)
                messagebox.showwarning("Warning", "未能在螢幕上自動找到 8x8 棋盤！\n請確認棋盤完整顯示且未被遮擋，或點擊「手動校正」。")
                return

            # Also auto-check starting orientation if applicable
            vis_pieces = rec.identify_board_pieces(board_img)
            orient = rec.detect_starting_orientation(vis_pieces)
            if orient in ('w', 'b') and self.auto_detect_var.get():
                self.my_color_var.set(orient)
                self.draw_board()
                self.draw_eval_bar()

            self.lbl_status.config(text="狀態: 已成功重新定位 8x8 棋盤", foreground=UI_STATUS_READY)
        except Exception as e:
            messagebox.showerror("Error", f"重新定位棋盤失敗: {e}")

    def _get_effective_board_tab(self) -> int:
        try:
            current_tab = self.notebook.index("current")
        except Exception:
            current_tab = 0
        if current_tab in (0, 1):
            return current_tab
        return self.__dict__.get("_active_board_tab", 0)

    def new_game(self):
        """Resets engine TT & starts a fresh PGN game rooted at the current screen/manual board."""
        if self.analyzing or self.auto_detecting_opponent:
            self.stop_analysis()

        self.engine.send_command("ucinewgame")
        self.engine.send_command(f"setoption name OwnBook value {'true' if self.use_book_var.get() else 'false'}")

        new_board = None
        board_tab = self._get_effective_board_tab()

        if board_tab == 0:
            try:
                rec = self._ensure_recognizer()
                if not rec.manual_calibrated:
                    rec.invalidate_board_cache()
                screenshot = rec.capture_screen()
                board_img = rec.get_warped_board(screenshot) if rec.M is not None else None
                if board_img is None:
                    board_img = rec.find_board(screenshot, exclude_rect=self.get_exclude_rect(), verbose=False)
                if board_img is not None:
                    vis_pieces = rec.identify_board_pieces(board_img)
                    if self.auto_detect_var.get():
                        orient = rec.detect_starting_orientation(vis_pieces)
                        if orient in ('w', 'b'):
                            self.my_color_var.set(orient)
                    fen_raw = rec.get_fen_from_board_image(
                        board_img,
                        player_color=self.my_color_var.get(),
                        active_player=self.side_var.get(),
                        castling='-',
                        en_passant='-',
                    )
                    b_screen = chess.Board(fen_raw)
                    # At standard starting position, White always moves first
                    active = 'w' if b_screen.board_fen() == chess.STARTING_BOARD_FEN else self.side_var.get()
                    rights = self.infer_castling_rights(b_screen, "KQkq")
                    parts = fen_raw.split()
                    parts[1] = active
                    parts[2] = rights
                    parts[3] = "-"
                    new_board = chess.Board(" ".join(parts))
            except Exception as e:
                print(f"[INFO] 讀取螢幕盤面作為新局面起點失敗: {e}")

        elif board_tab == 1:
            try:
                new_board = chess.Board(self.manual_fen_var.get().strip())
            except Exception:
                new_board = None

        if new_board is None:
            new_board = chess.Board()

        self.init_game_from_board(new_board)
        self.manual_fen_var.set(self.board.fen())
        self.last_detected_fen = self.board.fen()
        self.is_first_analysis = True
        self.redo_stack = []
        self.draw_board()
        self._reset_eval_bar()
        self._set_depth_meta("")
        self._sync_board_toolbar_state()
        self.lbl_pv.config(text="PV: --")
        self.lbl_score.config(text="評分: --")
        self.lbl_bestmove.config(text="最佳著法: --")
        self._reset_multipv_display()
        self.lbl_status.config(text="狀態: 新局面已就緒", foreground=UI_STATUS_READY)
        messagebox.showinfo("Info", "新局面已開啟 (New Game Started) - PGN已清空並以當前盤面作為起點")

    def start_analysis_thread(self, current_fen=None):
        if self.warming_up:
            messagebox.showwarning("Warning", "引擎正在熱機中，請稍候... (Engine Warming Up)")
            return

        board_tab = self._get_effective_board_tab()
        if board_tab == 1:
            self.start_manual_analysis()
            return

        # Stop any active background opponent/player watcher before starting fresh analysis
        self._cancel_auto_detect()
        self._refresh_ui_snapshot()

        if self.analyzing:
            return

        self.analyzing = True
        self.current_search_id += 1
        search_id = self.current_search_id
        self.__dict__.setdefault("_search_origin_tabs", {})[search_id] = board_tab

        self.btn_analyze.config(state="disabled")
        self.btn_stop.config(state="normal")
        self.lbl_status.config(text="狀態: 思考計算中...", foreground=UI_STATUS_BUSY)
        self.lbl_score.config(text="評分: 計算中...")
        self.lbl_bestmove.config(text="最佳著法: ...")
        self.lbl_pv.config(text="PV: ...")
        self._set_depth_meta("")
        self._reset_multipv_display()
        self.best_move_arrow = None

        threading.Thread(target=self._run_analysis, args=(current_fen, search_id), daemon=True).start()

    def stop_analysis(self):
        self._cancel_auto_detect()
        if self.analyzing:
            self.current_search_id += 1  # Invalidate any in-flight search bestmove
            self.engine.stop_calculation()
            self.analyzing = False

        self.lbl_status.config(text="狀態: 準備就緒 [已停止]", foreground=UI_STATUS_READY)
        self.btn_analyze.config(state="normal")
        self.btn_stop.config(state="disabled")

    def toggle_side_to_move(self):
        current = self.side_var.get()
        new_side = 'b' if current == 'w' else 'w'
        self.side_var.set(new_side)
        self.board.turn = (chess.WHITE if new_side == 'w' else chess.BLACK)

    def execute_auto_play(self, move_uci, player_color=None, is_self_play=None):
        """Simulate mouse clicks to play `move_uci` on screen using Windows API."""
        rec = self._ensure_recognizer()
        if player_color is None:
            player_color = self._ui_get("my_color", "my_color_var", "w")
        if is_self_play is None:
            is_self_play = (
                self._ui_get("auto_play", "auto_play_var", False)
                and self._ui_get("autoplay_mode", "autoplay_mode_var", "fixed") == "self"
            )

        coords = rec.get_move_screen_coords(move_uci, player_color=player_color)
        if not coords:
            print("[WARN] 無法計算自動下棋的螢幕座標")
            return

        start_pt, end_pt = coords
        print(f"[INFO] Auto-playing {move_uci}: clicking {start_pt} then {end_pt}")

        MOUSEEVENTF_LEFTDOWN = 0x0002
        MOUSEEVENTF_LEFTUP = 0x0004

        def click(x, y):
            ctypes.windll.user32.SetCursorPos(x, y)
            time.sleep(0.015)
            ctypes.windll.user32.mouse_event(MOUSEEVENTF_LEFTDOWN, 0, 0, 0, 0)
            time.sleep(0.015)
            ctypes.windll.user32.mouse_event(MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)
            time.sleep(0.02)

        click(start_pt[0], start_pt[1])
        time.sleep(0.04)
        click(end_pt[0], end_pt[1])

        # Handle Pawn Promotion (supports both White-at-bottom and Black-at-bottom orientations!)
        if len(move_uci) == 5 and move_uci[-1] in ['q', 'r', 'b', 'n']:
            promo_piece = move_uci[-1]
            print(f"[INFO] 偵測到升變: {promo_piece}，準備點擊選擇選單...")
            time.sleep(0.15)

            # Compute screen-space square height accurately via inv_M
            pt0 = rec.get_move_screen_coords("a1a2", player_color=player_color)
            sq_screen_h = abs(pt0[1][1] - pt0[0][1]) if pt0 else (rec.board_side_length // 8)

            target_rank = int(move_uci[3]) - 1  # 7 for rank 8 (White), 0 for rank 1 (Black)
            promo_at_visual_top = (target_rank == 7) if (player_color == 'w') else (target_rank == 0)
            offset_multiplier = {'q': 0, 'n': 1, 'r': 2, 'b': 3}

            if promo_piece == 'q':
                click(end_pt[0], end_pt[1])
            else:
                direction = 1 if promo_at_visual_top else -1
                y_offset = direction * offset_multiplier[promo_piece] * sq_screen_h
                click(end_pt[0], end_pt[1] + int(y_offset))

        # Wait briefly for move animation to settle before next turn / opponent detection
        time.sleep(0.22 if is_self_play else 0.10)
        self._post_ui(self.on_our_move_completed)

    def get_exclude_rect(self):
        try:
            from ctypes import wintypes
            d = self.__dict__
            if threading.current_thread() is threading.main_thread() and d.get("tk") is not None:
                d["_cached_hwnd"] = self.winfo_id()
            hwnd = d.get("_cached_hwnd")
            if hwnd:
                rect = wintypes.RECT()
                if ctypes.windll.user32.GetWindowRect(hwnd, ctypes.byref(rect)):
                    w = rect.right - rect.left
                    h = rect.bottom - rect.top
                    if w > 0 and h > 0:
                        return (rect.left, rect.top, w, h)

            if threading.current_thread() is threading.main_thread() and d.get("tk") is not None:
                x, y = self.winfo_x(), self.winfo_y()
                w, h = self.winfo_width(), self.winfo_height()
                if w > 0 and h > 0:
                    return (x, y, w, h)
            return None
        except Exception:
            return None

    @staticmethod
    def _get_actual_game_over_outcome(board_obj: chess.Board):
        """Returns a ``chess.Outcome`` only once the game is already over on the board.

        Never uses ``claim_draw=True``: python-chess's ``can_claim_*`` triggers
        one half-move early when the side to move merely has a reply that *would*
        complete a threefold repetition (~2.5 cycles) or reach halfmove 100.
        """
        outcome = board_obj.outcome(claim_draw=False)
        if outcome is not None:
            return outcome
        if board_obj.is_fifty_moves():
            return chess.Outcome(chess.Termination.FIFTY_MOVES, None)
        if board_obj.is_repetition(3):
            return chess.Outcome(chess.Termination.THREEFOLD_REPETITION, None)
        return None

    @staticmethod
    def _format_game_over_reason(outcome: chess.Outcome) -> str:
        term = outcome.termination
        if term == chess.Termination.CHECKMATE:
            return "將殺 (Checkmate)"
        if term == chess.Termination.STALEMATE:
            return "逼和 (Stalemate)"
        if term == chess.Termination.INSUFFICIENT_MATERIAL:
            return "子力不足和棋 (Insufficient Material)"
        if term == chess.Termination.THREEFOLD_REPETITION:
            return "三次重複和棋 (Threefold Repetition)"
        if term == chess.Termination.FIVEFOLD_REPETITION:
            return "五次重複和棋 (Fivefold Repetition)"
        if term == chess.Termination.FIFTY_MOVES:
            return "五十步規則和棋 (50-Move Rule)"
        if term == chess.Termination.SEVENTYFIVE_MOVES:
            return "七十五步規則和棋 (75-Move Rule)"
        return "平局/和棋 (Draw)"

    def _check_and_handle_game_over(self, board_obj: chess.Board) -> bool:
        outcome = self._get_actual_game_over_outcome(board_obj)
        if outcome is not None:
            res_str = outcome.result()
            reason = self._format_game_over_reason(outcome)
            self.lbl_status.config(text=f"狀態: 遊戲結束 ({reason}) - {res_str}", foreground=UI_STATUS_DONE)
            self.auto_play_var.set(False)
            self.auto_detect_opponent_var.set(False)
            self._cancel_auto_detect()
            self.analyzing = False
            self.btn_analyze.config(state="normal")
            self.btn_stop.config(state="disabled")
            return True
        return False

    def on_our_move_completed(self):
        """Called on main thread right after `execute_auto_play` finishes clicking."""
        if self._check_and_handle_game_over(self.board):
            return

        # 1. Self-Play Mode: does NOT depend on auto_detect_opponent_var!
        if self.auto_play_var.get() and self.autoplay_mode_var.get() == "self":
            print("[INFO] 自己對戰模式：自動觸發下一回合分析...")
            self.start_analysis_thread(current_fen=self.board.fen())
            return

        # 2. Fixed Mode with Auto-Detect Opponent
        if self.auto_detect_opponent_var.get():
            print("[INFO] 已完成我方著法，啟動對手極速偵測...")
            threading.Thread(target=self._auto_detect_loop, daemon=True).start()
        else:
            self.lbl_status.config(text="狀態: 準備就緒", foreground=UI_STATUS_READY)

    def _capture_warped_board_safe(self, rec):
        screenshot = rec.capture_screen()
        board_img = None
        if rec.M is not None:
            board_img = rec.get_warped_board(screenshot, validate=True)
        if board_img is None:
            board_img = rec.find_board(screenshot, exclude_rect=self.get_exclude_rect(), verbose=False)
        return board_img

    def _auto_detect_manual_play_loop(self):
        """
        Background watcher when Auto-Play is OFF and Auto-Detect Opponent is ON:
          Phase 1: Wait for the user to make their move on screen (recommendation arrow stays visible).
          Phase 2: Wait for the opponent to reply on screen, then automatically trigger engine analysis.
        Handles instant bot/premove replies (2-ply jump) seamlessly!
        """
        if self.auto_detecting_opponent:
            return
        self.auto_detecting_opponent = True
        my_token = self.__dict__.get("_auto_detect_token", 0) + 1
        self._auto_detect_token = my_token
        print("[INFO] Started Auto-Detect Manual Play loop (Phase 1: user move -> Phase 2: opponent move)...")

        def is_token_current():
            return self.auto_detecting_opponent and self.__dict__.get("_auto_detect_token", 0) == my_token

        def set_status(text, color):
            if self.__dict__.get("_auto_detect_token", 0) == my_token:
                self.lbl_status.config(text=text, foreground=color)

        self._post_ui(lambda: self.btn_stop.config(state="normal") if self.__dict__.get("_auto_detect_token", 0) == my_token else None)
        self._post_ui(set_status, "狀態: 推薦步已標示，等待我方下棋...", UI_STATUS_WAIT)

        try:
            import cv2
            import numpy as np
            rec = self._ensure_recognizer()

            baseline_board = self._capture_warped_board_safe(rec)
            if baseline_board is None:
                print("[WARN] Manual-detect failed to locate chessboard.")
                self._post_ui(set_status, "狀態: 自動偵測失敗（找不到棋盤）", UI_STATUS_ERR)
                return

            # Check if the user ALREADY moved on screen while the engine was finishing its calculation!
            init_fen = rec.get_fen_from_board_image(
                baseline_board,
                player_color=self._ui_get("my_color", "my_color_var", "w"),
                active_player=self._ui_get("side", "side_var", "w"),
                castling='-',
                en_passant='-',
            )
            init_screen_board = chess.Board(init_fen)
            init_seq = self.find_matching_move_sequence(init_screen_board, max_plies=2)

            if not is_token_current():
                return

            phase = 1
            if init_seq is not None and len(init_seq) == 2:
                # Both user and instant-bot already moved!
                def apply_two_and_analyze(m_pair):
                    self.apply_move(m_pair[0])
                    self.apply_move(m_pair[1])
                    self.best_move_arrow = None
                    self.draw_board()
                    if not self._check_and_handle_game_over(self.board):
                        self.start_analysis_thread(current_fen=self.board.fen())
                self._cancel_auto_detect()
                self._post_ui(apply_two_and_analyze, init_seq)
                return
            elif init_seq is not None and len(init_seq) == 1:
                # User already made their move; jump straight to Phase 2 (waiting for opponent)!
                done_evt = threading.Event()
                def apply_user_early(mv):
                    self.apply_move(mv)
                    self.best_move_arrow = None
                    self.draw_board()
                    self.lbl_status.config(text="狀態: 等待對手下棋...", foreground=UI_STATUS_WAIT)
                    self._refresh_ui_snapshot()
                    done_evt.set()
                self._post_ui(apply_user_early, init_seq[0])
                done_evt.wait(timeout=1.0)
                phase = 2

            baseline_gray = cv2.cvtColor(baseline_board, cv2.COLOR_BGR2GRAY)
            previous_gray = baseline_gray
            stable_count = 0

            while is_token_current():
                time.sleep(0.04)
                if not is_token_current():
                    break

                current_board = self._capture_warped_board_safe(rec)
                if current_board is None:
                    continue

                current_gray = cv2.cvtColor(current_board, cv2.COLOR_BGR2GRAY)
                diff_baseline = cv2.absdiff(current_gray, baseline_gray)
                changed_pixels = np.count_nonzero(diff_baseline > 26)

                if changed_pixels > 900:
                    diff_prev = cv2.absdiff(current_gray, previous_gray)
                    settling_pixels = np.count_nonzero(diff_prev > 24)
                    if settling_pixels < 350:
                        stable_count += 1
                    else:
                        stable_count = 0

                    if stable_count >= 2:
                        new_fen_raw = rec.get_fen_from_board_image(
                            current_board,
                            player_color=self._ui_get("my_color", "my_color_var", "w"),
                            active_player=self._ui_get("side", "side_var", "w"),
                            castling='-',
                            en_passant='-',
                        )
                        if not is_token_current():
                            break
                        board_screen = chess.Board(new_fen_raw)
                        seq = self.find_matching_move_sequence(board_screen, max_plies=2)

                        if phase == 1:
                            if seq is not None and len(seq) == 2:
                                print(f"[INFO] 偵測到我方與對手連續落子: {seq[0].uci()} -> {seq[1].uci()}")
                                self._cancel_auto_detect()
                                def on_both_moves(m_pair):
                                    self.apply_move(m_pair[0])
                                    self.apply_move(m_pair[1])
                                    self.best_move_arrow = None
                                    self.draw_board()
                                    if not self._check_and_handle_game_over(self.board):
                                        self.start_analysis_thread(current_fen=self.board.fen())
                                self._post_ui(on_both_moves, seq)
                                return

                            elif seq is not None and len(seq) == 1:
                                print(f"[INFO] 玩家走子識別成功: {seq[0].uci()}，切換為等待對手...")
                                sync_evt = threading.Event()
                                is_over_box = [False]
                                def on_player_moved(mv):
                                    self.apply_move(mv)
                                    self.best_move_arrow = None
                                    self.draw_board()
                                    if self._check_and_handle_game_over(self.board):
                                        is_over_box[0] = True
                                    else:
                                        self.lbl_status.config(
                                            text="狀態: 等待對手下棋...",
                                            foreground=UI_STATUS_WAIT,
                                        )
                                    self._refresh_ui_snapshot()
                                    sync_evt.set()
                                self._post_ui(on_player_moved, seq[0])
                                sync_evt.wait(timeout=1.0)
                                if is_over_box[0]:
                                    return

                                baseline_gray = current_gray
                                previous_gray = current_gray
                                stable_count = 0
                                phase = 2
                                continue

                            elif board_screen.board_fen() != self.board.board_fen():
                                # Non-standard jump -> resync as opponent's turn and move to Phase 2
                                print("[WARN] 玩家盤面跳躍，重新同步並等待對手...")
                                sync_evt = threading.Event()
                                def on_player_resync(fen_val):
                                    b_sync = chess.Board(fen_val)
                                    opp_color = 'b' if self.my_color_var.get() == 'w' else 'w'
                                    rights = self.infer_castling_rights(b_sync, self.castling_var.get())
                                    parts = fen_val.split()
                                    parts[1] = opp_color
                                    parts[2] = rights
                                    parts[3] = "-"
                                    self.init_game_from_board(chess.Board(" ".join(parts)))
                                    self.draw_board()
                                    self.lbl_status.config(
                                        text="狀態: 等待對手下棋...",
                                        foreground=UI_STATUS_WAIT,
                                    )
                                    self._refresh_ui_snapshot()
                                    sync_evt.set()
                                self._post_ui(on_player_resync, new_fen_raw)
                                sync_evt.wait(timeout=1.0)
                                baseline_gray = current_gray
                                previous_gray = current_gray
                                stable_count = 0
                                phase = 2
                                continue
                            else:
                                # Cursor / highlight change without piece move
                                baseline_gray = current_gray
                                stable_count = 0

                        else:  # phase == 2 (Waiting for opponent)
                            if seq is not None and len(seq) >= 1:
                                print(f"[INFO] 對手走子識別成功: {[m.uci() for m in seq]}")
                                self._cancel_auto_detect()
                                def on_opp_moved(moves_to_apply):
                                    for mv in moves_to_apply:
                                        self.apply_move(mv)
                                    self.draw_board()
                                    if not self._check_and_handle_game_over(self.board):
                                        self.start_analysis_thread(current_fen=self.board.fen())
                                self._post_ui(on_opp_moved, seq)
                                return
                            elif board_screen.board_fen() != self.board.board_fen():
                                print("[INFO] 對手盤面變動非單步推進，同步新局面並立即分析")
                                self._cancel_auto_detect()
                                def on_opp_resync(fen_val):
                                    b_sync = chess.Board(fen_val)
                                    rights = self.infer_castling_rights(b_sync, self.castling_var.get())
                                    parts = fen_val.split()
                                    parts[1] = self.my_color_var.get()
                                    parts[2] = rights
                                    parts[3] = "-"
                                    new_fen = " ".join(parts)
                                    self.init_game_from_board(chess.Board(new_fen))
                                    self.draw_board()
                                    if not self._check_and_handle_game_over(self.board):
                                        self.start_analysis_thread(current_fen=self.board.fen())
                                self._post_ui(on_opp_resync, new_fen_raw)
                                return
                            else:
                                baseline_gray = current_gray
                                stable_count = 0
                else:
                    stable_count = 0

                previous_gray = current_gray

        except Exception as e:
            print(f"[WARN] Error in manual auto-detect loop: {e}")
            traceback.print_exc()
        finally:
            if self.__dict__.get("_auto_detect_token", 0) == my_token:
                self.auto_detecting_opponent = False

    def _auto_detect_loop(self):
        """
        High-speed background thread to detect when the opponent has moved.
        Also immediately detects if the opponent ALREADY moved before baseline was captured
        (e.g., instant bot reply or human premove, or starting as Black after White moved).
        """
        if self.auto_detecting_opponent:
            return
        self.auto_detecting_opponent = True
        my_token = self.__dict__.get("_auto_detect_token", 0) + 1
        self._auto_detect_token = my_token
        print("[INFO] Started Ultra-Fast Auto-Detect Opponent loop...")

        def is_token_current():
            return self.auto_detecting_opponent and self.__dict__.get("_auto_detect_token", 0) == my_token

        def update_status(text, color):
            if self.__dict__.get("_auto_detect_token", 0) == my_token:
                self.lbl_status.config(text=text, foreground=color)

        self._post_ui(lambda: self.btn_stop.config(state="normal") if self.__dict__.get("_auto_detect_token", 0) == my_token else None)
        self._post_ui(update_status, "狀態: 等待對手下棋...", UI_STATUS_WAIT)

        try:
            import cv2
            import numpy as np
            rec = self._ensure_recognizer()

            time.sleep(0.06)
            if not is_token_current():
                return

            baseline_board = self._capture_warped_board_safe(rec)
            if baseline_board is None:
                print("[WARN] Auto-detect failed to get baseline board.")
                self._post_ui(update_status, "狀態: 自動偵測失敗（找不到棋盤）", UI_STATUS_ERR)
                return

            player_color = self._ui_get("my_color", "my_color_var", "w")
            # Orientation check on starting board (e.g. user playing Black at move 1)
            if self._ui_get("auto_detect", "auto_detect_var", True) and len(self.board.move_stack) == 0:
                vis_pieces = rec.identify_board_pieces(baseline_board)
                orient = rec.detect_starting_orientation(vis_pieces)
                if orient in ('w', 'b') and orient != player_color:
                    player_color = orient
                    self._post_ui(lambda o=orient: (self.my_color_var.set(o), self._refresh_ui_snapshot(), self.draw_board()))
                    time.sleep(0.02)

            if not is_token_current():
                return

            # Immediate check: did a fast bot / premove opponent ALREADY move on `baseline_board`?
            init_fen_raw = rec.get_fen_from_board_image(
                baseline_board,
                player_color=player_color,
                active_player=self._ui_get("side", "side_var", "w"),
                castling='-',
                en_passant='-',
            )
            init_board_screen = chess.Board(init_fen_raw)
            init_seq = self.find_matching_move_sequence(init_board_screen, max_plies=1)
            if init_seq and len(init_seq) == 1:
                mv = init_seq[0]
                print(f"[INFO] 對手已提前完成走子 (即時偵測命中): {mv.uci()}")
                self._cancel_auto_detect()
                def on_early_opp(move_obj):
                    self.apply_move(move_obj)
                    self.draw_board()
                    if not self._check_and_handle_game_over(self.board):
                        self.start_analysis_thread(current_fen=self.board.fen())
                self._post_ui(on_early_opp, mv)
                return

            baseline_gray = cv2.cvtColor(baseline_board, cv2.COLOR_BGR2GRAY)
            previous_gray = baseline_gray
            stable_count = 0

            while is_token_current():
                time.sleep(0.035)
                if not is_token_current():
                    break

                current_board = self._capture_warped_board_safe(rec)
                if current_board is None:
                    continue

                current_gray = cv2.cvtColor(current_board, cv2.COLOR_BGR2GRAY)
                diff_baseline = cv2.absdiff(current_gray, baseline_gray)
                changed_pixels = np.count_nonzero(diff_baseline > 26)

                if changed_pixels > 900:
                    diff_prev = cv2.absdiff(current_gray, previous_gray)
                    settling_pixels = np.count_nonzero(diff_prev > 24)
                    if settling_pixels < 350:
                        stable_count += 1
                    else:
                        stable_count = 0

                    if stable_count >= 2:
                        new_fen_raw = rec.get_fen_from_board_image(
                            current_board,
                            player_color=self._ui_get("my_color", "my_color_var", "w"),
                            active_player=self._ui_get("side", "side_var", "w"),
                            castling='-',
                            en_passant='-',
                        )
                        if not is_token_current():
                            break
                        board_screen = chess.Board(new_fen_raw)
                        seq = self.find_matching_move_sequence(board_screen, max_plies=2)

                        if seq and len(seq) >= 1:
                            print(f"[INFO] 對手走子極速識別成功: {[m.uci() for m in seq]}")
                            self._cancel_auto_detect()
                            def on_opponent_matched(moves_list):
                                for m_obj in moves_list:
                                    self.apply_move(m_obj)
                                self.draw_board()
                                if not self._check_and_handle_game_over(self.board):
                                    self.start_analysis_thread(current_fen=self.board.fen())
                            self._post_ui(on_opponent_matched, seq)
                            return
                        elif self.board.board_fen() != board_screen.board_fen():
                            print("[INFO] 對手盤面變動但非單步推進，同步新局面並即刻分析")
                            self._cancel_auto_detect()
                            def on_resync_matched(fen_val):
                                b_sync = chess.Board(fen_val)
                                rights = self.infer_castling_rights(b_sync, self.castling_var.get())
                                parts = fen_val.split()
                                parts[1] = self.my_color_var.get()
                                parts[2] = rights
                                parts[3] = "-"
                                new_fen = " ".join(parts)
                                self.init_game_from_board(chess.Board(new_fen))
                                self.draw_board()
                                if not self._check_and_handle_game_over(self.board):
                                    self.start_analysis_thread(current_fen=self.board.fen())
                            self._post_ui(on_resync_matched, new_fen_raw)
                            return
                        else:
                            baseline_gray = current_gray
                            stable_count = 0
                else:
                    stable_count = 0

                previous_gray = current_gray

        except Exception as e:
            print(f"[WARN] Error in opponent auto-detect loop: {e}")
        finally:
            if self.__dict__.get("_auto_detect_token", 0) == my_token:
                self.auto_detecting_opponent = False

    def infer_castling_rights(self, board, current_rights=None):
        """
        Infer likely castling rights based on piece positions and existing rights.
        Castling rights can ONLY be lost, NEVER regained.
        """
        if current_rights is None:
            current_rights = self.castling_var.get()

        current_rights = sanitize_fen_input(current_rights, 'castling')
        if current_rights == "-":
            return "-"

        rights = ""
        if "K" in current_rights:
            if (board.piece_at(chess.E1) == chess.Piece(chess.KING, chess.WHITE) and
                    board.piece_at(chess.H1) == chess.Piece(chess.ROOK, chess.WHITE)):
                rights += "K"
        if "Q" in current_rights:
            if (board.piece_at(chess.E1) == chess.Piece(chess.KING, chess.WHITE) and
                    board.piece_at(chess.A1) == chess.Piece(chess.ROOK, chess.WHITE)):
                rights += "Q"
        if "k" in current_rights:
            if (board.piece_at(chess.E8) == chess.Piece(chess.KING, chess.BLACK) and
                    board.piece_at(chess.H8) == chess.Piece(chess.ROOK, chess.BLACK)):
                rights += "k"
        if "q" in current_rights:
            if (board.piece_at(chess.E8) == chess.Piece(chess.KING, chess.BLACK) and
                    board.piece_at(chess.A8) == chess.Piece(chess.ROOK, chess.BLACK)):
                rights += "q"

        return rights if rights else "-"

    def infer_en_passant_square(self, prev_board, current_board, side_just_moved=None):
        if prev_board is None or current_board is None:
            return "-"
        try:
            if isinstance(current_board, str):
                current_board = chess.Board(current_board)
            if isinstance(prev_board, str):
                prev_board = chess.Board(prev_board)

            curr_pieces = current_board.board_fen()
            b_test = prev_board.copy()
            if side_just_moved is not None:
                b_test.turn = side_just_moved
            for move in b_test.legal_moves:
                b_test.push(move)
                if b_test.board_fen() == curr_pieces:
                    ep_sq = b_test.ep_square
                    b_test.pop()
                    return chess.square_name(ep_sq) if ep_sq is not None else "-"
                b_test.pop()
            return "-"
        except Exception:
            return "-"

    def _run_analysis(self, precomputed_fen=None, search_id=0):
        try:
            board_snapshot = None
            if precomputed_fen:
                # Board was already updated on the main thread
                board_snapshot = self.board.copy(stack=True)
                position_cmd = self.build_uci_position_cmd(board_snapshot)
                fen_final = board_snapshot.fen()
            else:
                try:
                    rec = self._ensure_recognizer()
                except Exception as e:
                    self.message_queue.put({"type": "error", "message": f"Recognizer Init Failed: {e}"})
                    self.message_queue.put({"type": "analysis_aborted", "search_id": search_id})
                    return

                board_img = self._capture_warped_board_safe(rec)
                if board_img is None:
                    self.message_queue.put({"type": "error", "message": "無法從螢幕辨識到 8x8 棋盤 (Board Not Found)\n請確認棋盤完整顯示或使用「預覽與手動校正」。"})
                    self.message_queue.put({"type": "analysis_aborted", "search_id": search_id})
                    return

                # Auto-detect board orientation at game start so playing Black never gets inverted
                player_color = self._ui_get("my_color", "my_color_var", "w")
                if self._ui_get("auto_detect", "auto_detect_var", True) and (self.is_first_analysis or len(self.board.move_stack) == 0):
                    vis_pieces = rec.identify_board_pieces(board_img)
                    orient = rec.detect_starting_orientation(vis_pieces)
                    if orient in ('w', 'b') and orient != player_color:
                        player_color = orient
                        self._post_ui(lambda o=orient: (self.my_color_var.set(o), self._refresh_ui_snapshot(), self.draw_board()))

                self.is_first_analysis = False

                fen_raw = rec.get_fen_from_board_image(
                    board_img,
                    player_color=player_color,
                    active_player=self._ui_get("side", "side_var", "w"),
                    castling='-',
                    en_passant='-',
                )
                if not fen_raw:
                    self.message_queue.put({"type": "error", "message": "無法辨識棋盤 (Recognition Failed)"})
                    self.message_queue.put({"type": "analysis_aborted", "search_id": search_id})
                    return

                # Synchronize `self.board` safely on the main thread
                sync_done = threading.Event()
                sync_result = {"board_snapshot": None}

                def sync_board_main_thread():
                    try:
                        requested_side = self.side_var.get()
                        if self.auto_detect_var.get():
                            board_screen = chess.Board(fen_raw)

                            # At fresh starting board, respect the requested side to move
                            if (len(self.board.move_stack) == 0 and
                                    board_screen.board_fen() == chess.STARTING_BOARD_FEN):
                                b_start = chess.Board()
                                b_start.turn = (chess.WHITE if requested_side == 'w' else chess.BLACK)
                                self.init_game_from_board(b_start)
                            else:
                                seq = self.find_matching_move_sequence(board_screen, max_plies=2)
                                if seq is not None:
                                    for mv in seq:
                                        self.apply_move(mv)
                                    if len(seq) == 0:
                                        self.board.turn = (chess.WHITE if requested_side == 'w' else chess.BLACK)
                                else:
                                    new_rights = self.infer_castling_rights(board_screen, self.castling_var.get())
                                    parts = fen_raw.split()
                                    parts[1] = requested_side
                                    parts[2] = new_rights
                                    parts[3] = "-"
                                    self.init_game_from_board(chess.Board(" ".join(parts)))
                        else:
                            user_rights = sanitize_fen_input(self.castling_var.get(), 'castling')
                            user_ep = sanitize_fen_input(self.ep_var.get(), 'ep')
                            parts = fen_raw.split()
                            parts[1] = requested_side
                            parts[2] = user_rights
                            parts[3] = user_ep
                            self.init_game_from_board(chess.Board(" ".join(parts)))

                        sync_result["board_snapshot"] = self.board.copy(stack=True)
                        self._refresh_ui_snapshot()
                        self.draw_board()
                    except Exception as ex:
                        print(f"[WARN] sync_board_main_thread exception: {ex}")
                    finally:
                        sync_done.set()

                self._post_ui(sync_board_main_thread)
                sync_done.wait(timeout=2.0)

                board_snapshot = sync_result.get("board_snapshot")
                if board_snapshot is not None:
                    position_cmd = self.build_uci_position_cmd(board_snapshot)
                    fen_final = board_snapshot.fen()
                else:
                    position_cmd = self.build_uci_position_cmd(self.board)
                    fen_final = self.board.fen()

            if search_id != self.current_search_id:
                return

            self.message_queue.put({"type": "fen_update", "fen": fen_final, "search_id": search_id})

            # Check for actual on-board Game Over (preserving move_stack) before sending to engine
            board_to_check = board_snapshot if board_snapshot is not None else chess.Board(fen_final)
            if self._get_actual_game_over_outcome(board_to_check) is not None:
                self._post_ui(self._check_and_handle_game_over, board_to_check)
                return

            go_cmd = self.__dict__.get("_ui_state", {}).get("go_cmd") or "go movetime 10000"
            if threading.current_thread() is threading.main_thread():
                go_cmd = self._build_go_cmd()
            self.engine.start_search(
                position_cmd=position_cmd,
                go_cmd=go_cmd,
                search_id=search_id,
                own_book=bool(self._ui_get("use_book", "use_book_var", True)),
                multi_pv=self._get_multipv_count(),
            )

        except Exception as e:
            traceback.print_exc()
            self.message_queue.put({"type": "error", "message": f"Analysis Error: {e}"})
            self.message_queue.put({"type": "analysis_aborted", "search_id": search_id})

    def _process_queue(self):
        self._refresh_ui_snapshot()
        try:
            while True:
                msg = self.message_queue.get_nowait()
                mtype = msg.get("type")

                if mtype == "ui_call":
                    fn = msg.get("fn")
                    args = msg.get("args", ())
                    if fn is not None:
                        fn(*args)

                elif mtype == "raw_log":
                    self.write_to_console(msg["message"])

                elif mtype == "readyok":
                    if self.warming_up:
                        self.warming_up = False
                        self.lbl_status.config(text="狀態: 準備就緒", foreground=UI_STATUS_READY)
                        self.engine.send_command("ucinewgame")
                        self.engine.send_command(
                            f"setoption name Hash value {self.default_hash_mb}"
                        )
                        self.engine.send_command(
                            f"setoption name OwnBook value {'true' if self.use_book_var.get() else 'false'}"
                        )
                        self.engine.send_command(
                            f"setoption name Threads value {self.threads_var.get()}"
                        )
                        self.engine.send_command(
                            f"setoption name MultiPV value {self._get_multipv_count()}"
                        )
                        print("[INFO] Engine JIT readyok complete.")

                elif mtype == "info":
                    if self.warming_up:
                        continue
                    if msg.get("search_id") != self.current_search_id:
                        continue

                    pv_rank = int(msg.get("multipv", 1))
                    target_mpv = self._get_multipv_count()

                    if "string" in msg and "Playing from book" in msg["string"]:
                        self.lbl_score.config(text="評分: 開局書")
                        self.lbl_pv.config(text="PV: [Book Move]")
                        self._set_depth_meta("Book")

                    if "score_type" in msg and pv_rank == 1:
                        s_type = msg["score_type"]
                        s_val = msg["score_val"]
                        if s_type == "cp":
                            try:
                                display_score = f"{int(s_val) / 100.0:+.2f}"
                            except Exception:
                                display_score = f"{s_val} cp"
                        else:
                            display_score = f"Mate {s_val}"
                        self.lbl_score.config(text=f"評分: {display_score}")
                        self._update_eval_bar_from_uci(s_type, s_val)

                    if "pv" in msg and pv_rank == 1:
                        pv_text = msg["pv"]
                        pv_tokens = pv_text.split()
                        if len(pv_tokens) > 14:
                            pv_display = " ".join(pv_tokens[:14]) + " …"
                        else:
                            pv_display = pv_text
                        self.lbl_pv.config(text=f"PV: {pv_display}")
                        first_pv_mv = pv_tokens[0] if pv_tokens else ""
                        if first_pv_mv:
                            self.lbl_bestmove.config(text=f"最佳著法: {first_pv_mv}")

                    if "depth" in msg and pv_rank == 1:
                        d_txt = f"d{msg['depth']}"
                        if "seldepth" in msg:
                            d_txt += f"/{msg['seldepth']}"
                        if "nps" in msg:
                            try:
                                nps_v = int(msg["nps"])
                                if nps_v >= 1_000_000:
                                    d_txt += f" · {nps_v / 1_000_000:.2f}M/s"
                                elif nps_v >= 1_000:
                                    d_txt += f" · {nps_v / 1_000:.0f}k/s"
                                else:
                                    d_txt += f" · {nps_v}/s"
                            except Exception:
                                pass
                        self._set_depth_meta(d_txt)

                    if (target_mpv > 1 or pv_rank > 1) and ("pv" in msg or "score_type" in msg):
                        lines_map = self.__dict__.setdefault("_multipv_lines", {})
                        for stale_k in list(lines_map.keys()):
                            if stale_k > max(target_mpv, pv_rank):
                                del lines_map[stale_k]
                        prev_entry = lines_map.get(pv_rank, {})
                        pv_str = msg.get("pv", prev_entry.get("pv", ""))
                        score_short = (
                            self._format_multipv_score(
                                msg["score_type"], msg["score_val"], msg.get("score_bound", "")
                            )
                            if "score_type" in msg
                            else prev_entry.get("score_short", "--")
                        )
                        lines_map[pv_rank] = {
                            "depth": msg.get("depth", prev_entry.get("depth", "?")),
                            "score_short": score_short,
                            "pv": pv_str,
                            "first_move": pv_str.split()[0] if pv_str else prev_entry.get("first_move", ""),
                        }
                        self._render_multipv_display()
                        if pv_rank == 1 and target_mpv > 1:
                            self.draw_board()

                    if "depth" in msg and "score_type" in msg:
                        depth = msg["depth"]
                        seldepth = msg.get("seldepth", "--")
                        s_type = msg["score_type"]
                        s_val = msg["score_val"]
                        display_score = f"{s_val} cp" if s_type == "cp" else f"Mate {s_val}"
                        time_ms = msg.get("time", "--")
                        nodes = msg.get("nodes", "--")
                        nps = msg.get("nps", "--")
                        pv = msg.get("pv", "")
                        first_move = pv.split()[0] if pv else "--"
                        mpv_tag = f"PV#{pv_rank:<2} | " if (target_mpv > 1 or pv_rank > 1) else ""

                        log_line = (
                            f"{mpv_tag}Depth: {depth:<3} | SelDepth: {seldepth:<3} | Score: {display_score:<10} | "
                            f"Time: {time_ms:<6} ms | Nodes: {nodes:<10} | NPS: {nps:<10} | Best Move: {first_move}"
                        )
                        self.log_search_info(log_line)

                elif mtype == "bestmove":
                    # Ignore stale bestmoves from earlier interrupted searches
                    if msg.get("search_id") != self.current_search_id or not self.analyzing:
                        self.__dict__.get("_search_origin_tabs", {}).pop(msg.get("search_id"), None)
                        continue

                    # Mark search completed IMMEDIATELY (prevents any queue race when chaining next turn!)
                    self.analyzing = False
                    self.btn_analyze.config(state="normal")
                    self.btn_stop.config(state="disabled")

                    move_uci = msg["move"]
                    castling_map = {"e1h1": "e1g1", "e1a1": "e1c1", "e8h8": "e8g8", "e8a8": "e8c8"}
                    if (move_uci in castling_map and
                            self.board.piece_at(chess.parse_square(move_uci[:2])) == chess.Piece(chess.KING, self.board.turn)):
                        display_move = castling_map[move_uci]
                    else:
                        display_move = move_uci

                    self.lbl_bestmove.config(text=f"最佳著法: {display_move}")
                    self.log_search_info(f"[Best Move Chosen]: {display_move}")
                    self.log_search_info("=" * 110)

                    origin_tab = self.__dict__.get("_search_origin_tabs", {}).pop(msg.get("search_id"), None)
                    if origin_tab is None:
                        if "_active_board_tab" in self.__dict__:
                            origin_tab = self.__dict__["_active_board_tab"]
                        else:
                            try:
                                origin_tab = self.notebook.index("current")
                            except Exception:
                                origin_tab = 0

                    was_our_turn = (self.side_var.get() == self.my_color_var.get())
                    is_auto_play = self.auto_play_var.get()
                    is_self_play = (is_auto_play and self.autoplay_mode_var.get() == "self")

                    try:
                        move = chess.Move.from_uci(display_move)
                        self.best_move_arrow = move
                        # ONLY push `move` onto `self.board` immediately if Auto-Play is going to click it right now!
                        # When Auto-Play is OFF, keep `self.board` at the current screen state so the arrow points
                        # cleanly on the un-moved board and `_auto_detect_manual_play_loop` can detect whatever move
                        # the human actually plays!
                        if origin_tab == 0 and (is_self_play or (is_auto_play and was_our_turn)):
                            if move in self.board.legal_moves:
                                self.apply_move(move)
                        self.draw_board()
                    except Exception:
                        pass

                    if origin_tab == 1:
                        self.lbl_status.config(text="狀態: 手動分析完成", foreground=UI_STATUS_READY)
                        continue

                    # --- Tab 0 Automation State Machine ---
                    p_color = self.my_color_var.get()
                    self._refresh_ui_snapshot()
                    if is_self_play:
                        # Self-Play plays BOTH White and Black turns continuously!
                        self.lbl_status.config(text=f"狀態: 自我對弈落子 {display_move}...", foreground=UI_STATUS_WAIT)
                        threading.Thread(
                            target=self.execute_auto_play,
                            args=(display_move, p_color, True),
                            daemon=True,
                        ).start()
                    elif was_our_turn:
                        if is_auto_play:
                            self.lbl_status.config(text=f"狀態: 自動落子 {display_move}...", foreground=UI_STATUS_WAIT)
                            threading.Thread(
                                target=self.execute_auto_play,
                                args=(display_move, p_color, False),
                                daemon=True,
                            ).start()
                        elif self.auto_detect_opponent_var.get():
                            threading.Thread(target=self._auto_detect_manual_play_loop, daemon=True).start()
                        else:
                            self.lbl_status.config(text="狀態: 準備就緒", foreground=UI_STATUS_READY)
                    else:
                        # Analyzed opponent's turn (e.g. Auto-Detect was off)
                        if self.auto_detect_opponent_var.get():
                            threading.Thread(target=self._auto_detect_loop, daemon=True).start()
                        else:
                            self.lbl_status.config(text="狀態: 準備就緒", foreground=UI_STATUS_READY)

                elif mtype == "fen_update":
                    if msg.get("search_id") != self.current_search_id:
                        continue
                    fen = msg["fen"]
                    self.draw_board()
                    self.log_search_info(f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] === 分析盤面 ===")
                    self.log_search_info(f"FEN: {fen}")
                    self.log_search_info("-" * 110)

                elif mtype == "analysis_aborted":
                    self.__dict__.get("_search_origin_tabs", {}).pop(msg.get("search_id"), None)
                    if msg.get("search_id") == self.current_search_id:
                        self.analyzing = False
                        self.btn_analyze.config(state="normal")
                        self.btn_stop.config(state="disabled")

                elif mtype == "error":
                    messagebox.showerror("Error", msg["message"])
                    self.lbl_status.config(text="狀態: 發生錯誤", foreground=UI_STATUS_ERR)

                elif mtype == "log":
                    print(f"[LOG] {msg['message']}")

        except queue.Empty:
            pass

        self.after(20, self._process_queue)

    def draw_board(self):
        self.canvas.delete("all")

        is_flipped = (self.my_color_var.get() == 'b')

        if self.__dict__.get("board_pair") is not None:
            offset_x = 0
            offset_y = 0
        else:
            canvas_w = self.canvas.winfo_width()
            canvas_h = self.canvas.winfo_height()
            if canvas_w < 10 or canvas_h < 10:
                canvas_w = self.canvas_size
                canvas_h = self.canvas_size
            offset_x = max(0, (canvas_w - (self.square_size * 8)) // 2)
            offset_y = max(0, (canvas_h - (self.square_size * 8)) // 2)

        last_move = self.board.peek() if self.board.move_stack else None

        for rank in range(8):
            for file in range(8):
                display_rank = rank if is_flipped else (7 - rank)
                display_file = (7 - file) if is_flipped else file

                x1 = offset_x + display_file * self.square_size
                y1 = offset_y + display_rank * self.square_size
                x2 = x1 + self.square_size
                y2 = y1 + self.square_size

                square_idx = chess.square(file, rank)
                color = BOARD_COLORS[(rank + file) % 2]

                if last_move and square_idx in (last_move.from_square, last_move.to_square):
                    color = LAST_MOVE_COLOR

                if hasattr(self, 'selected_square') and self.selected_square == square_idx:
                    color = "#E0E68C"

                self.canvas.create_rectangle(x1, y1, x2, y2, fill=color, outline="")

                label_color = "#B58863" if (rank + file) % 2 == 1 else "#F0D9B5"
                coord_font = (UI_FONT_FAMILY, max(8, min(11, self.square_size // 6)), "bold")
                if display_file == 0:
                    self.canvas.create_text(x1 + 3, y1 + 2, text=str(rank + 1), anchor="nw", font=coord_font, fill=label_color)
                if display_rank == 7:
                    self.canvas.create_text(x2 - 3, y2 - 2, text=chr(ord('a') + file), anchor="se", font=coord_font, fill=label_color)

                piece = self.board.piece_at(square_idx)
                if piece:
                    if hasattr(self, 'dragging') and self.dragging and self.selected_square == square_idx:
                        continue

                    drawn_image = False
                    if hasattr(self, 'piece_images') and self.piece_images:
                        piece_key = f"{'w' if piece.color else 'b'}{piece.symbol().upper()}"
                        if piece_key in self.piece_images:
                            self.canvas.create_image(
                                x1 + self.square_size // 2,
                                y1 + self.square_size // 2,
                                image=self.piece_images[piece_key],
                                anchor="center"
                            )
                            drawn_image = True

                    if not drawn_image:
                        symbol = UNICODE_PIECES.get(piece.symbol())
                        self.canvas.create_text(
                            x1 + self.square_size // 2,
                            y1 + self.square_size // 2,
                            text=symbol,
                            font=("Segoe UI Symbol", 32)
                        )

        # Draw dragging piece at cursor
        if hasattr(self, 'dragging') and self.dragging and self.selected_square is not None:
            piece = self.board.piece_at(self.selected_square)
            if piece:
                drawn_image = False
                if hasattr(self, 'piece_images') and self.piece_images:
                    piece_key = f"{'w' if piece.color else 'b'}{piece.symbol().upper()}"
                    if piece_key in self.piece_images:
                        self.canvas.create_image(self.drag_x, self.drag_y, image=self.piece_images[piece_key], anchor="center")
                        drawn_image = True
                if not drawn_image:
                    symbol = UNICODE_PIECES.get(piece.symbol())
                    self.canvas.create_text(self.drag_x, self.drag_y, text=symbol, font=("Segoe UI Symbol", 32))

        # Draw MultiPV secondary arrows (#2 green, #3 amber) beneath the primary best-move arrow
        def _get_square_center(square):
            file_idx = chess.square_file(square)
            rank_idx = chess.square_rank(square)
            display_file = 7 - file_idx if is_flipped else file_idx
            display_rank = rank_idx if is_flipped else 7 - rank_idx
            x = offset_x + display_file * self.square_size + self.square_size // 2
            y = offset_y + display_rank * self.square_size + self.square_size // 2
            return x, y

        mpv_arrows = self.__dict__.get("multipv_arrows", [])
        if mpv_arrows and self._get_multipv_count() > 1:
            secondary_styles = {2: ("#22C55E", 3, (12, 15, 5)), 3: ("#F59E0B", 2, (10, 13, 4))}
            for rank, mv_obj in reversed(mpv_arrows):
                if rank not in secondary_styles:
                    continue
                if hasattr(self, "best_move_arrow") and self.best_move_arrow == mv_obj:
                    continue
                col, width, shape = secondary_styles[rank]
                try:
                    x1, y1 = _get_square_center(mv_obj.from_square)
                    x2, y2 = _get_square_center(mv_obj.to_square)
                    self.canvas.create_line(x1, y1, x2, y2, fill=col, width=width, arrow=tk.LAST, arrowshape=shape)
                except Exception:
                    pass

        # Draw recommended move blue arrow
        if hasattr(self, 'best_move_arrow') and self.best_move_arrow:
            move = self.best_move_arrow
            try:
                x1, y1 = _get_square_center(move.from_square)
                x2, y2 = _get_square_center(move.to_square)
                self.canvas.create_line(
                    x1, y1, x2, y2,
                    fill="#1E90FF",
                    width=5,
                    arrow=tk.LAST,
                    arrowshape=(16, 20, 6)
                )
            except Exception as e:
                print(f"Error drawing arrow: {e}")

        # Crisp subtle frame border around the 8x8 board
        board_px = self.square_size * 8
        self.canvas.create_rectangle(
            offset_x, offset_y, offset_x + board_px, offset_y + board_px,
            fill="", outline=UI_BORDER, width=1,
        )
        self.draw_eval_bar()

    def _bind_manual_events(self):
        canvas = self.__dict__.get("canvas")
        if canvas is not None:
            canvas.bind("<Button-1>", self.on_board_click)
            canvas.bind("<B1-Motion>", self.on_board_drag)
            canvas.bind("<ButtonRelease-1>", self.on_board_release)
        if self.__dict__.get("tk") is not None or "bind" in self.__dict__:
            self.bind("<Left>", self._on_manual_left_key)
            self.bind("<Right>", self._on_manual_right_key)
            self.bind("<space>", self._on_manual_space_key)

    def _unbind_manual_events(self):
        canvas = self.__dict__.get("canvas")
        if canvas is not None:
            canvas.unbind("<Button-1>")
            canvas.unbind("<B1-Motion>")
            canvas.unbind("<ButtonRelease-1>")
        if self.__dict__.get("tk") is not None or "unbind" in self.__dict__:
            self.unbind("<Left>")
            self.unbind("<Right>")
            self.unbind("<space>")

    def on_tab_changed(self, event=None):
        current_tab = self.notebook.index("current")
        if current_tab not in (0, 1):
            # Non-board tabs (Engine Settings / Log Console): never stop search or clear arrow
            self._unbind_manual_events()
            return

        prev_board_tab = self.__dict__.get("_active_board_tab", 0)
        if current_tab == prev_board_tab:
            # Returning from Engine/Console Tab back to the same board tab
            if current_tab == 1:
                self._bind_manual_events()
            else:
                self._unbind_manual_events()
            self._sync_board_toolbar_state()
            self.draw_board()
            return

        self._active_board_tab = current_tab
        if self.analyzing or self.auto_detecting_opponent:
            self.stop_analysis()

        if current_tab == 1:  # Manual Tab
            self.auto_play_var.set(False)
            self.auto_detect_opponent_var.set(False)
            self._cancel_auto_detect()

            self._bind_manual_events()

            self.manual_fen_var.set(self.board.fen())
            self.redo_stack = []
            self.selected_square = None
            self.best_move_arrow = None
            self._sync_board_toolbar_state()
            self.draw_board()
        else:
            self._unbind_manual_events()

            try:
                self._sync_ui_vars_from_board()
            except Exception:
                pass

            self.selected_square = None
            self.best_move_arrow = None
            self._sync_board_toolbar_state()
            self.draw_board()

    def _on_manual_left_key(self, event=None):
        if not self._is_text_input_focused():
            self.manual_undo()

    def _on_manual_right_key(self, event=None):
        if not self._is_text_input_focused():
            self.manual_redo()

    def _on_manual_space_key(self, event=None):
        if not self._is_text_input_focused():
            self.toggle_manual_eval()

    def get_square_from_coords(self, x, y):
        is_flipped = (self.my_color_var.get() == 'b')
        if self.__dict__.get("board_pair") is not None:
            offset_x = 0
            offset_y = 0
        else:
            canvas_w = self.canvas.winfo_width()
            canvas_h = self.canvas.winfo_height()
            offset_x = max(0, (canvas_w - (self.square_size * 8)) // 2)
            offset_y = max(0, (canvas_h - (self.square_size * 8)) // 2)

        file_x = (x - offset_x) // self.square_size
        rank_y = (y - offset_y) // self.square_size

        if file_x < 0 or file_x >= 8 or rank_y < 0 or rank_y >= 8:
            return None

        display_file = 7 - file_x if is_flipped else file_x
        display_rank = rank_y if is_flipped else 7 - rank_y

        return chess.square(display_file, display_rank)

    def on_board_click(self, event):
        self.canvas.focus_set()
        sq = self.get_square_from_coords(event.x, event.y)
        if sq is not None:
            piece = self.board.piece_at(sq)
            if self.selected_square is not None:
                if sq != self.selected_square:
                    promotion = None
                    p_piece = self.board.piece_at(self.selected_square)
                    if p_piece and p_piece.piece_type == chess.PAWN:
                        target_rank = chess.square_rank(sq)
                        if (p_piece.color == chess.WHITE and target_rank == 7) or (p_piece.color == chess.BLACK and target_rank == 0):
                            promotion = chess.QUEEN

                    move = chess.Move(self.selected_square, sq, promotion=promotion)
                    if move in self.board.legal_moves:
                        self.apply_move(move)
                        self.redo_stack = []
                        self.manual_fen_var.set(self.board.fen())
                        self.selected_square = None
                        self.dragging = False
                        self.best_move_arrow = None
                        self._sync_board_toolbar_state()
                        self.draw_board()
                        if self.live_eval_var.get():
                            self.start_manual_analysis()
                        return
                    else:
                        if piece and piece.color == self.board.turn:
                            self.selected_square = sq
                            self.dragging = True
                            self.drag_x = event.x
                            self.drag_y = event.y
                            self.draw_board()
                            return
                        else:
                            self.selected_square = None
                            self.dragging = False
                            self.draw_board()
                            return
                else:
                    self.dragging = True
                    self.drag_x = event.x
                    self.drag_y = event.y
                    self.draw_board()
                    return

            if piece and piece.color == self.board.turn:
                self.selected_square = sq
                self.dragging = True
                self.drag_x = event.x
                self.drag_y = event.y
                self.draw_board()

    def on_board_drag(self, event):
        if self.dragging and self.selected_square is not None:
            self.drag_x = event.x
            self.drag_y = event.y
            self.draw_board()

    def on_board_release(self, event):
        if self.dragging:
            self.dragging = False
            target_sq = self.get_square_from_coords(event.x, event.y)
            if target_sq is not None and target_sq != self.selected_square:
                promotion = None
                piece = self.board.piece_at(self.selected_square)
                if piece and piece.piece_type == chess.PAWN:
                    target_rank = chess.square_rank(target_sq)
                    if (piece.color == chess.WHITE and target_rank == 7) or (piece.color == chess.BLACK and target_rank == 0):
                        promotion = chess.QUEEN

                move = chess.Move(self.selected_square, target_sq, promotion=promotion)
                if move in self.board.legal_moves:
                    self.apply_move(move)
                    self.redo_stack = []
                    self.manual_fen_var.set(self.board.fen())
                    self.selected_square = None
                    self.best_move_arrow = None
                    self._sync_board_toolbar_state()
                    self.draw_board()
                    if self.live_eval_var.get():
                        self.start_manual_analysis()
                    return
            self.draw_board()

    def load_manual_fen(self):
        fen = self.manual_fen_var.get().strip()
        try:
            board = chess.Board(fen)
            self.init_game_from_board(board)
            self.redo_stack = []
            self.selected_square = None
            self.best_move_arrow = None
            self._reset_eval_bar()
            self._sync_board_toolbar_state()
            self.canvas.focus_set()
            self.draw_board()
            if self.live_eval_var.get():
                self.start_manual_analysis()
        except Exception as e:
            messagebox.showerror("Error", f"無效的 FEN (Invalid FEN): {e}")

    def clear_manual_board(self):
        if self.analyzing:
            self.stop_analysis()
        self.board.clear()
        self.game_pgn = chess.pgn.Game.from_board(self.board)
        self.game_node = self.game_pgn
        self.manual_fen_var.set(self.board.fen())
        self.redo_stack = []
        self.selected_square = None
        self.best_move_arrow = None
        self._reset_eval_bar()
        self._sync_board_toolbar_state()
        self.draw_board()

    def reset_manual_board(self):
        self.init_game_from_board(chess.Board())
        self.manual_fen_var.set(self.board.fen())
        self.redo_stack = []
        self.selected_square = None
        self.best_move_arrow = None
        self._reset_eval_bar()
        self._sync_board_toolbar_state()
        self.draw_board()
        if self.live_eval_var.get():
            self.start_manual_analysis()

    def flip_board(self):
        current = self.my_color_var.get()
        self.my_color_var.set('b' if current == 'w' else 'w')
        self.draw_board()
        self.draw_eval_bar()

    def start_manual_analysis(self):
        if self.warming_up:
            return
        if self.analyzing:
            self.engine.stop_calculation()

        if self._check_and_handle_game_over(self.board):
            return

        self._refresh_ui_snapshot()
        self.analyzing = True
        self.current_search_id += 1
        search_id = self.current_search_id
        self.__dict__.setdefault("_search_origin_tabs", {})[search_id] = 1

        self.btn_analyze.config(state="disabled")
        self.btn_stop.config(state="normal")
        self.lbl_status.config(text="狀態: 手動分析計算中...", foreground=UI_STATUS_BUSY)
        self.lbl_score.config(text="評分: 計算中...")
        self.lbl_bestmove.config(text="最佳著法: ...")
        self.lbl_pv.config(text="PV: ...")
        self._set_depth_meta("")
        self._reset_multipv_display()
        self.best_move_arrow = None

        self.log_search_info(f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] === 手動分析盤面 ===")
        self.log_search_info(f"FEN: {self.board.fen()}")
        self.log_search_info("-" * 110)

        position_cmd = self.build_uci_position_cmd(self.board)
        go_cmd = self._build_go_cmd()
        self.engine.start_search(
            position_cmd=position_cmd,
            go_cmd=go_cmd,
            search_id=search_id,
            own_book=self.use_book_var.get(),
            multi_pv=self._get_multipv_count(),
        )

    def manual_undo(self):
        if self._get_effective_board_tab() != 1:
            return
        if self.board.move_stack:
            move = self.board.pop()
            self.redo_stack.append(move)
            if self.game_node is not None and self.game_node.parent is not None:
                self.game_node = self.game_node.parent
            self.manual_fen_var.set(self.board.fen())
            self._sync_ui_vars_from_board()
            self.selected_square = None
            self.best_move_arrow = None
            self._sync_board_toolbar_state()
            self.draw_board()
            if self.live_eval_var.get():
                self.start_manual_analysis()

    def manual_redo(self):
        if self._get_effective_board_tab() != 1:
            return
        if self.redo_stack:
            move = self.redo_stack.pop()
            self.apply_move(move)
            self.manual_fen_var.set(self.board.fen())
            self.selected_square = None
            self.best_move_arrow = None
            self._sync_board_toolbar_state()
            self.draw_board()
            if self.live_eval_var.get():
                self.start_manual_analysis()

    def toggle_manual_eval(self):
        if self.notebook.index("current") != 1:
            return
        if self.analyzing:
            self.stop_analysis()
        else:
            self.start_manual_analysis()

    def write_to_console(self, text):
        if hasattr(self, 'console_text'):
            self.console_text.configure(state="normal")
            self.console_text.insert(tk.END, text + "\n")
            self.console_text.see(tk.END)
            self.console_text.configure(state="disabled")

    def log_search_info(self, text):
        try:
            with open(self.log_filename, "a", encoding="utf-8") as f:
                f.write(text + "\n")
        except Exception as e:
            print(f"Error writing to log file: {e}")

    def open_log_folder(self):
        try:
            os.startfile(self.logs_dir)
        except Exception as e:
            messagebox.showerror("Error", f"無法開啟日誌資料夾 (Cannot open log folder): {e}")

    def on_piece_style_selected(self, event=None):
        style = self.piece_style_var.get()
        script_dir = os.path.dirname(os.path.abspath(__file__))
        try:
            rec = self._ensure_recognizer()
            if style == "Custom":
                custom_dir = os.path.abspath(os.path.join(script_dir, "data", "templates", "custom"))
                if not os.path.exists(custom_dir) or not os.listdir(custom_dir):
                    messagebox.showwarning("Warning", "尚未學習自訂風格！請先點擊「學習」按鈕學習風格。")
                    self.piece_style_var.set("Universal (AI)" if rec.dnn_net is not None else "Default")
                    return
                rec.set_recognition_mode("custom")
            elif style == "Default":
                rec.set_recognition_mode("default")
            else:
                rec.set_recognition_mode("universal")
        except Exception as e:
            messagebox.showerror("Error", f"切換辨識模式失敗: {e}")
            self.piece_style_var.set("Default")

        self.load_piece_images()
        self.draw_board()

    def learn_piece_style(self):
        """
        一鍵從當前螢幕起始盤面學習 12 種自訂棋子圖示風格。
        """
        if self.warming_up:
            messagebox.showwarning("Warning", "引擎正在熱機中，請稍候... (Engine Warming Up)")
            return

        color_desc = "白方在下方、黑方在上方" if self.my_color_var.get() == 'w' else "黑方在下方、白方在上方"
        confirm = messagebox.askyesno(
            "學習自訂棋子風格",
            f"請確認：\n1. 網頁棋盤已重置為「新遊戲 (Starting Position)」位置。\n2. 視角為：{color_desc}。\n\n確認已就緒並開始學習？"
        )
        if not confirm:
            return

        try:
            rec = self._ensure_recognizer()
            screenshot = rec.capture_screen()
            board_img = rec.get_warped_board(screenshot) if rec.manual_calibrated else None
            if board_img is None:
                board_img = rec.find_board(screenshot, exclude_rect=self.get_exclude_rect())

            if board_img is None:
                messagebox.showerror("Error", "找不到棋盤！請確認網頁棋盤完整顯示於螢幕上，或先使用「預覽與手動校正」對齊。")
                return

            rec.learn_pieces_from_board(board_img, player_color=self.my_color_var.get())
            self.piece_style_var.set("Custom")
            self.load_piece_images()
            self.draw_board()

            messagebox.showinfo("Success", "自訂棋子風格學習成功！\n模板已自動儲存至 data/templates/custom/ 並啟用。")
        except Exception as e:
            traceback.print_exc()
            messagebox.showerror("Error", f"學習棋子風格失敗: {e}")

    def open_calibration_window(self):
        """
        開啟手動校正與螢幕預覽視窗。
        """
        if self.warming_up:
            messagebox.showwarning("Warning", "引擎正在熱機中，請稍候... (Engine Warming Up)")
            return

        try:
            rec = self._ensure_recognizer()
            screenshot = rec.capture_screen()
            # If not yet detected, run auto-detection once so the 4 handles snap onto the board automatically!
            if rec.inv_M is None:
                rec.find_board(screenshot, exclude_rect=self.get_exclude_rect(), verbose=False)
        except Exception as e:
            messagebox.showerror("Error", f"無法擷取螢幕 (Capture Failed): {e}")
            return

        calib_win = tk.Toplevel(self)
        calib_win.title("螢幕預覽與手動校正")
        calib_win.geometry("980x640")
        calib_win.configure(bg=UI_BG)
        calib_win.attributes('-topmost', True)
        calib_win.after(20, lambda: _apply_windows_dark_titlebar(calib_win))

        lbl_desc = ttk.Label(
            calib_win,
            text="說明：青色外框為目前偵測到的棋盤範圍。可拖曳四個圓點微調對齊網頁棋盤四角，完成後點選「套用校正」。",
            foreground=UI_ACCENT,
            font=(UI_FONT_FAMILY, UI_FONT_SIZE, "bold"),
        )
        lbl_desc.pack(fill="x", padx=12, pady=(10, 6))

        import cv2
        import numpy as np
        screen_h, screen_w, _ = screenshot.shape
        scale = min(950 / screen_w, 500 / screen_h)
        preview_w = int(screen_w * scale)
        preview_h = int(screen_h * scale)

        preview_img = cv2.resize(screenshot, (preview_w, preview_h))
        preview_pil = Image.fromarray(cv2.cvtColor(preview_img, cv2.COLOR_BGR2RGB))
        preview_tk = ImageTk.PhotoImage(preview_pil)

        canvas = tk.Canvas(
            calib_win, width=preview_w, height=preview_h,
            bg="#141416", bd=0, highlightthickness=1, highlightbackground=UI_BORDER,
        )
        canvas.pack(padx=12, pady=4)
        canvas.image = preview_tk
        canvas.create_image(0, 0, image=preview_tk, anchor="nw")

        points = []
        if rec.inv_M is not None:
            w_val = rec.board_side_length
            corners_warped = np.array([[[0, 0]], [[w_val, 0]], [[w_val, w_val]], [[0, w_val]]], dtype="float32")
            corners_screen = cv2.perspectiveTransform(corners_warped, rec.inv_M)
            for i in range(4):
                px = max(0, min(preview_w, int(corners_screen[i][0][0] * scale)))
                py = max(0, min(preview_h, int(corners_screen[i][0][1] * scale)))
                points.append([px, py])
        else:
            cx, cy = preview_w // 2, preview_h // 2
            size = min(preview_w, preview_h) // 4
            points = [
                [cx - size, cy - size],
                [cx + size, cy - size],
                [cx + size, cy + size],
                [cx - size, cy + size],
            ]

        active_handle = None
        handle_radius = 9

        def draw_calibration():
            canvas.delete("overlay")
            coords = []
            for p in points:
                coords.extend(p)
            canvas.create_polygon(coords, fill="", outline=UI_ACCENT, width=2, tags="overlay")
            for idx, p in enumerate(points):
                canvas.create_oval(
                    p[0] - handle_radius, p[1] - handle_radius,
                    p[0] + handle_radius, p[1] + handle_radius,
                    fill="#EF4444", outline="#FFFFFF", width=2, tags="overlay"
                )
                canvas.create_text(p[0], p[1], text=str(idx + 1), fill="white", font=(UI_FONT_FAMILY, 8, "bold"), tags="overlay")

        def get_nearest_handle(event):
            nonlocal active_handle
            for idx, p in enumerate(points):
                if np.hypot(p[0] - event.x, p[1] - event.y) < 16:
                    active_handle = idx
                    return
            active_handle = None

        def drag_handle(event):
            if active_handle is not None:
                x = max(0, min(preview_w, event.x))
                y = max(0, min(preview_h, event.y))
                points[active_handle] = [x, y]
                draw_calibration()

        def release_handle(event):
            nonlocal active_handle
            active_handle = None

        canvas.bind("<Button-1>", get_nearest_handle)
        canvas.bind("<B1-Motion>", drag_handle)
        canvas.bind("<ButtonRelease-1>", release_handle)

        draw_calibration()

        btn_frame = ttk.Frame(calib_win)
        btn_frame.pack(fill="x", padx=12, pady=10)

        def apply_calibration():
            orig_points = np.array([[p[0] / scale, p[1] / scale] for p in points], dtype="float32")
            sorted_rect = rec._sort_quad_points(orig_points)

            side_length = rec.board_side_length
            dst = np.array([[0, 0], [side_length - 1, 0], [side_length - 1, side_length - 1], [0, side_length - 1]], dtype="float32")
            rec.M = cv2.getPerspectiveTransform(sorted_rect, dst)
            rec.inv_M = cv2.getPerspectiveTransform(dst, sorted_rect)
            rec.manual_calibrated = True

            self.lbl_status.config(text="狀態: 手動校正棋盤完成", foreground=UI_STATUS_READY)
            self.draw_board()
            calib_win.destroy()
            messagebox.showinfo("Success", "棋盤校正成功！\n棋盤邊界已鎖定完成。")

        ttk.Button(btn_frame, text="套用校正", style="Accent.TButton", command=apply_calibration).pack(side="right", padx=(6, 0))
        ttk.Button(btn_frame, text="取消", command=calib_win.destroy).pack(side="right")

    def on_closing(self):
        self._cancel_auto_detect()
        self.engine.quit_engine()
        self.destroy()


if __name__ == "__main__":
    app = ChessVisionApp()
    app.protocol("WM_DELETE_WINDOW", app.on_closing)
    app.mainloop()
