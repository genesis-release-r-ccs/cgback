"""Zero-dependency isolf-style terminal UI for the CGBack CLI.

Renders a teal->blue->violet gradient wordmark, sectioned status rows, thread-safe
live Braille/ASCII spinners on TTY stderr, warnings/errors, and height-balanced
rounded summary panels — adapting automatically to TrueColor / 256 / 16 / plain,
NO_COLOR, TERM=dumb, stream encoding, --no-color, --ascii, --quiet, --verbose,
and narrow terminals.
"""

from __future__ import annotations

import enum
import math
import os
import shutil
import sys
import threading
import time
import unicodedata
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TextIO

# Universal mid-luminance palette (WCAG >= 3.2:1 on BOTH dark and light terminals)
GRADIENT: tuple[tuple[int, int, int], ...] = (
    (13, 148, 136),   # teal-600
    (59, 130, 246),   # blue-500
    (139, 92, 246),   # violet-500
)
BORDER_ACCENT: tuple[int, int, int] = (13, 148, 136)   # teal-600
TITLE_ACCENT: tuple[int, int, int] = (8, 145, 178)     # cyan-600

STAGE_COLOR_MAP: dict[str, tuple[int, int, int]] = {
    "load": (59, 130, 246),       # blue-500
    "setup": (59, 130, 246),      # blue-500
    "check": (5, 150, 105),       # emerald-600
    "sample": (5, 150, 105),      # emerald-600
    "hydrogens": (217, 119, 6),   # amber-600
    "refine": (236, 72, 153),     # pink-500
    "minimize": (139, 92, 246),   # violet-500
    "write": (13, 148, 136),      # teal-600
}
_STAGE_COLOR_FALLBACK: tuple[tuple[int, int, int], ...] = (
    (59, 130, 246),
    (5, 150, 105),
    (217, 119, 6),
    (236, 72, 153),
    (139, 92, 246),
    (13, 148, 136),
)

# Standard ANSI 16-color foreground codes (chromatic 31-36 respect light/dark terminal themes)
_ANSI16_CHROMATIC: tuple[tuple[int, tuple[int, int, int]], ...] = (
    (31, (205, 49, 49)),   # red
    (32, (13, 188, 121)),  # green
    (33, (229, 181, 16)),  # yellow/amber
    (34, (36, 114, 200)),  # blue
    (35, (188, 63, 188)),  # magenta/violet
    (36, (17, 168, 205)),  # cyan/teal
)

# ANSI Shadow wordmark for CGBACK with uniform 1-space inter-letter kerning (54 visible cells)
WORDMARK: tuple[str, ...] = (
    " ██████╗  ██████╗  ██████╗   █████╗   ██████╗ ██╗  ██╗",
    "██╔════╝ ██╔════╝  ██╔══██╗ ██╔══██╗ ██╔════╝ ██║ ██╔╝",
    "██║      ██║  ███╗ ██████╔╝ ███████║ ██║      █████╔╝ ",
    "██║      ██║   ██║ ██╔══██╗ ██╔══██║ ██║      ██╔═██╗ ",
    "╚██████╗ ╚██████╔╝ ██████╔╝ ██║  ██║ ╚██████╗ ██║  ██╗",
    " ╚═════╝  ╚═════╝  ╚═════╝  ╚═╝  ╚═╝  ╚═════╝ ╚═╝  ╚═╝",
)

_ASCII_TRANSLITERATION: dict[str, str] = {
    "Å": "A",
    "→": "->",
    "·": "|",
    "—": "--",
    "–": "-",
    "✓": "+",
    "✗": "x",
    "▲": "!",
    "⚠": "!",
    "…": "...",
    "×": "x",
}


class ColorDepth(enum.Enum):
    NONE = 0
    ANSI16 = 1
    ANSI256 = 2
    TRUE = 3


def detect_color_depth(
    color_enabled: bool, env: Mapping[str, str] | None = None
) -> ColorDepth:
    if not color_enabled:
        return ColorDepth.NONE
    environ = os.environ if env is None else env
    term = environ.get("TERM", "").lower()
    if term == "dumb":
        return ColorDepth.NONE
    colorterm = environ.get("COLORTERM", "").lower()
    if (
        "truecolor" in colorterm
        or "24bit" in colorterm
        or "WT_SESSION" in environ
        or term.endswith("-direct")
    ):
        return ColorDepth.TRUE
    if "256" in term:
        return ColorDepth.ANSI256
    return ColorDepth.ANSI16


def rgb_to_256(r: int, g: int, b: int) -> int:
    """Nearest xterm-256 index comparing both the 6x6x6 color cube and 24-step grayscale ramp."""
    levels = (0, 95, 135, 175, 215, 255)

    def _nearest_idx(v: int) -> int:
        return min(range(6), key=lambda i: abs(v - levels[i]))

    ri, gi, bi = _nearest_idx(r), _nearest_idx(g), _nearest_idx(b)
    cube_idx = 16 + 36 * ri + 6 * gi + bi
    cr, cg, cb = levels[ri], levels[gi], levels[bi]
    cube_d2 = (r - cr) ** 2 + (g - cg) ** 2 + (b - cb) ** 2

    gray_avg = (r + g + b) / 3.0
    gray_step = max(0, min(23, round((gray_avg - 8.0) / 10.0)))
    gv = 8 + 10 * gray_step
    gray_d2 = (r - gv) ** 2 + (g - gv) ** 2 + (b - gv) ** 2
    if gray_d2 < cube_d2:
        return 232 + gray_step
    return cube_idx


def rgb_to_16(r: int, g: int, b: int) -> int:
    """Nearest theme-friendly standard ANSI foreground code (31-36 for chromatic colors)."""
    if max(r, g, b) - min(r, g, b) < 25:
        avg = (r + g + b) // 3
        return 90 if avg < 140 else 37
    best_code = 36
    best_d2 = 10**9
    for code, (cr, cg, cb) in _ANSI16_CHROMATIC:
        d2 = (r - cr) ** 2 + (g - cg) ** 2 + (b - cb) ** 2
        if d2 < best_d2:
            best_d2 = d2
            best_code = code
    return best_code


def lerp_rgb(
    a: tuple[int, int, int], b: tuple[int, int, int], t: float
) -> tuple[int, int, int]:
    t_c = max(0.0, min(1.0, t))
    return (
        round(a[0] + (b[0] - a[0]) * t_c),
        round(a[1] + (b[1] - a[1]) * t_c),
        round(a[2] + (b[2] - a[2]) * t_c),
    )


def paint(text: str, code: str, color: bool) -> str:
    if not text or not color or not code:
        return text
    return f"\x1b[{code}m{text}\x1b[0m"


def _rgb_sgr_code(
    color_rgb: tuple[int, int, int], depth: ColorDepth, *, bold: bool = False
) -> str:
    if depth == ColorDepth.NONE:
        return ""
    pre = "1;" if bold else ""
    r, g, b = color_rgb
    if depth == ColorDepth.TRUE:
        return f"{pre}38;2;{r};{g};{b}"
    if depth == ColorDepth.ANSI256:
        return f"{pre}38;5;{rgb_to_256(r, g, b)}"
    return f"{pre}{rgb_to_16(r, g, b)}"


def rgb(
    text: str,
    color_rgb: tuple[int, int, int],
    depth: ColorDepth,
    *,
    bold: bool = False,
) -> str:
    if not text or depth == ColorDepth.NONE:
        return text
    code = _rgb_sgr_code(color_rgb, depth, bold=bold)
    return f"\x1b[{code}m{text}\x1b[0m"


def display_width(text: str) -> int:
    """Measure visible terminal cell width (handles CSI, OSC, combining marks, and wide chars)."""
    width = 0
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "\x1b" and i + 1 < n:
            nxt = text[i + 1]
            if nxt == "[":
                # CSI sequence: ESC '[' ... final byte in 0x40..0x7E
                i += 2
                while i < n and not (0x40 <= ord(text[i]) <= 0x7E):
                    i += 1
                i += 1
                continue
            if nxt == "]":
                # OSC sequence: ESC ']' ... BEL (\x07) or ST (ESC \)
                i += 2
                while i < n:
                    if text[i] == "\x07":
                        i += 1
                        break
                    if text[i] == "\x1b" and i + 1 < n and text[i + 1] == "\\":
                        i += 2
                        break
                    i += 1
                continue
        cat = unicodedata.category(ch)
        if cat in ("Mn", "Me", "Cf", "Cc"):
            i += 1
            continue
        if unicodedata.east_asian_width(ch) in ("W", "F"):
            width += 2
        else:
            width += 1
        i += 1
    return width


def sanitize_ascii(text: str) -> str:
    out = text
    for src, dst in _ASCII_TRANSLITERATION.items():
        if src in out:
            out = out.replace(src, dst)
    return out.encode("ascii", errors="replace").decode("ascii")


def thousands(n: int) -> str:
    return f"{n:,}"


def plural(n: int, singular: str, plural_form: str | None = None) -> str:
    word = singular if n == 1 else (plural_form if plural_form is not None else f"{singular}s")
    return f"{thousands(n)} {word}"


def hamilton_percentages(values: list[float]) -> list[int]:
    """Apportion non-negative stage durations into integer percentages summing to 100%."""
    if not values:
        return []
    clean = [
        float(v) if (math.isfinite(float(v)) and float(v) > 0.0) else 0.0
        for v in values
    ]
    total = sum(clean)
    if total <= 0.0:
        return [0] * len(values)
    raw = [(v / total) * 100.0 for v in clean]
    floors = [int(x) for x in raw]
    remainder = 100 - sum(floors)
    if remainder > 0:
        order = sorted(range(len(clean)), key=lambda i: (raw[i] - floors[i], clean[i]), reverse=True)
        for idx in order[:remainder]:
            floors[idx] += 1
    return floors


def render_proportion_bar(
    pct: float,
    pct_int: int,
    *,
    bar_width: int = 10,
    color_rgb: tuple[int, int, int],
    depth: ColorDepth,
    color: bool,
    unicode_mode: bool,
) -> str:
    """Render a solid 10-cell proportion bar (█/░ in Unicode, #/. in ASCII, zero sub-block holes)."""
    if pct_int <= 0 or pct <= 0.0:
        empty_char = "░" if unicode_mode else "."
        return empty_char * bar_width if unicode_mode else paint(empty_char * bar_width, "2", color)

    on = max(0, min(bar_width, round((pct / 100.0) * bar_width)))
    if unicode_mode:
        if on == 0:
            return "░" * bar_width
        return rgb("█" * on, color_rgb, depth) + ("░" * (bar_width - on))

    if on == 0:
        return paint("." * bar_width, "2", color)
    return rgb("#" * on, color_rgb, depth) + paint("." * (bar_width - on), "2", color)


@dataclass(frozen=True)
class Glyphs:
    ok: str
    warn: str
    fail: str
    dot: str
    arrow: str
    fill: str
    empty: str
    dash: str


def get_glyphs(unicode_mode: bool) -> Glyphs:
    if unicode_mode:
        # Strictly 1-cell non-emoji glyphs (▲ U+25B2 has Emoji=No, avoiding 2-cell ⚠ box drift)
        return Glyphs(
            ok="✓",
            warn="▲",
            fail="✗",
            dot="·",
            arrow="→",
            fill="█",
            empty="░",
            dash="─",
        )
    return Glyphs(
        ok="+",
        warn="!",
        fail="x",
        dot="|",
        arrow="->",
        fill="#",
        empty=".",
        dash="-",
    )


def gradient_line(text: str, width: int, depth: ColorDepth) -> str:
    """Apply left-to-right gradient with adjacent SGR run-coalescing (no bold on block glyphs)."""
    if depth == ColorDepth.NONE:
        return text
    denom = max(1, width - 1)
    bold_flag = depth == ColorDepth.ANSI16
    out: list[str] = []
    cur_code: str | None = None
    buf: list[str] = []

    def _flush() -> None:
        nonlocal cur_code
        if buf:
            chunk = "".join(buf)
            if cur_code:
                out.append(f"\x1b[{cur_code}m{chunk}\x1b[0m")
            else:
                out.append(chunk)
            buf.clear()

    for i, ch in enumerate(text):
        if ch == " ":
            if cur_code is not None:
                _flush()
                cur_code = None
            buf.append(" ")
            continue
        t = min(1.0, max(0.0, i / denom))
        c = (
            lerp_rgb(GRADIENT[0], GRADIENT[1], t * 2.0)
            if t < 0.5
            else lerp_rgb(GRADIENT[1], GRADIENT[2], (t - 0.5) * 2.0)
        )
        code = _rgb_sgr_code(c, depth, bold=bold_flag)
        if code != cur_code:
            _flush()
            cur_code = code
        buf.append(ch)
    _flush()
    return "".join(out)


def render_panel(
    title: str,
    rows: list[str],
    *,
    unicode_mode: bool,
    depth: ColorDepth,
    min_inner_width: int = 0,
) -> list[str]:
    if not unicode_mode:
        title = sanitize_ascii(title)
        rows = [r if r == "__DIVIDER__" else sanitize_ascii(r) for r in rows]
    tl, tr, bl, br, h, v = (
        ("╭", "╮", "╰", "╯", "─", "│") if unicode_mode else ("+", "+", "+", "+", "-", "|")
    )
    row_max = max((display_width(r) for r in rows if r != "__DIVIDER__"), default=0)
    inner = max(row_max, display_width(title) + 2, min_inner_width)
    span = inner + 2
    trail = max(0, inner - display_width(title) - 1)

    top = (
        rgb(f"{tl}{h} ", BORDER_ACCENT, depth)
        + rgb(title, TITLE_ACCENT, depth, bold=True)
        + rgb(f" {h * trail}{tr}", BORDER_ACCENT, depth)
    )
    edge = rgb(v, BORDER_ACCENT, depth)
    out = [top]
    for row in rows:
        if row == "__DIVIDER__":
            div_line = rgb(h * inner, BORDER_ACCENT, depth)
            out.append(f"{edge} {div_line} {edge}")
        else:
            pad = max(0, inner - display_width(row))
            out.append(f"{edge} {row}{' ' * pad} {edge}")
    out.append(rgb(f"{bl}{h * span}{br}", BORDER_ACCENT, depth))
    return out


def hjoin_panels(left: list[str], right: list[str], gap: int = 2) -> list[str]:
    height = max(len(left), len(right))
    w_left = display_width(left[0]) if left else 0
    spacer = " " * gap
    joined: list[str] = []
    for i in range(height):
        la = left[i] if i < len(left) else " " * w_left
        if i < len(right):
            joined.append(f"{la}{spacer}{right[i]}")
        else:
            joined.append(la)
    return joined


def _truncate_cells(text: str, max_cells: int, unicode_mode: bool) -> str:
    if max_cells <= 0:
        return ""
    if display_width(text) <= max_cells:
        return text
    ellipsis = "…" if unicode_mode else "..."
    ell_w = display_width(ellipsis)
    if max_cells <= ell_w:
        return ellipsis[:max_cells]
    budget = max_cells - ell_w
    acc: list[str] = []
    used = 0
    for ch in text:
        cw = display_width(ch)
        if used + cw > budget:
            break
        acc.append(ch)
        used += cw
    return "".join(acc) + ellipsis


class Spinner:
    """Thread-safe Braille/ASCII spinner synchronized with Reporter._emit()."""

    def __init__(
        self,
        message: str,
        *,
        stream: TextIO,
        lock: threading.RLock,
        enabled: bool,
        color: bool,
        depth: ColorDepth,
        unicode_mode: bool,
        term_width_fn: Callable[[], int],
        on_finish: Callable[[Spinner], None] | None = None,
        interval: float = 0.08,
    ) -> None:
        self._stream = stream
        self._lock = lock
        self._enabled = enabled
        self._color = color
        self._depth = depth
        self._unicode_mode = unicode_mode
        self._term_width_fn = term_width_fn
        self._on_finish = on_finish
        self._interval = interval
        self._ticks = (
            ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")
            if unicode_mode
            else ("|", "/", "-", "\\")
        )
        self._message = message
        self._stop_event = threading.Event()
        self.drew = False
        self._thread: threading.Thread | None = None
        if enabled:
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()

    def update(self, message: str) -> None:
        if not self._enabled:
            return
        with self._lock:
            self._message = message

    def clear_line_locked(self) -> None:
        """Clear the live spinner line while holding ``self._lock``."""
        if self.drew:
            try:
                self._stream.write("\r\x1b[2K")
                self._stream.flush()
            except OSError:
                pass
            self.drew = False

    def _run(self) -> None:
        frame = 0
        while not self._stop_event.wait(self._interval):
            with self._lock:
                if self._stop_event.is_set():
                    break
                msg = self._message
                if not self._unicode_mode:
                    msg = sanitize_ascii(msg)
                max_msg_w = max(10, self._term_width_fn() - 7)
                msg = _truncate_cells(msg, max_msg_w, self._unicode_mode)
                tick = self._ticks[frame % len(self._ticks)]
                frame += 1
                styled_tick = rgb(tick, BORDER_ACCENT, self._depth) if self._color else tick
                try:
                    self._stream.write(f"\r\x1b[2K    {styled_tick} {msg}")
                    self._stream.flush()
                    self.drew = True
                except OSError:
                    break
        with self._lock:
            self.clear_line_locked()

    def finish(self) -> None:
        if self._thread is not None:
            self._stop_event.set()
            self._thread.join(timeout=1.0)
            self._thread = None
        if self._on_finish is not None:
            self._on_finish(self)

    def __enter__(self) -> Spinner:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.finish()


@dataclass
class RunSummaryData:
    output_label: str
    chains: int
    residues: int
    heavy_atoms: int
    hydrogen_atoms: int
    hetatms: int
    disulfides: int
    total_artifacts: int
    clashes: int
    ring_penetrations: int
    chirality_errors: int
    peptide_errors: int
    model: str | None
    device: str
    precision: str
    seed: int | None
    num_frames: int
    timings_s: dict[str, float]
    check_only: bool = False
    minimization_ran: bool = False
    initial_energy_kj: float | None = None
    final_energy_kj: float | None = None
    next_hint: str | None = None
    bond_errors: int = 0
    unfixable_ca_clashes: int = 0


def _stream_supports_unicode(stream: TextIO) -> bool:
    enc = getattr(stream, "encoding", None)
    if not enc:
        return True
    try:
        "█╔═╗╭╮✓▲·→".encode(enc)
        return True
    except (UnicodeEncodeError, LookupError):
        return False


class Reporter:
    """Stateful, thread-safe CLI reporter styled after bondrewd/isolf."""

    def __init__(
        self,
        *,
        version: str,
        stream: TextIO | None = None,
        color: bool | None = None,
        depth: ColorDepth | None = None,
        unicode_mode: bool = True,
        quiet: bool = False,
        verbose: bool = False,
        terminal_width: int | None = None,
        env: Mapping[str, str] | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.version = version
        self.stream: TextIO = stream if stream is not None else sys.stderr
        self._env = os.environ if env is None else env
        self._clock = clock
        self._lock = threading.RLock()
        self._active_spinner: Spinner | None = None
        self._has_section = False

        is_tty = bool(getattr(self.stream, "isatty", lambda: False)())
        term_dumb = self._env.get("TERM", "").lower() == "dumb"
        env_no_color = bool(self._env.get("NO_COLOR", ""))

        if color is None:
            self.color = is_tty and not env_no_color and not term_dumb
        else:
            self.color = bool(color) and not term_dumb

        self.depth = depth if depth is not None else detect_color_depth(self.color, env=self._env)
        if self.depth == ColorDepth.NONE:
            self.color = False
        if not self.color:
            self.depth = ColorDepth.NONE

        self.unicode_mode = bool(unicode_mode) and _stream_supports_unicode(self.stream)
        self.quiet = quiet
        self.verbose = verbose
        self.is_tty = is_tty and not term_dumb
        self.glyphs = get_glyphs(self.unicode_mode)
        self._terminal_width = terminal_width
        self._start_time = self._clock()

    def _term_width(self) -> int:
        if self._terminal_width is not None:
            return self._terminal_width
        cols_env = self._env.get("COLUMNS", "").strip()
        if cols_env.isdigit() and int(cols_env) > 0:
            return int(cols_env)
        if self.is_tty:
            try:
                return os.get_terminal_size(self.stream.fileno()).columns
            except (OSError, ValueError, AttributeError):
                pass
        return shutil.get_terminal_size((100, 24)).columns

    def _emit(self, line: str = "") -> None:
        text = line if self.unicode_mode else sanitize_ascii(line)
        with self._lock:
            if self._active_spinner is not None:
                self._active_spinner.clear_line_locked()
            self.stream.write(f"{text}\n")
            self.stream.flush()

    def _accent(self, text: str, *, bold: bool = False) -> str:
        return rgb(text, BORDER_ACCENT, self.depth, bold=bold)

    def header(self) -> None:
        if self.quiet:
            return
        self._emit()
        ver_str = f"v{self.version}"
        term_w = self._term_width()
        wm_width = max(display_width(line) for line in WORDMARK)
        side_1 = "all-atom backmapping"
        side_2 = f"proteins {self.glyphs.dot} complexes {self.glyphs.dot} trajectories"
        max_side = max(display_width(ver_str), display_width(side_1), display_width(side_2))

        if self.unicode_mode and term_w >= 2 + wm_width:
            show_side = term_w >= 2 + wm_width + 2 + max_side
            for i, line in enumerate(WORDMARK):
                suffix = ""
                if show_side:
                    if i == 2:
                        suffix = f"  {self._accent(ver_str, bold=True)}"
                    elif i == 3:
                        suffix = f"  {side_1}"
                    elif i == 4:
                        suffix = f"  {paint(side_2, '2', self.color)}"
                rendered = gradient_line(line, wm_width, self.depth)
                if not suffix:
                    rendered = rendered.rstrip(" ")
                self._emit(f"  {rendered}{suffix}")
            if not show_side:
                tag = f"{side_1} {self.glyphs.dot} {ver_str}"
                self._emit(f"  {paint(tag, '2', self.color)}")
            self._emit()
        else:
            self._emit(f"  {paint('cgback', '1', self.color)} {paint(ver_str, '2', self.color)}")
            self._emit()

    def section(self, name: str, detail: str = "") -> None:
        if self.quiet:
            return
        if self._has_section:
            self._emit()
        self._has_section = True
        if detail and detail != ".":
            self._emit(f"  {paint(name, '1', self.color)}  {self._accent(detail)}")
        else:
            self._emit(f"  {paint(name, '1', self.color)}")

    def ok(self, label: str, detail: str) -> None:
        self.status(label, detail, ok=True)

    def status(self, label: str, detail: str, *, ok: bool = True) -> None:
        if self.quiet:
            return
        mark = (
            paint(self.glyphs.ok, "32", self.color)
            if ok
            else paint(self.glyphs.warn, "33", self.color)
        )
        if not label:
            self._emit(f"    {mark} {detail}")
        else:
            lab = paint(f"{label:<10}", "1", self.color)
            self._emit(f"    {mark} {lab} {detail}")

    def info_row(self, label: str, detail: str, *, force: bool = False) -> None:
        """Dim detail row shown in verbose (or forced debug) mode."""
        if self.quiet or (not self.verbose and not force):
            return
        lab = paint(f"{label:<10}", "2", self.color)
        self._emit(f"      {lab} {paint(detail, '2', self.color)}")

    def warn(self, msg: str) -> None:
        indent = "  " if self.quiet else "    "
        mark = paint(self.glyphs.warn, "33", self.color)
        self._emit(f"{indent}{mark} {msg}")

    def error(self, msg: str) -> None:
        mark = self.glyphs.fail
        lines = str(msg).splitlines() or [str(msg)]
        self._emit(f"  {paint(f'{mark} {lines[0]}', '1;31', self.color)}")
        for extra in lines[1:]:
            self._emit(f"    {paint(extra, '31', self.color)}")

    def write_section(self, files: list[tuple[str, str]], target_dir: str = "") -> None:
        if self.quiet or not files:
            return
        self.section("Write", target_dir)
        for role, label in files:
            # 4 + 12 + 1 = col 17, aligned vertically with ok() detail text
            role_fmt = paint(f"{role:<12}", "2", self.color)
            self._emit(f"    {role_fmt} {label}")

    def spin(self, message: str, *, interval: float = 0.08) -> Spinner:
        enabled = (not self.quiet) and self.is_tty

        def _clear_active(sp: Spinner) -> None:
            with self._lock:
                if self._active_spinner is sp:
                    self._active_spinner = None

        sp = Spinner(
            message,
            stream=self.stream,
            lock=self._lock,
            enabled=enabled,
            color=self.color,
            depth=self.depth,
            unicode_mode=self.unicode_mode,
            term_width_fn=self._term_width,
            on_finish=_clear_active,
            interval=interval,
        )
        if enabled:
            with self._lock:
                self._active_spinner = sp
        return sp

    def summary(self, data: RunSummaryData) -> None:
        g = self.glyphs
        total_atoms = data.heavy_atoms + data.hydrogen_atoms
        total_time = sum(data.timings_s.values())
        if total_time <= 0.0:
            total_time = max(0.0, self._clock() - self._start_time)

        if self.quiet:
            is_clean = data.total_artifacts == 0 and data.unfixable_ca_clashes == 0
            if is_clean:
                art_txt = "0 artifacts"
            elif data.total_artifacts == 0:
                art_txt = plural(
                    data.unfixable_ca_clashes, "unfixable CA clash", "unfixable CA clashes"
                )
            else:
                art_txt = plural(data.total_artifacts, "artifact")
            parts = [
                data.output_label,
                plural(data.residues, "residue"),
                plural(total_atoms, "atom"),
                art_txt,
                f"{total_time:.2f}s",
            ]
            if data.num_frames > 1:
                parts.insert(1, plural(data.num_frames, "frame"))
            mark = (
                paint(g.ok, "32", self.color)
                if is_clean
                else paint(g.warn, "33", self.color)
            )
            self._emit(f"  {mark} " + f" {g.dot} ".join(parts))
            return

        def key(k: str) -> str:
            return paint(f"{k:<10}", "2", self.color)

        # Left panel: structure body + divider + quality footer (mirrors timing's divider + total)
        struct_body: list[str] = []
        chains_val = thousands(data.chains)
        if data.disulfides > 0:
            ss_note = paint(f"({thousands(data.disulfides)} S-S)", "2", self.color)
            chains_val = f"{chains_val} {ss_note}"
        struct_body.append(f"{key('chains')} {chains_val}")

        res_val = thousands(data.residues)
        if data.num_frames > 1:
            fr_note = paint(f"({plural(data.num_frames, 'frame')})", "2", self.color)
            res_val = f"{res_val} {fr_note}"
        struct_body.append(f"{key('residues')} {res_val}")

        atom_parts = [f"{thousands(data.hydrogen_atoms)} H"]
        if data.hetatms > 0:
            atom_parts.append(f"{thousands(data.hetatms)} het")
        h_note = paint(f"({f' {g.dot} '.join(atom_parts)})", "2", self.color)
        struct_body.append(f"{key('atoms')} {thousands(total_atoms)} {h_note}")

        if not data.check_only and data.model is not None:
            seed_txt = f"seed {data.seed}" if data.seed is not None else "unseeded"
            model_meta = f"{data.model} {g.dot} {data.device}"
            if data.precision != "fp32":
                model_meta += f" {g.dot} {data.precision}"
            model_meta += f" {g.dot} {seed_txt}"
            struct_body.append(f"{key('model')} {model_meta}")

        if (
            data.minimization_ran
            and data.initial_energy_kj is not None
            and data.final_energy_kj is not None
        ):
            struct_body.append(
                f"{key('energy')} {data.initial_energy_kj:,.0f} {g.arrow} "
                f"{data.final_energy_kj:,.0f} kJ/mol"
            )

        if not data.check_only:
            out_base = os.path.basename(data.output_label) or data.output_label
            if not self.unicode_mode:
                out_base = sanitize_ascii(out_base)
            out_disp = _truncate_cells(out_base, 26, self.unicode_mode)
            struct_body.append(f"{key('output')} {out_disp}")

        struct_footer: list[str] = ["__DIVIDER__"]
        if data.total_artifacts == 0 and data.unfixable_ca_clashes == 0:
            q_val = paint(f"{g.ok} 0 artifacts", "32", self.color)
            struct_footer.append(f"{key('quality')} {q_val}")
        elif data.total_artifacts == 0 and data.unfixable_ca_clashes > 0:
            head = paint(
                f"{g.warn} {plural(data.unfixable_ca_clashes, 'unfixable CA clash', 'unfixable CA clashes')}",
                "33",
                self.color,
            )
            struct_footer.append(f"{key('quality')} {head}")
        else:
            breakdown = [
                f"{tag}:{thousands(val)}"
                for tag, val in (
                    ("C", data.clashes),
                    ("R", data.ring_penetrations),
                    ("X", data.chirality_errors),
                    ("P", data.peptide_errors),
                    ("B", data.bond_errors),
                )
                if val > 0
            ]
            if data.unfixable_ca_clashes > 0:
                breakdown.append(f"CA:{thousands(data.unfixable_ca_clashes)}")
            head = paint(f"{g.warn} {thousands(data.total_artifacts)} unresolved", "33", self.color)
            detail_str = f"({' '.join(breakdown)})" if breakdown else ""
            if detail_str and display_width(f"{head} {detail_str}") <= 30:
                struct_footer.append(f"{key('quality')} {head} {paint(detail_str, '2', self.color)}")
            else:
                struct_footer.append(f"{key('quality')} {head}")
                if detail_str:
                    struct_footer.append(f"{key('')} {paint(detail_str, '2', self.color)}")

        struct_rows = [*struct_body, *struct_footer]

        # Right panel: dynamic stage timing rows with Hamilton 100% rounding & solid bars
        canonical_order: tuple[str, ...] = (
            ("load", "check")
            if data.check_only
            else ("setup", "sample", "hydrogens", "refine", "minimize", "write")
        )

        stage_order: list[tuple[str, float]] = []
        for s_name in canonical_order:
            if s_name in data.timings_s:
                val = float(data.timings_s[s_name])
                if s_name == "minimize" and not data.minimization_ran and val == 0.0:
                    continue
                stage_order.append((s_name, val))
        if not stage_order:
            stage_order = [("total", total_time)]

        pcts_int = hamilton_percentages([v for _, v in stage_order])
        time_w = max(5, len(f"{total_time:.2f}"), *(len(f"{v:.2f}") for _, v in stage_order))

        stage_rows: list[str] = []
        for idx, ((stage_name, elapsed), pct_int) in enumerate(zip(stage_order, pcts_int, strict=True)):
            pct = (elapsed / total_time * 100.0) if total_time > 0.0 else 0.0
            c_rgb = STAGE_COLOR_MAP.get(
                stage_name, _STAGE_COLOR_FALLBACK[idx % len(_STAGE_COLOR_FALLBACK)]
            )
            bar = render_proportion_bar(
                pct,
                pct_int,
                color_rgb=c_rgb,
                depth=self.depth,
                color=self.color,
                unicode_mode=self.unicode_mode,
            )
            stage_rows.append(f"{key(stage_name)} {elapsed:>{time_w}.2f}s  {bar} {pct_int:>3d}%")

        footer_rows = [
            "__DIVIDER__",
            f"{key('total')} {paint(f'{total_time:>{time_w}.2f}s', '1', self.color)}",
        ]
        if not self.unicode_mode:
            struct_body = [sanitize_ascii(r) for r in struct_body]
            struct_footer = [r if r == "__DIVIDER__" else sanitize_ascii(r) for r in struct_footer]
            stage_rows = [sanitize_ascii(r) for r in stage_rows]
            footer_rows = [r if r == "__DIVIDER__" else sanitize_ascii(r) for r in footer_rows]
        struct_rows = [*struct_body, *struct_footer]
        timing_rows = [*stage_rows, *footer_rows]

        # Decide side-by-side vs stacked BEFORE balancing heights/widths
        left_inner = max(
            (display_width(r) for r in struct_rows if r != "__DIVIDER__"), default=0
        )
        left_inner = max(left_inner, display_width("structure") + 2)
        right_inner = max(
            (display_width(r) for r in timing_rows if r != "__DIVIDER__"), default=0
        )
        right_inner = max(right_inner, display_width("timing") + 2)
        common_inner = max(left_inner, right_inner)
        combined_w = 2 + (left_inner + 4) + 2 + (right_inner + 4)
        term_w = self._term_width()
        side_by_side = term_w >= combined_w

        if side_by_side:
            # Align horizontal dividers and bottom borders cleanly across both panels
            body_diff = len(stage_rows) - len(struct_body)
            if body_diff > 0:
                struct_body.extend([""] * body_diff)
            elif body_diff < 0:
                stage_rows.extend([""] * (-body_diff))
            foot_diff = len(footer_rows) - len(struct_footer)
            if foot_diff > 0:
                struct_footer.extend([""] * foot_diff)
            elif foot_diff < 0:
                footer_rows.extend([""] * (-foot_diff))
            struct_rows = [*struct_body, *struct_footer]
            timing_rows = [*stage_rows, *footer_rows]
            left_panel = render_panel(
                "structure", struct_rows, unicode_mode=self.unicode_mode, depth=self.depth
            )
            right_panel = render_panel(
                "timing", timing_rows, unicode_mode=self.unicode_mode, depth=self.depth
            )
            self._emit()
            for line in hjoin_panels(left_panel, right_panel, gap=2):
                self._emit(f"  {line}")
        elif term_w < common_inner + 6:
            # Compact borderless key-value summary for narrow terminals
            self._emit()
            self._emit(f"  {rgb('structure', TITLE_ACCENT, self.depth, bold=True)}")
            for row in struct_rows:
                if row and row != "__DIVIDER__":
                    self._emit(f"  {row}")
            self._emit()
            self._emit(f"  {rgb('timing', TITLE_ACCENT, self.depth, bold=True)}")
            for row in timing_rows:
                if row and row != "__DIVIDER__":
                    self._emit(f"  {row}")
        else:
            # Stacked vertically: match inner widths and add a clean blank line between boxes
            left_panel = render_panel(
                "structure",
                struct_rows,
                unicode_mode=self.unicode_mode,
                depth=self.depth,
                min_inner_width=common_inner,
            )
            right_panel = render_panel(
                "timing",
                timing_rows,
                unicode_mode=self.unicode_mode,
                depth=self.depth,
                min_inner_width=common_inner,
            )
            self._emit()
            for line in left_panel:
                self._emit(f"  {line}")
            self._emit()
            for line in right_panel:
                self._emit(f"  {line}")

        if data.next_hint:
            self._emit()
            self._emit(f"  {self._accent(g.arrow)} {data.next_hint}")
        self._emit()


__all__ = [
    "BORDER_ACCENT",
    "ColorDepth",
    "GRADIENT",
    "Glyphs",
    "Reporter",
    "RunSummaryData",
    "STAGE_COLOR_MAP",
    "Spinner",
    "TITLE_ACCENT",
    "WORDMARK",
    "detect_color_depth",
    "display_width",
    "get_glyphs",
    "gradient_line",
    "hamilton_percentages",
    "hjoin_panels",
    "lerp_rgb",
    "paint",
    "plural",
    "render_panel",
    "render_proportion_bar",
    "rgb",
    "rgb_to_16",
    "rgb_to_256",
    "sanitize_ascii",
    "thousands",
]
