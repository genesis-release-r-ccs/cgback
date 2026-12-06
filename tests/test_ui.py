from __future__ import annotations

import io
import re
import threading
import time

from cgback.ui import (
    STAGE_COLOR_MAP,
    WORDMARK,
    ColorDepth,
    Reporter,
    RunSummaryData,
    detect_color_depth,
    display_width,
    gradient_line,
    hamilton_percentages,
    hjoin_panels,
    render_panel,
    render_proportion_bar,
    rgb_to_16,
    rgb_to_256,
    sanitize_ascii,
)

ANSI_RE = re.compile(r"\x1b(?:\[[0-9;?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\))")


def _strip_ansi(text: str) -> str:
    return ANSI_RE.sub("", text)


def _sample_summary(*, check_only: bool = False) -> RunSummaryData:
    timings = (
        {"load": 0.02, "check": 0.06}
        if check_only
        else {
            "setup": 0.05,
            "sample": 1.45,
            "hydrogens": 0.08,
            "refine": 0.91,
            "write": 0.03,
        }
    )
    return RunSummaryData(
        output_label="/tmp/out.pdb",
        chains=2,
        residues=120,
        heavy_atoms=960,
        hydrogen_atoms=910,
        hetatms=4,
        disulfides=2,
        total_artifacts=0,
        clashes=0,
        ring_penetrations=0,
        chirality_errors=0,
        peptide_errors=0,
        model=None if check_only else "S",
        device="cpu",
        precision="fp32",
        seed=42,
        num_frames=1,
        timings_s=timings,
        check_only=check_only,
    )


def test_display_width_handles_ansi_osc_wide_and_combining():
    assert display_width("hello") == 5
    assert display_width("\x1b[1;38;2;13;148;136mhello\x1b[0m") == 5
    # OSC 8 hyperlink with BEL and with ST
    assert display_width("\x1b]8;;https://example.com\x07link\x1b]8;;\x07") == 4
    assert display_width("\x1b]8;;https://example.com\x1b\\link\x1b]8;;\x1b\\") == 4
    # Combining accent adds 0 width; CJK wide char adds 2
    assert display_width("e\u0301") == 1
    assert display_width("漢") == 2


def test_wordmark_uniform_width_and_palette_quantization():
    widths = {display_width(line) for line in WORDMARK}
    assert widths == {54}

    # Every stage color in ANSI16 must map to a chromatic standard code 31-36 (never 97 white)
    for stage, color_rgb in STAGE_COLOR_MAP.items():
        c16 = rgb_to_16(*color_rgb)
        assert 31 <= c16 <= 36, f"Stage {stage} mapped to non-chromatic ANSI16 code {c16}"
        c256 = rgb_to_256(*color_rgb)
        assert 16 <= c256 <= 231

    # Neutral grays map to 90/37 in ANSI16 and grayscale ramp in ANSI256
    assert rgb_to_16(80, 80, 80) == 90
    assert rgb_to_16(200, 200, 200) == 37
    assert 232 <= rgb_to_256(128, 128, 128) <= 255


def test_hamilton_percentages_and_proportion_bar():
    for vals in ([1.0, 2.0, 3.0], [0.01, 0.02, 99.97], [10.0, 0.0, 0.0], [1.0, 1.0, 1.0]):
        pcts = hamilton_percentages(vals)
        assert sum(pcts) == 100
        assert all(p >= 0 for p in pcts)

    assert hamilton_percentages([0.0, 0.0]) == [0, 0]

    # Solid full-cell blocks only (no fractional ▏▎▍▌▋▊▉ sub-blocks that leave cell holes)
    bar_1 = render_proportion_bar(
        1.0, 1, color_rgb=(59, 130, 246), depth=ColorDepth.TRUE, color=True, unicode_mode=True
    )
    assert display_width(bar_1) == 10
    assert _strip_ansi(bar_1) == "░" * 10
    bar_39 = render_proportion_bar(
        39.0, 39, color_rgb=(59, 130, 246), depth=ColorDepth.TRUE, color=True, unicode_mode=True
    )
    assert display_width(bar_39) == 10
    assert _strip_ansi(bar_39) == "████░░░░░░"

    bar_asc = render_proportion_bar(
        50.0, 50, color_rgb=(59, 130, 246), depth=ColorDepth.NONE, color=False, unicode_mode=False
    )
    assert display_width(bar_asc) == 10
    assert all(ord(c) < 128 for c in bar_asc)


def test_panel_alignment_and_color_stripped_equality_across_widths():
    # Equal row widths inside every rendered panel
    p1 = render_panel("structure", ["chains     2", "__DIVIDER__", "quality    ✓ 0 artifacts"], unicode_mode=True, depth=ColorDepth.TRUE)
    p2 = render_panel("timing", ["sample     1.45s", "total      2.52s"], unicode_mode=True, depth=ColorDepth.TRUE)
    assert len({display_width(line) for line in p1}) == 1
    assert len({display_width(line) for line in p2}) == 1
    joined = hjoin_panels(p1, p2, gap=2)
    assert len(joined) == max(len(p1), len(p2))

    # Color ON (TRUE, ANSI256, ANSI16) stripped must equal Color OFF byte-for-byte at every width
    summary = _sample_summary()
    for width in (60, 72, 80, 90, 100):
        rendered: dict[ColorDepth, str] = {}
        for depth in (ColorDepth.NONE, ColorDepth.ANSI16, ColorDepth.ANSI256, ColorDepth.TRUE):
            buf = io.StringIO()
            rep = Reporter(
                version="1.3.0",
                stream=buf,
                color=(depth != ColorDepth.NONE),
                depth=depth,
                unicode_mode=True,
                terminal_width=width,
                verbose=True,
            )
            rep.header()
            rep.section("Input")
            rep.ok("load", "cg_2lcn.pdb · 1 chain · 19 residues (0.01s)")
            rep.info_row("source", "tests/data/cg_2lcn.pdb")
            rep.warn("cutoff clamped to 9.8 Å")
            rep.summary(summary)
            rendered[depth] = buf.getvalue()

        plain = rendered[ColorDepth.NONE]
        for depth, text in rendered.items():
            assert _strip_ansi(text) == plain, f"Mismatch at width={width}, depth={depth}"

        # Pure ASCII check
        buf_asc = io.StringIO()
        rep_asc = Reporter(
            version="1.3.0",
            stream=buf_asc,
            color=False,
            unicode_mode=False,
            terminal_width=width,
            verbose=True,
        )
        rep_asc.header()
        rep_asc.section("Input")
        rep_asc.warn("cutoff 1.6 Å → clamped")
        rep_asc.summary(summary)
        out_asc = buf_asc.getvalue()
        assert all(ord(ch) < 128 for ch in out_asc), f"Non-ASCII at width={width}"


def test_env_detection_quiet_check_only_and_stream_encoding():
    # NO_COLOR="" (empty string) does NOT disable color; NO_COLOR="1" and TERM=dumb DO
    class _FakeTTY(io.StringIO):
        encoding = "utf-8"

        def isatty(self) -> bool:
            return True

    r_empty_nc = Reporter(version="1.3.0", stream=_FakeTTY(), env={"NO_COLOR": "", "COLORTERM": "truecolor"})
    assert r_empty_nc.color is True and r_empty_nc.depth == ColorDepth.TRUE

    r_set_nc = Reporter(version="1.3.0", stream=_FakeTTY(), env={"NO_COLOR": "1", "COLORTERM": "truecolor"})
    assert r_set_nc.color is False and r_set_nc.depth == ColorDepth.NONE

    r_dumb = Reporter(version="1.3.0", stream=_FakeTTY(), env={"TERM": "dumb", "COLORTERM": "truecolor"})
    assert r_dumb.color is False and r_dumb.is_tty is False
    assert detect_color_depth(True, env={"TERM": "dumb"}) == ColorDepth.NONE

    # Non-UTF8 stream (e.g. Windows cp1252) automatically degrades to ASCII-safe mode
    class _CP1252Stream(io.StringIO):
        encoding = "cp1252"

    r_win = Reporter(version="1.3.0", stream=_CP1252Stream(), unicode_mode=True)
    assert r_win.unicode_mode is False
    assert sanitize_ascii("1.6 Å → fixed · ok") == "1.6 A -> fixed | ok"

    # Quiet summary emits a single compact line
    buf_q = io.StringIO()
    r_q = Reporter(version="1.3.0", stream=buf_q, color=False, quiet=True)
    r_q.header()
    r_q.section("Backmap")
    r_q.ok("sample", "ignored")
    r_q.summary(_sample_summary())
    lines = [ln for ln in buf_q.getvalue().splitlines() if ln.strip()]
    assert len(lines) == 1
    assert "0 artifacts" in lines[0]

    # Check-only summary shows load/check timings without fake sample/model rows
    buf_c = io.StringIO()
    r_c = Reporter(version="1.3.0", stream=buf_c, color=False, terminal_width=100)
    r_c.summary(_sample_summary(check_only=True))
    txt_c = buf_c.getvalue()
    assert "load" in txt_c and "check" in txt_c
    assert "model" not in txt_c


def test_thread_safe_spinner_and_gradient_coalescing():
    class _FakeTTY(io.StringIO):
        encoding = "utf-8"

        def isatty(self) -> bool:
            return True

    buf = _FakeTTY()
    rep = Reporter(version="1.3.0", stream=buf, color=True, depth=ColorDepth.TRUE, terminal_width=80)
    with rep.spin("sampling", interval=0.01) as sp:
        errors: list[Exception] = []

        def _worker() -> None:
            try:
                for i in range(5):
                    sp.update(f"step {i}")
                    rep.warn(f"warning {i}")
                    time.sleep(0.005)
            except Exception as exc:
                errors.append(exc)

        t = threading.Thread(target=_worker)
        t.start()
        t.join(timeout=2.0)
        assert not errors

    out = buf.getvalue()
    assert "warning 4" in out
    # Adjacent ANSI16 gradient characters should coalesce SGR runs
    g16 = gradient_line("██████████", 10, ColorDepth.ANSI16)
    assert g16.count("\x1b[") < 10


def test_bug04_bug39_bug48_re07_re11_ui_safety_and_alignment():
    # BUG-48: hamilton_percentages handles NaN, Inf, and negative inputs safely
    assert hamilton_percentages([float("nan"), float("inf"), -2.0, 3.0, 1.0]) == [0, 0, 0, 75, 25]
    assert hamilton_percentages([float("nan"), -1.0]) == [0, 0]

    # BUG-39: ASCII mode panel border alignment on wide CJK & transliterated arrow filenames
    buf_asc = io.StringIO()
    rep_asc = Reporter(
        version="1.3.1",
        stream=buf_asc,
        color=False,
        unicode_mode=False,
        terminal_width=100,
    )
    summary_wide = _sample_summary()
    summary_wide.output_label = "/tmp/蛋白→out_🧬.pdb"
    rep_asc.summary(summary_wide)
    out_asc = buf_asc.getvalue()
    assert all(ord(ch) < 128 for ch in out_asc)
    box_lines = [ln for ln in out_asc.splitlines() if ln.strip().startswith("+")]
    assert len(box_lines) >= 2
    assert len({display_width(ln) for ln in box_lines}) == 1

    # BUG-04 & RE-07: bond_errors breakdown + unfixable_ca_clashes warning when total_artifacts==0
    buf_ca = io.StringIO()
    rep_ca = Reporter(version="1.3.1", stream=buf_ca, color=False, unicode_mode=True, terminal_width=100)
    sum_ca = _sample_summary()
    sum_ca.unfixable_ca_clashes = 2
    rep_ca.summary(sum_ca)
    txt_ca = buf_ca.getvalue()
    assert "0 artifacts" not in txt_ca
    assert "2 unfixable CA clashes" in txt_ca

    buf_b = io.StringIO()
    rep_b = Reporter(version="1.3.1", stream=buf_b, color=False, unicode_mode=True, terminal_width=100)
    sum_b = _sample_summary()
    sum_b.bond_errors = 3
    sum_b.total_artifacts = 3
    rep_b.summary(sum_b)
    assert "B:3" in buf_b.getvalue()

    # RE-11: Narrow terminal (< box width) renders compact borderless summary without box borders
    buf_narrow = io.StringIO()
    rep_narrow = Reporter(version="1.3.1", stream=buf_narrow, color=False, unicode_mode=True, terminal_width=20)
    rep_narrow.summary(_sample_summary())
    txt_narrow = buf_narrow.getvalue()
    assert "structure" in txt_narrow and "timing" in txt_narrow
    assert "╭" not in txt_narrow and "┌" not in txt_narrow
