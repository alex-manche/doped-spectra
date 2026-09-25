"""CLI output presentation: dependency noise out, our own messages marked.

The complaint these answer: on a real command, monty's ``gcd``
FutureWarning (deprecation scheduled for 2028) appears several times
before the guard message the user actually needs, and nothing
distinguishes a carefully-written refusal from a dependency's migration
notice.
"""

from __future__ import annotations

import contextlib
import io
import warnings

import pytest

from doped_spectra import _cli_output, cli

OURS = __import__("doped_spectra").__file__
THEIRS = "/site-packages/pymatgen/core/composition.py"


# ---------------------------------------------------------------------------
# Routing
# ---------------------------------------------------------------------------


def _route(*warnings_to_emit, show_all: bool = False):
    """Drive the router directly, with a stub standing in for whatever
    ``showwarning`` was already installed.

    The stub matters: the router *delegates* everything it does not
    hide or mark, and the delegation is load-bearing (see
    ``being_recorded``). Capturing it separately is what lets these
    tests tell "shown by us" from "handed back".
    """
    ours, delegated = io.StringIO(), []

    def _stub(message, category, filename, lineno, file=None, line=None):
        delegated.append((str(message), category.__name__, filename))

    previous = warnings.showwarning
    warnings.showwarning = _stub
    try:
        with _not_being_recorded():
            with _cli_output.WarningRouter(show_all=show_all, stream=ours) as router:
                for message, category, filename in warnings_to_emit:
                    router(message, category, filename, 1)
    finally:
        warnings.showwarning = previous
    router.delegated = delegated
    return router, ours.getvalue()


@contextlib.contextmanager
def _not_being_recorded():
    """Stand in for a plain CLI process, where nothing is capturing.

    Needed because **pytest keeps a warnings recorder active for the
    whole session**, so ``being_recorded()`` is permanently true under
    the test runner and the marked-output path would never be reached
    -- the one branch a user actually sees on a terminal. Restoring a
    stock-looking ``_showwarnmsg_impl`` reproduces the real condition
    (verified separately against a live subprocess, which does print the
    marked form).
    """
    def _stock_impl(msg):  # pragma: no cover - never called here
        pass

    _stock_impl.__module__ = "warnings"
    saved = warnings._showwarnmsg_impl
    warnings._showwarnmsg_impl = _stock_impl
    try:
        assert _cli_output.being_recorded() is False
        yield
    finally:
        warnings._showwarnmsg_impl = saved


@pytest.mark.parametrize(
    "category", [DeprecationWarning, FutureWarning, PendingDeprecationWarning]
)
def test_dependency_deprecations_are_hidden_and_counted(category):
    router, shown = _route(("2028 timetable", category, THEIRS))
    assert router.hidden == 1
    assert shown == ""


def test_a_dependency_deprecation_in_the_wrong_category_is_hidden():
    """The real one this missed for a while.

    setuptools raises its pkg_resources notice as a ``UserWarning``, not
    a ``DeprecationWarning`` -- deliberately, so it survives the
    interpreter's default filter on the deprecation family. A
    category-only rule therefore let through the single kind of
    dependency migration notice most likely to reach a user: this
    arrived on every ``spec info`` and every photoemission command, via
    galore.
    """
    router, shown = _route(
        (
            "pkg_resources is deprecated as an API. See "
            "https://setuptools.pypa.io/en/latest/pkg_resources.html",
            UserWarning,
            "/site-packages/galore/cross_sections.py",
        )
    )
    assert router.hidden == 1
    assert shown == ""
    assert router.delegated == []


def test_show_all_warnings_restores_the_miscategorised_one_too():
    router, _ = _route(
        ("pkg_resources is deprecated as an API", UserWarning, THEIRS),
        show_all=True,
    )
    assert router.hidden == 0
    assert [m for m, _c, _f in router.delegated] == [
        "pkg_resources is deprecated as an API"
    ]


def test_an_actionable_dependency_userwarning_is_still_shown():
    """The line this fix must not cross.

    Hiding every third-party ``UserWarning`` would take a real
    complaint about the user's own data down with the migration notices.
    Only the ones that say they are deprecations go.
    """
    router, shown = _route(
        ("Composition uses an ambiguous oxidation state", UserWarning, THEIRS)
    )
    assert router.hidden == 0
    assert shown == ""  # not ours to mark
    assert [m for m, _c, _f in router.delegated] == [
        "Composition uses an ambiguous oxidation state"
    ]


def test_a_non_userwarning_mentioning_deprecation_is_not_hidden():
    """Narrowed to UserWarning on purpose: a RuntimeWarning that happens
    to mention a deprecated code path is still a runtime problem."""
    router, _ = _route(
        ("overflow in a deprecated code path", RuntimeWarning, THEIRS)
    )
    assert router.hidden == 0
    assert [c for _m, c, _f in router.delegated] == ["RuntimeWarning"]


def test_our_own_warning_is_kept_even_when_it_says_deprecated():
    """Origin is checked before the text is: a guard of ours that uses
    the word must never be swallowed as somebody else's timetable."""
    router, shown = _route(
        ("this INCAR tag is deprecated in VASP 6.6, use the other one", UserWarning, OURS)
    )
    assert router.hidden == 0
    assert shown.startswith(f"{_cli_output.PREFIX}: warning")


def test_hiding_is_always_announced():
    """Hiding output without saying so would be worse than the noise:
    the user could not tell something had been withheld, or get it
    back."""
    router, _ = _route(
        ("a", FutureWarning, THEIRS),
        ("b", DeprecationWarning, THEIRS),
        ("c", DeprecationWarning, "/site-packages/monty/fractions.py"),
    )
    assert router.hidden == 3
    assert "3 dependency deprecation warnings hidden" in router.note
    assert "--show-all-warnings" in router.note


def test_nothing_hidden_means_no_note():
    router, _ = _route(("keep me", UserWarning, OURS))
    assert router.hidden == 0
    assert router.note is None


def test_show_all_warnings_restores_them():
    router, _ = _route(("2028 timetable", FutureWarning, THEIRS), show_all=True)
    assert router.hidden == 0
    assert [m for m, _c, _f in router.delegated] == ["2028 timetable"]


def test_our_own_warnings_are_kept_and_marked():
    router, shown = _route(("a guard has something to say", UserWarning, OURS))
    assert shown.startswith(f"{_cli_output.PREFIX}: warning")
    assert "a guard has something to say" in shown
    assert router.delegated == []  # marked by us, not handed back


def test_our_own_deprecations_are_kept():
    """A deprecation attributed to this package means *we* are calling
    something deprecated -- ours to fix, so not hidden."""
    router, _ = _route(("we call an old API", DeprecationWarning, OURS))
    assert router.hidden == 0
    assert [m for m, _c, _f in router.delegated] == ["we call an old API"]


def test_other_categories_are_handed_back_untouched():
    """Not the place to restyle a RuntimeWarning from numpy -- it goes
    back to whatever was already handling warnings."""
    router, shown = _route(("overflow", RuntimeWarning, "/site-packages/numpy/x.py"))
    assert shown == ""  # we printed nothing ourselves
    assert router.delegated == [("overflow", "RuntimeWarning", "/site-packages/numpy/x.py")]


def test_warnings_stay_visible_to_an_enclosing_recorder():
    """The bug this design nearly shipped with.

    ``catch_warnings(record=True)`` -- ``pytest.warns``, and plenty of
    user code -- leaves ``showwarning`` stock and relies on its
    delegation to the private ``_showwarnmsg_impl``. Replacing
    ``showwarning`` outright therefore makes every warning invisible to
    the recorder, which silenced four tests across this suite before the
    router learned to delegate.
    """
    with _cli_output.WarningRouter(stream=io.StringIO()):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            warnings.warn("must still be observable", UserWarning)
    assert [str(w.message) for w in caught] == ["must still be observable"]


def test_our_warnings_are_delegated_rather_than_printed_while_recording():
    """When a recorder is present nobody is reading stderr, so being
    *observable* beats being marked."""
    ours = io.StringIO()
    with _cli_output.WarningRouter(stream=ours) as router:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            assert _cli_output.being_recorded() is True
            router("a guard speaks", UserWarning, OURS, 1)
    assert ours.getvalue() == ""
    assert [str(w.message) for w in caught] == ["a guard speaks"]


def test_the_router_restores_whatever_was_there_before():
    """main() is called many times in one interpreter by this suite; a
    CLI must not leave global state altered behind it."""
    original = warnings.showwarning
    with _cli_output.WarningRouter(stream=io.StringIO()) as router:
        assert warnings.showwarning is router
    assert warnings.showwarning is original


def test_module_name_filtering_would_not_have_worked():
    """Why the filter is (category, origin) and not ``module=``.

    ``stacklevel`` deliberately attributes a warning to its *caller*, so
    monty's ``gcd`` FutureWarning arrives labelled with whatever called
    it -- never with a monty path. A ``module="monty"`` filter matches
    nothing and hides nothing, silently.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        from monty.fractions import gcd

        gcd(4, 6)

    assert caught, "monty.fractions.gcd no longer warns -- revisit this filter"
    assert "monty" not in caught[0].filename  # attributed to the caller, here


# ---------------------------------------------------------------------------
# Colour
# ---------------------------------------------------------------------------


class _FakeTTY(io.StringIO):
    def isatty(self) -> bool:
        return True


def test_colour_is_off_when_output_is_not_a_terminal():
    """Escape codes in a log file are worse than no colour."""
    assert _cli_output.use_colour(io.StringIO()) is False


def test_colour_is_on_for_a_terminal(monkeypatch):
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm")
    assert _cli_output.use_colour(_FakeTTY()) is True


def test_no_color_env_var_is_respected(monkeypatch):
    monkeypatch.setenv("NO_COLOR", "")  # set to anything at all, per no-color.org
    assert _cli_output.use_colour(_FakeTTY()) is False


def test_dumb_terminal_gets_no_colour(monkeypatch):
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "dumb")
    assert _cli_output.use_colour(_FakeTTY()) is False


def test_error_block_carries_colour_only_on_a_tty(monkeypatch):
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm")
    assert "\033[31m" in _cli_output.format_error("boom", stream=_FakeTTY())
    assert "\033[" not in _cli_output.format_error("boom", stream=io.StringIO())


# ---------------------------------------------------------------------------
# The message itself must be untouched
# ---------------------------------------------------------------------------


def test_the_message_text_is_reproduced_verbatim():
    """Framing only. The refusals are carefully worded and are NOT
    re-wrapped, truncated or reworded -- which is also what keeps every
    existing substring assertion in test_cli.py valid.
    """
    message = (
        "a long single-line refusal that would be mangled by re-wrapping "
        "and whose exact substrings other tests assert on"
    )
    rendered = _cli_output.format_error(message, stream=io.StringIO())
    assert message in rendered  # unbroken, on one line
    assert f"{_cli_output.PREFIX}: refusing to proceed" in rendered


# ---------------------------------------------------------------------------
# The two live-demo cases, end to end
# ---------------------------------------------------------------------------


def test_charged_cell_refusal_is_framed_and_still_exits_two(magnetic_json, tmp_path, capsys):
    assert cli.main([
        "ir", "setup", "--from-json", str(magnetic_json),
        "--defect-entry", "v_Na_-2", "--output-dir", str(tmp_path / "ir"),
    ]) == 2
    err = capsys.readouterr().err
    assert f"{_cli_output.PREFIX}: refusing to proceed" in err
    assert "not valid on a charged supercell" in err  # content unchanged


def test_magnetic_refusal_is_framed_and_still_exits_two(magnetic_json, tmp_path, capsys):
    assert cli.main([
        "nmr", "setup", "--from-json", str(magnetic_json),
        "--defect-entry", "Nb_Fe_0", "--output-dir", str(tmp_path / "nmr"),
    ]) == 2
    err = capsys.readouterr().err
    assert f"{_cli_output.PREFIX}: refusing to proceed" in err
    assert "LCHIMAG is the wrong quantity" in err  # content unchanged


def test_show_all_warnings_is_accepted_after_the_subcommand(magnetic_json, tmp_path):
    """argparse would otherwise let the subparser's default overwrite a
    value set by the top-level parser -- see _add_warning_flag_everywhere."""
    parser = cli.build_parser()
    after = parser.parse_args([
        "nmr", "setup", "--from-json", str(magnetic_json),
        "--defect-entry", "Nb_Fe_0", "--show-all-warnings",
    ])
    before = parser.parse_args([
        "--show-all-warnings", "nmr", "setup",
        "--from-json", str(magnetic_json), "--defect-entry", "Nb_Fe_0",
    ])
    assert after.show_all_warnings is True
    assert before.show_all_warnings is True
