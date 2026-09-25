"""How the CLI puts its own messages on screen, and what it does with
everybody else's.

**CLI only.** Nothing here is imported by the library modules, and
``main()`` is the only caller. Someone who does ``import doped_spectra``
keeps full control of their own ``warnings`` filters and gets no
colour codes injected into their output -- a package that silently
rewrites a consumer's warning filters is a package you cannot trust in
a pipeline.

The problem this solves
-----------------------
The package's refusals are written carefully -- what is wrong, why it
matters, what to do instead -- and then arrive on a terminal
indistinguishable from a dependency complaining about a deprecation
scheduled for 2028. On a real command, monty's ``gcd`` FutureWarning
appears several times before the message the user actually needs.

So: dependency deprecation noise is hidden (and counted, and the count
is reported), and everything this package says itself is marked, in
colour where colour is meaningful.

Why the filtering is by category-and-origin, not by module name
---------------------------------------------------------------
The obvious implementation -- ``warnings.filterwarnings("ignore",
module="monty.*")`` -- **does not work**, and quietly. ``module`` is
matched against the file the warning is *attributed to*, which
``stacklevel`` deliberately points at the **caller**, not at the library
raising it. Checked: ``monty.fractions.gcd`` is decorated with
``@deprecated(deadline=(2028, 1, 1))`` in ``monty/fractions.py``, but the
FutureWarning it emits is attributed to whatever called ``gcd``. A
``module="monty"`` filter matches nothing and hides nothing.

What is reliable is the pair (category, originating file):

* a deprecation-family warning (``DeprecationWarning``,
  ``FutureWarning``, ``PendingDeprecationWarning``) attributed to a file
  **outside** this package is somebody else's migration notice. The user
  cannot act on it and did not ask for it. Hidden, counted.
* the same category attributed to a file **inside** this package means
  *we* are calling something deprecated. That is ours to fix and stays
  visible.
* a **third-party** warning that reads as a deprecation notice but was
  not raised in a deprecation category is hidden and counted too.
  setuptools raises ``pkg_resources is deprecated as an API`` as a
  ``UserWarning``, deliberately, so that it survives the interpreter's
  default filter on the deprecation family -- with the effect that the
  one kind of dependency migration notice most likely to reach a user
  was the one kind a category-only rule did not catch. Matched on the
  text, because the category is precisely what is wrong with it, and
  narrowed to ``UserWarning`` so that a ``RuntimeWarning`` mentioning a
  deprecated code path is still a runtime problem and still shown.
* everything else -- in particular the ``UserWarning``s this package
  raises deliberately, and an actionable one from a dependency -- is
  shown, and is marked when it is ours.
"""

from __future__ import annotations

import os
import re
import shutil
import sys
import warnings
from pathlib import Path

__all__ = [
    "PREFIX",
    "use_colour",
    "format_error",
    "format_warning",
    "being_recorded",
    "WarningRouter",
]

PREFIX = "doped-spectra"

_PACKAGE_ROOT = str(Path(__file__).resolve().parent)

# Deprecation-family categories: someone else's timetable, not the
# user's problem. UserWarning is deliberately not in here -- that is the
# category this package raises when it has something to say, so it can
# never be excluded wholesale; the text check below is what reaches the
# few third-party notices that misuse it.
_DEPRECATION_CATEGORIES = (DeprecationWarning, FutureWarning, PendingDeprecationWarning)

# For the ones that announce a deprecation without using a deprecation
# category. Text, not category, because the category is the bug.
_READS_AS_DEPRECATION = re.compile(r"deprecat", re.IGNORECASE)


def _someone_elses_migration_notice(message, category) -> bool:
    """Is this a dependency's migration timetable, whatever category it
    chose to announce it in?

    Callers check the origin themselves; this answers only the "is it a
    deprecation notice" half.
    """
    if issubclass(category, _DEPRECATION_CATEGORIES):
        return True
    # Narrowed to UserWarning on purpose: a RuntimeWarning from numpy
    # that happens to mention a deprecated code path is still a runtime
    # problem, and goes back untouched like any other category.
    return issubclass(category, UserWarning) and bool(
        _READS_AS_DEPRECATION.search(str(message))
    )


_RED = "\033[31m"
_YELLOW = "\033[33m"
_BOLD = "\033[1m"
_RESET = "\033[0m"


def use_colour(stream) -> bool:
    """Colour only when it can mean something.

    Off when the stream is not a terminal (a pipe, a redirect, pytest's
    capture), when ``NO_COLOR`` is set to anything at all
    (https://no-color.org), and for ``TERM=dumb``. Escape codes in a log
    file are worse than no colour at all.
    """
    if os.environ.get("NO_COLOR") is not None:
        return False
    if os.environ.get("TERM") == "dumb":
        return False
    try:
        return bool(stream.isatty())
    except Exception:
        return False


def being_recorded() -> bool:
    """Is someone capturing warnings around us right now?

    ``catch_warnings(record=True)`` -- what ``pytest.warns`` and most
    user code use -- does **not** replace ``warnings.showwarning``. It
    leaves it stock and swaps the private ``_showwarnmsg_impl`` for
    ``list.append``; the stock ``showwarning`` then delegates to it.
    Checked on this interpreter rather than assumed.

    Two consequences, and both matter:

    * replacing ``showwarning`` outright makes every warning invisible to
      that recorder, because the stock delegation is what it relies on.
      This was a real break, not a hypothetical: it silenced
      ``pytest.warns`` across the suite.
    * so the router *delegates* rather than printing, except for the one
      case where delegating would lose the point -- this package's own
      warnings, which are worth marking when a human is reading them.
      When a recorder is present nobody is reading, so marking is
      dropped in favour of being observable.

    The check is on ``__module__`` rather than on identity, so that it
    holds however this module came to be imported (possibly from inside
    a recorder already).
    """
    impl = getattr(warnings, "_showwarnmsg_impl", None)
    if impl is None:  # pragma: no cover - not a CPython this runs on
        return False
    return getattr(impl, "__module__", None) != "warnings"


def _rule(stream) -> str:
    width = min(shutil.get_terminal_size((80, 24)).columns, 78)
    return "─" * max(width, 20)


def format_error(message: str, *, stream=None) -> str:
    """A refusal, framed so it is not read as one more line of scroll.

    The message text is reproduced **verbatim** -- not re-wrapped, not
    truncated, not reworded. The terminal soft-wraps it as it always did;
    what changes is that it now arrives inside a marked block instead of
    after three FutureWarnings.
    """
    stream = stream if stream is not None else sys.stderr
    colour = use_colour(stream)
    rule = _rule(stream)
    header = f"{PREFIX}: refusing to proceed"
    if colour:
        rule = f"{_RED}{rule}{_RESET}"
        header = f"{_RED}{_BOLD}{header}{_RESET}"
    return f"\n{rule}\n{header}\n\n{message}\n{rule}\n"


def format_warning(message: str, *, stream=None) -> str:
    """One of this package's own warnings, marked as such."""
    stream = stream if stream is not None else sys.stderr
    label = f"{PREFIX}: warning"
    if use_colour(stream):
        label = f"{_YELLOW}{_BOLD}{label}{_RESET}"
    return f"{label} — {message}\n"


class WarningRouter:
    """Replaces ``warnings.showwarning`` for the lifetime of one CLI
    invocation, and restores whatever was there before.

    A context manager rather than a module-level install, for the same
    reason the plotting style is a ``rc_context``: a CLI process should
    not leave global state altered behind it, and the tests call
    ``main()`` many times in one interpreter.
    """

    def __init__(self, *, show_all: bool = False, stream=None):
        self.show_all = show_all
        self.stream = stream
        self.hidden = 0
        self._previous = None

    # -- the hook ---------------------------------------------------
    def __call__(self, message, category, filename, lineno, file=None, line=None):
        stream = self.stream if self.stream is not None else sys.stderr
        ours = str(filename).startswith(_PACKAGE_ROOT)

        if (
            not self.show_all
            and not ours
            and _someone_elses_migration_notice(message, category)
        ):
            self.hidden += 1
            return

        if ours and issubclass(category, UserWarning) and not being_recorded():
            stream.write(format_warning(str(message), stream=stream))
            return

        # Everything else goes back to the machinery it came from. That
        # delegation is not a nicety -- see being_recorded(): replacing
        # showwarning outright makes warnings invisible to any
        # catch_warnings(record=True) around this call, which is how
        # pytest.warns and plenty of user code observe them.
        self._previous(message, category, filename, lineno, file, line)

    # -- context manager --------------------------------------------
    def __enter__(self) -> "WarningRouter":
        self._previous = warnings.showwarning
        warnings.showwarning = self
        return self

    def __exit__(self, *exc_info) -> None:
        if self._previous is not None:
            warnings.showwarning = self._previous
        self._previous = None

    @property
    def note(self) -> str | None:
        """The line that keeps this honest.

        Hiding output without saying so would be worse than the noise it
        removes -- the user would have no way of knowing something had
        been withheld, or how to get it back.
        """
        if not self.hidden:
            return None
        plural = "" if self.hidden == 1 else "s"
        return (
            f"({self.hidden} dependency deprecation warning{plural} hidden; "
            "--show-all-warnings to see them)"
        )
