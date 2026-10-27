"""``spec agent ...``: the agent operations as JSON-only commands.

stdout carries exactly one JSON document, the result envelope; anything
else (warnings the scientific code raises, matplotlib chatter) goes to
stderr or into the envelope's ``warnings``. A malformed command line is
answered with an ``invalid`` envelope too, not argparse's usage text.
Exit codes follow ``EXIT_CODES``: 0 complete or partial, 3 blocked or
unsupported, 2 invalid, 1 error.
"""

from __future__ import annotations

import argparse
import sys
import warnings

from . import EXIT_CODES, load_trusted_models, run, to_json
from ._schema import RequestError, Result, diagnostic


class _JsonParser(argparse.ArgumentParser):
    def error(self, message):  # noqa: D102 -- argparse's hook
        out = Result(operation="agent", status="invalid", scientific_validity="not_applicable")
        out.add(diagnostic("INVALID_REQUEST", f"{self.prog}: {message}", remedy=f"see '{self.prog} --help'"))
        sys.stdout.write(to_json(out.as_dict()) + "\n")
        sys.exit(EXIT_CODES["invalid"])


def add_agent_parser(subparsers) -> None:
    agent = subparsers.add_parser(
        "agent", help="JSON interface for AI agents and scripts: capabilities, inspect, plan, prepare, analyse, "
                      "report, gap (docs/agent.md)")
    actions = agent.add_subparsers(dest="action", required=True, parser_class=_JsonParser)

    def common(p, *, request=False, output=False, trusted=False):
        p.add_argument("--json", action="store_true", help="accepted for clarity; output is always JSON")
        if request:
            p.add_argument("--request", required=True, metavar="FILE", help="request JSON (schema_version 1)")
        if output:
            p.add_argument("--output-dir", required=True, metavar="DIR", help="a new or empty directory")
        if trusted:
            p.add_argument("--trusted-models", default=None, metavar="FILE",
                           help='models a request may name beyond the known ones: {"trusted_models": [...]}')
        p.set_defaults(func=_run_agent)

    common(actions.add_parser("capabilities", help="techniques, routes, actions, evidence, schema versions"))
    common(actions.add_parser("inspect", help="read the request's paths; report inputs and problems"), request=True)
    common(actions.add_parser("plan", help="an ordered workflow; read-only"), request=True, trusted=True)
    prepare = actions.add_parser("prepare", help="write inputs and an external-run handoff; runs nothing")
    prepare.add_argument("--plan", required=True, metavar="FILE", help="a saved 'spec agent plan' result")
    common(prepare, output=True)
    analyse = actions.add_parser("analyse", help="analyse completed data with the package's own code")
    common(analyse, request=True, trusted=True)
    analyse.add_argument("--output-dir", default=None, metavar="DIR", help="new or empty (default: the request's)")
    report = actions.add_parser("report", help="render summary.md and figures from a saved result")
    report.add_argument("--result", required=True, metavar="FILE", help="result.json from 'spec agent analyse'")
    common(report, output=True)
    common(actions.add_parser("gap", help="write a local capability-gap record; opens nothing"), request=True,
           output=True, trusted=True)


def _run_agent(args: argparse.Namespace) -> int:
    trusted = ()
    if getattr(args, "trusted_models", None):
        try:
            trusted = tuple(load_trusted_models(args.trusted_models))
        except (RequestError, OSError, ValueError) as exc:
            out = Result(operation=args.action, status="invalid", scientific_validity="not_applicable")
            out.extend(exc.diagnostics if isinstance(exc, RequestError) else
                       [diagnostic("INVALID_REQUEST", f"--trusted-models: {exc}", field="trusted_models")])
            sys.stdout.write(to_json(out.as_dict()) + "\n")
            return EXIT_CODES["invalid"]
    kwargs = {}
    if args.action in ("inspect", "plan", "analyse", "gap"):
        kwargs["request"] = args.request
    if args.action in ("plan", "analyse", "gap"):
        kwargs["trusted_models"] = trusted
    if args.action in ("prepare", "analyse", "report", "gap"):
        kwargs["output_dir"] = args.output_dir
    if args.action == "prepare":
        kwargs["plan"] = args.plan
    if args.action == "report":
        kwargs["result"] = args.result
    # Warnings that escape an operation's own recording go to stderr, never
    # stdout; locally, so importing the package changes nothing.
    with warnings.catch_warnings():
        warnings.simplefilter("default")
        envelope = run(args.action, **kwargs)
    sys.stdout.write(to_json(envelope) + "\n")
    return EXIT_CODES[envelope["status"]]
