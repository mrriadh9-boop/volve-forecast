"""Single CLI entrypoint and backward-compatible facade for volve-forecast."""

from __future__ import annotations

import argparse
import sys

from volve.data import load_raw_volve
from volve.evaluation import (
    generate_summary_report,
    run_pre_cutoff_cqr_and_dca_checks,
    run_pre_cutoff_cv,
)
from volve.volve_pipeline import (
    ALL_STEPS,
    EXTRA_STEPS,
    _apply_selected_config,
    _export_pre_cutoff_physics,
    _load_cached_artifacts,
    _run_volve_benchmark,
    _train_or_resume_torch,
    parse_args,
)

SUBCOMMANDS = ("forecast", "optimize", "benchmark-volve", "benchmark-egg", "benchmark-norne")

__all__ = [
    "ALL_STEPS",
    "EXTRA_STEPS",
    "SUBCOMMANDS",
    "parse_args",
    "main",
    "_apply_selected_config",
    "_train_or_resume_torch",
    "_export_pre_cutoff_physics",
    "_load_cached_artifacts",
    "_run_volve_benchmark",
    "load_raw_volve",
    "run_pre_cutoff_cv",
    "run_pre_cutoff_cqr_and_dca_checks",
    "generate_summary_report",
]


def _print_top_level_help() -> None:
    """Print concise top-level usage summary for bare `volve` and `volve --help`."""
    print(
        "usage: volve <command> [options]\n"
        "\n"
        "Multi-well oil & water-cut forecasting, calibration, and waterflood optimization.\n"
        "\n"
        "Commands:\n"
        "  forecast          Run generic zero-leakage waterflood forecasting on field CSVs\n"
        "  optimize          Run state-anchored risk-adjusted waterflood optimization\n"
        "  benchmark-volve   Run the Equinor Volve benchmark pipeline\n"
        "  benchmark-egg     Run the OPM Flow Egg Model twin-experiment benchmark\n"
        "  benchmark-norne   Run the OPM Flow Norne Field benchmark\n"
        "\n"
        "Options:\n"
        "  -h, --help        Show this help message and exit\n"
        "  -V, --version     Show package version and exit\n"
        "\n"
        "Note: legacy `volve --steps ...` still routes to `benchmark-volve`."
    )


def _parse_forecast_args(argv: list[str]) -> argparse.Namespace:
    epilog = (
        "Example:\n"
        "  volve forecast --csv producers.csv --injectors-csv injectors.csv \\\n"
        "    --cutoff 2024-01-01 --horizon 30 --output-dir outputs_custom/forecast"
    )
    parser = argparse.ArgumentParser(
        prog="volve forecast",
        description="Run generic zero-leakage waterflood forecasting on custom field CSVs.",
        epilog=epilog,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--csv", required=True, metavar="PATH", help="Path to producers CSV (or unified producer/injector CSV)."
    )
    parser.add_argument("--injectors-csv", default=None, metavar="PATH", help="Optional separate injectors CSV.")
    parser.add_argument(
        "--cutoff",
        default=None,
        metavar="YYYY-MM-DD",
        help="Blind-test cutoff date (default: auto ~75%% of timeline).",
    )
    parser.add_argument(
        "--val-start",
        default=None,
        metavar="YYYY-MM-DD",
        help="Pre-cutoff validation start date (default: auto ~15%% before --cutoff).",
    )
    parser.add_argument(
        "--horizon", type=int, default=30, metavar="DAYS", help="Forecast horizon in days (default: 30)."
    )
    parser.add_argument(
        "--seq-len", type=int, default=30, metavar="DAYS", help="Lookback sequence length (default: 30)."
    )
    parser.add_argument(
        "--model-family",
        default="blend_all",
        choices=["blend_all", "gbr", "gru", "tcn"],
        help="Forecasting model family (default: blend_all).",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[42, 43, 44],
        help="Random seeds for ensemble training (default: 42 43 44).",
    )
    parser.add_argument(
        "--epochs", type=int, default=40, help="Maximum training epochs for neural models (default: 40)."
    )
    parser.add_argument(
        "--output-dir", default=None, metavar="DIR", help="Directory to write forecast tables and metadata."
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="Compute device (default: auto).",
    )
    parser.add_argument("--smoke", action="store_true", help="Fast sanity run (1 seed, <=3 epochs, fewer MC sims).")
    parser.add_argument("--date-col", default=None, help="Explicit date column name.")
    parser.add_argument("--well-col", default=None, help="Explicit well identifier column name.")
    parser.add_argument("--oil-col", default=None, help="Explicit oil rate/volume column name.")
    parser.add_argument("--water-col", default=None, help="Explicit water rate/volume column name.")
    parser.add_argument("--inj-col", default=None, help="Explicit water injection rate/volume column name.")
    parser.add_argument("--role-col", default=None, help="Explicit producer/injector role column name.")
    parser.add_argument("--on-stream-col", default=None, help="Explicit on-stream hours column name.")
    parser.add_argument("--bhp-col", default=None, help="Explicit downhole pressure (BHP) column name.")
    parser.add_argument(
        "--exclude-well",
        action="append",
        default=[],
        help="Producer well name to exclude from modeling (repeatable).",
    )
    return parser.parse_args(argv)


def _run_forecast_cli(argv: list[str]) -> None:
    from volve.adapter import FieldForecastConfig, FieldSchema, load_field_csv, run_field_forecast

    args = _parse_forecast_args(argv)
    schema = FieldSchema(
        date_col=args.date_col,
        well_col=args.well_col,
        oil_col=args.oil_col,
        water_col=args.water_col,
        water_inj_col=args.inj_col,
        role_col=args.role_col,
        on_stream_hrs_col=args.on_stream_col,
        bhp_col=args.bhp_col,
        excluded_producers=tuple(args.exclude_well or ()),
    )
    dataset = load_field_csv(args.csv, injectors_csv=args.injectors_csv, schema=schema, cutoff_date=args.cutoff)
    cfg = FieldForecastConfig(
        cutoff_date=args.cutoff,
        val_start=args.val_start,
        horizon_days=int(args.horizon),
        seq_len=int(args.seq_len),
        model_family=str(args.model_family),
        ensemble_seeds=tuple(int(s) for s in args.seeds),
        max_epochs=int(args.epochs),
        device=str(args.device),
        smoke=bool(args.smoke),
    )
    result = run_field_forecast(dataset, config=cfg, output_dir=args.output_dir)
    print(
        f"=== Field Forecast Complete | cadence={result.cadence} | step_days={result.step_days:.2f} "
        f"| feature_set={result.feature_set} | val_start={result.val_start} | cutoff={result.cutoff_date} ==="
    )
    if not result.scoreboard_df.empty:
        print(result.scoreboard_df.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    if result.output_dir is not None:
        print(f"\nSaved forecast outputs to {result.output_dir}")


def _parse_optimize_args(argv: list[str]) -> argparse.Namespace:
    epilog = (
        "Example:\n"
        "  volve optimize --csv producers.csv --injectors-csv injectors.csv \\\n"
        "    --cutoff 2024-01-01 --horizon 1440 --blocks 4 --output-dir outputs_custom/opt"
    )
    parser = argparse.ArgumentParser(
        prog="volve optimize",
        description="Run state-anchored risk-adjusted waterflood injection optimization.",
        epilog=epilog,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--csv", required=True, metavar="PATH", help="Path to producers CSV (or unified producer/injector CSV)."
    )
    parser.add_argument("--injectors-csv", default=None, metavar="PATH", help="Optional separate injectors CSV.")
    parser.add_argument(
        "--cutoff",
        default=None,
        metavar="YYYY-MM-DD",
        help="Cutoff date separating history and optimization horizon (default: latest history date).",
    )
    parser.add_argument(
        "--horizon", type=int, default=1440, metavar="DAYS", help="Optimization horizon in days (default: 1440)."
    )
    parser.add_argument(
        "--blocks", type=int, default=1, help="Number of equal post-cutoff control blocks (default: 1)."
    )
    parser.add_argument(
        "--inj-min", type=float, default=40.0, metavar="SM3D", help="Minimum rate per injector (Sm3/d, default: 40.0)."
    )
    parser.add_argument(
        "--inj-max",
        type=float,
        default=120.0,
        metavar="SM3D",
        help="Maximum rate per injector (Sm3/d, default: 120.0).",
    )
    parser.add_argument(
        "--total-inj-cap",
        type=float,
        default=None,
        metavar="SM3D",
        help="Total field injection cap (Sm3/d; defaults to frozen baseline sum).",
    )
    parser.add_argument(
        "--max-ramp", type=float, default=None, metavar="SM3D", help="Optional per-block rate-change cap (Sm3/d)."
    )
    parser.add_argument(
        "--water-cost-ratio", type=float, default=0.0, help="Water disposal cost ratio c_w in NPV proxy (default: 0.0)."
    )
    parser.add_argument(
        "--fractional-flow",
        default="gentil_wor",
        choices=["gentil_wor", "koval"],
        help="Fractional-flow surrogate model (default: gentil_wor).",
    )
    parser.add_argument(
        "--equality-total-inj",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Keep total field injection equal to --total-inj-cap instead of an upper bound (default: True).",
    )
    parser.add_argument(
        "--risk-aversion", type=float, default=0.5, help="CVaR risk-aversion weight in [0, 1] (default: 0.5)."
    )
    parser.add_argument(
        "--n-bootstrap", type=int, default=32, help="Number of chronological bootstrap ensemble members (default: 32)."
    )
    parser.add_argument("--seed", type=int, default=2026, help="Random seed (default: 2026).")
    parser.add_argument(
        "--output-dir", default=None, metavar="DIR", help="Directory to write optimization tables and summary JSON."
    )
    parser.add_argument("--date-col", default=None, help="Explicit date column name.")
    parser.add_argument("--well-col", default=None, help="Explicit well identifier column name.")
    parser.add_argument("--oil-col", default=None, help="Explicit oil rate/volume column name.")
    parser.add_argument("--water-col", default=None, help="Explicit water rate/volume column name.")
    parser.add_argument("--inj-col", default=None, help="Explicit water injection rate/volume column name.")
    parser.add_argument("--role-col", default=None, help="Explicit producer/injector role column name.")
    return parser.parse_args(argv)


def _run_optimize_cli(argv: list[str]) -> None:
    from volve.adapter import FieldSchema, load_field_csv
    from volve.optimize import OptimizationConfig, optimize_field_dataset

    args = _parse_optimize_args(argv)
    schema = FieldSchema(
        date_col=args.date_col,
        well_col=args.well_col,
        oil_col=args.oil_col,
        water_col=args.water_col,
        water_inj_col=args.inj_col,
        role_col=args.role_col,
    )
    dataset = load_field_csv(args.csv, injectors_csv=args.injectors_csv, schema=schema, cutoff_date=args.cutoff)
    cfg = OptimizationConfig(
        horizon_days=int(args.horizon),
        step_days=float(dataset.step_days),
        n_control_blocks=int(args.blocks),
        inj_min_sm3d=float(args.inj_min),
        inj_max_sm3d=float(args.inj_max),
        total_inj_cap_sm3d=args.total_inj_cap,
        max_ramp_sm3d=args.max_ramp,
        water_cost_ratio=float(args.water_cost_ratio),
        fractional_flow_model=str(args.fractional_flow),
        equality_total_inj=bool(args.equality_total_inj),
        risk_aversion=float(args.risk_aversion),
        n_bootstrap=int(args.n_bootstrap),
        seed=int(args.seed),
    )
    result = optimize_field_dataset(dataset, cutoff_date=args.cutoff, config=cfg, output_dir=args.output_dir)
    s = result.surrogate_summary
    print(
        f"=== Waterflood Optimization Complete | policy={result.policy_name} | cutoff={result.cutoff_date} ===\n"
        f"  Baseline Oil Mean={s['baseline_oil_mean_ksm3']:.2f} kSm3 (P90={s['baseline_oil_p90_ksm3']:.2f})\n"
        f"  Optimized Oil Mean={s['optimized_oil_mean_ksm3']:.2f} kSm3 (P90={s['optimized_oil_p90_ksm3']:.2f}, "
        f"delta={s['delta_oil_mean_ksm3']:+.2f} kSm3 / {s['delta_oil_pct']:+.2f}%)"
    )
    if args.output_dir is not None:
        print(f"Saved optimization outputs to {args.output_dir}")


def main(argv: list[str] | None = None) -> None:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if not raw_argv or raw_argv[0] in ("-h", "--help"):
        _print_top_level_help()
        raise SystemExit(0)
    if raw_argv[0] in ("-V", "--version"):
        from volve import __version__

        print(f"volve-forecast {__version__}")
        raise SystemExit(0)
    if not raw_argv[0].startswith("-") and raw_argv[0] not in SUBCOMMANDS:
        print(
            f"Error: Unknown subcommand '{raw_argv[0]}'. Valid subcommands: {', '.join(SUBCOMMANDS)}.",
            file=sys.stderr,
        )
        raise SystemExit(2)
    try:
        if raw_argv[0] in SUBCOMMANDS:
            subcmd = raw_argv[0]
            rest = raw_argv[1:]
            if subcmd == "forecast":
                _run_forecast_cli(rest)
                return
            if subcmd == "optimize":
                _run_optimize_cli(rest)
                return
            if subcmd == "benchmark-volve":
                _run_volve_benchmark(rest, prog="volve benchmark-volve")
                return
            if subcmd == "benchmark-egg":
                from volve.egg_benchmark import main as egg_main

                egg_main(rest, prog="volve benchmark-egg")
                return
            if subcmd == "benchmark-norne":
                from volve.norne_benchmark import main as norne_main

                norne_main(rest, prog="volve benchmark-norne")
                return
        _run_volve_benchmark(raw_argv)
    except (FileNotFoundError, ValueError, RuntimeError, ImportError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
