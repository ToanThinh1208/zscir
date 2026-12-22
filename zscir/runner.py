"""Terminal entry point for the same stages as the seven notebook cells."""

import argparse

from . import proposal_pipeline as pipeline


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--mode", default="demo", choices="check demo smoke dev pilot full posthoc review".split()
    )
    p.add_argument("--dataset", default="cirr", choices="cirr circo fashioniq genecis".split())
    p.add_argument("--data", dest="data_dir")
    p.add_argument("--out", dest="output_dir", default="zscir_runs")
    for key in ("run-dir", "dev-run", "pilot-run", "config-dir"):
        p.add_argument("--" + key)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--bootstrap", type=int, default=10000)
    p.add_argument("--random-seeds", type=int, default=10)
    p.add_argument("--measure-live", action="store_true")
    p.add_argument(
        "--core-only", action="store_true", help="Limit --measure-live to the six primary methods"
    )
    p.add_argument("--extended", action="store_true")
    p.add_argument("--no-resume", action="store_false", dest="resume")
    args = p.parse_args()
    if args.mode == "check":
        from .check import check_gpu

        print(check_gpu(args.output_dir, args.config_dir))
        return
    ctx = pipeline.setup_run(**vars(args))
    print(ctx.root.resolve(), flush=True)
    if args.mode not in ("posthoc", "review"):
        for stage in (pipeline.lock_data, pipeline.build_evidence, pipeline.run_methods):
            print(stage.__name__, stage(ctx), flush=True)
    if args.mode != "posthoc":
        pipeline.evaluate(ctx)
        print(pipeline.verify_export(ctx))
    pipeline.posthoc(ctx)


if __name__ == "__main__":
    main()
