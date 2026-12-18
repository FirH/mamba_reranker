"""Shuffled-label control at layers OUTSIDE the pre-declared {7,16,31,40} set.

Coverage extension, NOT part of the pre-registered probe claim. The pre-declared set
(`spec_lienar_probe_diagnostic.md` §4a) was fixed in advance from the DL-19 LaTIM peaks to
prevent post-hoc layer cherry-picking. That set covers 4/5 of the DL-19 LaTIM top-5 but only
1/5 of the MS MARCO (MRR@100) top-5, so the MS MARCO-selected layers have no null baseline.
This script fills that gap so the selection can be *justified* against a null — it must not be
used to re-select a headline layer, which would reintroduce the exact cherry-picking the
pre-declaration ruled out.

Reuses `run_shuffled_label_control.run` verbatim (same folds, same probe seed, same
permutation seeds, same loss/metric code path). Only three things are redirected:
  1. the extraction config's layer tuple,
  2. the per-dataset feature cache dir,
  3. the output stem — so the published {7,16,31,40} results are never overwritten.

Usage::
    # layer 33 (features already cached — no GPU needed)
    python scripts/run_shuffled_control_extra_layers.py --dataset msmarco --layer 33
    python scripts/run_shuffled_control_extra_layers.py --dataset dl19 --layer 33
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import probe.features as pf
import scripts.run_shuffled_label_control as ctl

def install_patches(dataset: str, cache_dir: str, config_layers: tuple[int, ...],
                    out_suffix: str) -> None:
    """Redirect the config layer tuple, the feature cache, and the output stem.

    `config_layers` must be the exact tuple the cache was keyed with — `load_query_features`
    returns None (treated as a stale cache) on any config mismatch.
    """
    cache = Path(cache_dir)
    if not cache.exists():
        raise SystemExit(f"No feature cache at {cache} — run extract_probe_layers.py first.")

    # load_dataset() does `from probe.features import default_config` at call time, so
    # patching the module attribute takes effect.
    def patched_default_config(*, max_length: int = 512,
                               model_name: str = "state-spaces/mamba-370m-hf"):
        return pf.ExtractionConfig(
            layers=config_layers, post_norm=True, pooling="doc_mean",
            max_length=max_length, model_name=model_name,
        )

    pf.default_config = patched_default_config

    # build_query_data reads its module-global cache path at call time.
    if dataset == "msmarco":
        import scripts.run_probe_msmarco as driver
    else:
        import scripts.run_probe_dl19 as driver
    driver.PROBE_FEATURE_CACHE = cache

    # Never overwrite the published {7,16,31,40} control outputs.
    orig_load = ctl.load_dataset

    def load_dataset(name: str, limit: int | None):
        train, evalq, metric, spec, config = orig_load(name, limit)
        spec.results_stem = f"probe_shuffled_control_{name}_{out_suffix}"
        return train, evalq, metric, spec, config

    ctl.load_dataset = load_dataset


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=("msmarco", "dl19"), required=True)
    p.add_argument("--layers", type=int, nargs="+", required=True,
                   help="Layers to run the control on.")
    p.add_argument("--cache-dir", required=True, help="Feature cache dir for these layers.")
    p.add_argument("--config-layers", type=int, nargs="+", default=None,
                   help="Layer tuple the cache was keyed with (default: --layers).")
    p.add_argument("--out-suffix", required=True,
                   help="Output stem suffix, e.g. l33 → probe_shuffled_control_msmarco_l33.")
    p.add_argument("--n-seeds", type=int, default=ctl.N_SEEDS)
    p.add_argument("--n-folds", type=int, default=ctl.N_FOLDS)
    p.add_argument("--limit", type=int, default=100)
    p.add_argument("--lr", type=float, default=1e-2)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    cfg_layers = tuple(sorted(args.config_layers or args.layers))
    install_patches(args.dataset, args.cache_dir, cfg_layers, args.out_suffix)
    ctl.run(args)


if __name__ == "__main__":
    main()
