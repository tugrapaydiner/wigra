"""Check complete paired blocks before exporting numeric per-unit evidence."""

import argparse
import csv
import itertools
import math
import re
from pathlib import Path

import numpy as np

from .suite import catalog, paper_protocol, parse_runs, protocol

CASES = (
    "random",
    "moving",
    "bursts",
    "clustered",
    "overwrite",
    "reversal",
    "orthogonal",
)
# Indices in the pinned splits after token-length eligibility, before scoring.
RWKV = set(range(62)) - {28, 29}
# fmt: off
BOLT = {
    1024: RWKV - {14, 57},
    2048: {1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 13, 15, 16, 18, 19, 20, 22, 23, 24,
           25, 26, 30, 32, 34, 35, 37, 38, 39, 40, 41, 43, 44, 47, 50, 51, 56,
           58, 59, 60, 61},
    4096: {1, 3, 6, 8, 11, 16, 18, 19, 20, 22, 23, 25, 26, 30, 32, 34, 35, 37,
           38, 39, 40, 43, 47, 56, 58, 59, 60},
}
# fmt: on
# CSV fields retained after removing concurrent-run durations. Each suite
# fixes its remaining settings through the experiment catalog.
FIELDS = {
    "stream_replica": "seed case method state probes hits alternate_hits same_label rank_entries rank_matches squared_difference",
    "continuation": "split unit mode method length steps full_nll full_correct block_nll single_nll block_kl single_kl layout_kl block_agree single_agree layout_agree block_max single_max",
    "robustness": "seed case method probes hits center safe_10 safe_20 survived max_change roundoff",
    "routing": "seed case method budget probes hits hot hot_hits far far_hits state products workspace static active_max early_gap middle_gap late_gap",
    "overwrite": "unit case method tokens answers nll_sum obsolete stale_nll_sum latest_probability_sum",
    "streams": "case seed budget length noise phase heads width rate decay method probes hits far far_hits hot hot_hits cosine_sum error_sum state products workspace static active_max transfers",
    "risk": "seed case method budget probes hits observed capacity free pool occupied widths policy roundoff",
    "planes": "seed case decisions wigra_cost wigra_future star_cost star_future matching_cost matching_future complete_cost complete_future",
    "oracle": "seed case decisions transfers spearman wigra_cost wigra_future stay_cost stay_future oracle_cost oracle_future",
    "recurrent": "split article engine compact method budget tokens correct nll_sum second_half_sum state products workspace static shifts",
    "ledger": "split article task seed length total method budget tokens matched correct answers choice_nll state shifts",
    "forecast": "split article count fixed_sse causal_sse cross prediction_ss",
    "replay": "split article layer method budget decisions transfers changed stay static causal hindsight",
    "stability": "split article layer method budget decisions revised suboptimal static_changed forecast_packet radius_sum three stable_1 regret_1 stable_5 regret_5 stable_20 regret_20",
    "pricing": "split article layer method budget decisions revised triples nonconvex spectral limited menu unrounded forecast_packet forecast_plane forecast_stay hindsight future_plane future_packet future_unanchored future_stay",
    "bolt_eval": "task split seed unit length obs method budget tokens correct matched answers nll_sum choice_nll kl_sum agree global_bytes prefix_bytes retained decode_bytes encode_products read_products ranks bitplanes",
    "timing": "mode threads length budget trial method prefill_ns encode_ns batch_ns state workspace static step_ns",
    "footprint": "model method length steps weight_arrays weight_storage payload state workspace static ready_rss prefill_peak carried_rss encoded_peak decoded_rss peak_rss",
}
CATEGORICAL = {"method", "split", "engine", "task", "mode", "model", "case"}
VECTORS = {"retained", "ranks", "bitplanes", "step_ns"}
DURATIONS = {
    "recurrent": ["seconds"],
    "bolt_eval": ["prefill_s", "encode_s", "seconds"],
}
LIMITS = {1152: 32768, 2304: 65536, 4352: 131072}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def dimensions(spec):
    runner, opts = spec["runner"], spec["args"]
    methods = opts.get("methods", [opts.get("method", "")])
    strata = [""]
    if runner in (
        "streams",
        "oracle",
        "planes",
        "risk",
        "robustness",
        "stream_replica",
    ):
        units = range(opts["first"], opts["first"] + opts["count"])
        strata = CASES
    elif runner == "routing":
        units = range(opts["first"], opts["first"] + opts["count"])
        strata = ["balanced", "uneven"]
    elif runner == "timing":
        units = range(opts["rounds"])
    elif runner == "footprint":
        units = [0]
    elif runner == "overwrite":
        units = BOLT[opts["length"]]
        strata = ["intact", "drop_old", "drop_new"]
    elif runner == "bolt_eval":
        methods = ["dense", *methods]
        strata = opts["tasks"]
        if strata == ["squad"]:
            units = range(48)
        elif strata == ["paper"]:
            units = paper_protocol()["articles"]
        elif strata == ["support", "replacement"]:
            units = paper_protocol()["questions"]
        elif strata == ["pg"]:
            units = np.random.default_rng(38172).permutation(100)[: opts.get("count")]
        else:
            units = BOLT[opts["length"]]
    else:
        if opts["split"] == "papers":
            units = paper_protocol()["articles"]
        elif opts["split"] == "pg":
            units = np.random.default_rng(38172).permutation(100)[: opts.get("count")]
        else:
            units = sorted(RWKV)[: opts.get("count")]
        if runner == "ledger":
            strata = ["records", "overwrite"]
        elif runner in ("replay", "pricing", "stability"):
            strata = [3, 11, 19]
    return sorted(map(int, units)), list(strata), methods


def key(row):
    u = next((row[k] for k in ("article", "unit", "trial", "seed") if k in row), 0)
    s = next((row[k] for k in ("task", "case", "layer") if k in row), "")
    return u, s, row.get("method", "")


def value(k, x):
    if k in CATEGORICAL or k in ("answers", "obsolete"):
        return x
    if not x:
        return None
    if k in VECTORS:
        require(re.fullmatch(r"[0-9]+(?:/[0-9]+)*", x), "invalid count vector")
        return tuple(map(int, x.split("/")))
    if re.fullmatch(r"-?[0-9]+", x):
        return int(x)
    y = float(x)
    require(math.isfinite(y), "nonfinite value")
    return y


def resource(row, runner, opts):
    name = row["method"]
    dense = name == "dense"
    if runner in ("streams", "recurrent", "ledger"):
        n = opts["heads"] if runner == "streams" else 32 * 24
        cap = opts.get("budget") or opts["budgets"][0]
        require(row["budget"] == cap, "different state bound")
        require(0 < row["state"] <= n * (16384 if dense else cap), "state exceeds cap")
        if dense:
            require(row["state"] == n * 16384, "dense matrix size")
        if runner != "streams":
            require(row["shifts"] == 393216, "shift count")
        if runner != "ledger":
            native = opts.get("engine", "native") == "native"
            matched = (
                native and not dense and not name.startswith(("spectral", "rebase"))
            )
            if matched:
                heads = n if runner == "streams" else 32
                require(0 < row["products"] <= heads * LIMITS[cap], "operation bound")
            else:
                require(row["products"] is None, "unmatched control has a certificate")
            if native:
                require(
                    min(row["workspace"], row["static"]) >= 0, "missing numeric storage"
                )
    elif runner == "bolt_eval":
        n, d = opts["length"], 512
        cap = int(6 * n * d * opts["bits"] / 8)
        require(row["budget"] == cap, "cache bound")
        require(
            0 < row["global_bytes"] <= (6 * n * d * 2 if dense else cap),
            "global KV cap",
        )
        require(
            row["prefix_bytes"] == row["global_bytes"] + 6279168, "local KV discrepancy"
        )
        if dense:
            require(row["global_bytes"] == 6 * n * d * 2, "dense KV size")
        extra = row["decode_bytes"] - row["prefix_bytes"]
        batch = 4 if row["task"] in ("records", "overwrite") else 1
        steps, rem = divmod(extra, batch * 18432)
        require(steps > 0 and rem == 0, "continuation size")
        require(
            len(row["retained"]) == 3
            and 1 <= min(row["retained"]) <= max(row["retained"]) <= n,
            "invalid retained lengths",
        )
        if row["task"] in ("pg", "wiki", "paper"):
            require(steps == opts["tail"], "tail length")
        if row["ranks"]:
            r = row["ranks"]
            require(
                len(r) == 6
                and min(r) >= 0
                and max(r) <= (512 if row["bitplanes"] or name == "cobra" else n),
                "invalid ranks",
            )
            if row["bitplanes"]:
                p = row["bitplanes"]
                require(
                    len(p) == 6
                    and all(x <= y <= 6 * x for x, y in zip(r, p, strict=True)),
                    "bit allocation",
                )
        if name in ("page", "numpyguard", "numpyquota", "numpyrate"):
            require(
                row["encode_products"] is None and row["read_products"] is None,
                "uncertified reference",
            )
        else:
            limit = 6 * n * d * d + 2 * 56 * batch * steps * d * (n + steps + d + 6)
            require(
                0 <= row["encode_products"] <= 16 * n * d * d,
                "encoding operation bound",
            )
            require(0 < row["read_products"] <= limit, "read operation bound")


def validate(row, runner, opts):
    for k in (
        "split",
        "engine",
        "compact",
        "noise",
        "phase",
        "heads",
        "width",
        "rate",
        "decay",
        "seed",
        "length",
        "obs",
        "steps",
        "threads",
        "mode",
    ):
        if k in row and k in opts:
            require(row[k] == opts[k], "mismatched " + k)
    if runner == "stream_replica":
        n = row["probes"]
        a, b = row["hits"], row["alternate_hits"]
        cache = row["method"] in ("sign1", "hamming1")
        require(
            0 < n <= 496 * 8 and 0 <= min(a, b) <= max(a, b) <= n,
            "invalid replication hits",
        )
        require(
            max(0, a + b - n) <= row["same_label"] <= n - abs(a - b),
            "invalid label agreement",
        )
        require(
            0 <= row["rank_matches"] <= row["rank_entries"] == 512 * 8
            and (not cache or row["rank_matches"] == row["rank_entries"])
            and row["squared_difference"] >= 0
            and row["state"] == (18336 if cache else 18392),
            "invalid replica payload or discrepancy",
        )
    elif runner == "continuation":
        n = opts["steps"]
        predicted = opts["length"] if opts["mode"] == "rwkv" else 64
        require(
            0 <= row["full_correct"] <= predicted
            and 0 <= row["block_nll"] <= row["full_nll"] + 1.0e-8
            and row["single_nll"] >= 0,
            "inconsistent continuation score",
        )
        for label in ("block", "single", "layout"):
            require(
                0 <= row[label + "_agree"] <= n and row[label + "_kl"] >= 0,
                "invalid distribution comparison",
            )
        for label in ("block", "single"):
            require(row[label + "_max"] >= 0, "negative deviation")
            if row["method"] == "dense":
                require(
                    row[label + "_max"] == row[label + "_kl"] == 0
                    and row[label + "_agree"] == n,
                    "invalid dense continuation",
                )
    if runner in ("recurrent", "ledger", "bolt_eval"):
        n = row["tokens"]
        require(0 <= row["correct"] <= n, "correct count")
        if runner == "recurrent":
            require(
                n == opts["length"] and 0 <= row["second_half_sum"] <= row["nll_sum"],
                "invalid sequence likelihood",
            )
        else:
            reading = row["task"] in ("pg", "wiki", "paper")
            target = (
                8
                if runner == "ledger"
                else opts["tail"]
                if reading
                else 1
                if row["task"] in ("squad", "support", "replacement")
                else 4
            )
            require(n == target and 0 <= row["matched"] <= n, "number of answers")
            if reading:
                require(
                    row["answers"] == ""
                    and row["choice_nll"] is None
                    and row["correct"] == row["matched"],
                    "unexpected choice field",
                )
            else:
                bits = row["answers"]
                require(
                    len(bits) == n
                    and not set(bits) - {"0", "1"}
                    and bits.count("1") == row["matched"],
                    "answer map",
                )
                require(row["choice_nll"] >= 0, "negative choice NLL")
        if runner == "bolt_eval":
            require(
                0 <= row["agree"] <= n
                and row["kl_sum"] >= -1e-5
                and row["nll_sum"] >= 0,
                "invalid distribution score",
            )
            if row["method"] == "dense":
                require(
                    row["kl_sum"] == 0 and row["agree"] == n, "invalid dense reference"
                )
    if runner in ("streams", "recurrent", "bolt_eval", "ledger"):
        resource(row, runner, opts)
    if runner == "streams":
        require(
            0 < row["probes"] <= (opts["length"] - 16) * opts["heads"], "probe count"
        )
        for a, b in (("hits", "probes"), ("far_hits", "far"), ("hot_hits", "hot")):
            require(0 <= row[a] <= row[b] <= row["probes"], "invalid recall count")
        require(min(row["transfers"], row["active_max"]) >= 0, "invalid occupancy")
        require(
            row["error_sum"] >= 0 and abs(row["cosine_sum"]) <= row["probes"] + 1e-3,
            "invalid stream error",
        )
    elif runner == "overwrite":
        latest, stale = row["answers"], row["obsolete"]
        require(
            row["tokens"] == 4
            and len(latest) == len(stale) == 4
            and not set(latest + stale) - {"0", "1"}
            and all(a != "1" or b != "1" for a, b in zip(latest, stale, strict=True))
            and min(row["nll_sum"], row["stale_nll_sum"]) >= 0
            and latest.count("1") * 0.5
            <= row["latest_probability_sum"]
            <= 4 - stale.count("1") * 0.5,
            "inconsistent old and new answers",
        )
    elif runner == "routing":
        resource(row, "streams", {"heads": 8, "budget": 2304})
        require(
            row["probes"] == 3920
            and row["hot"] == 1960
            and 0 <= row["hot_hits"] <= row["hot"]
            and 0 <= row["hits"] - row["hot_hits"] <= 1960
            and 0 <= row["far_hits"] <= row["far"] <= row["probes"]
            and 0 <= row["hits"] - row["far_hits"] <= row["probes"] - row["far"],
            "invalid routing probes",
        )
        require(
            0 < row["active_max"] <= 8 * 143
            and all(
                abs(row[k]) <= 143 for k in ("early_gap", "middle_gap", "late_gap")
            ),
            "invalid routed occupancy",
        )
    elif runner == "robustness":
        require(
            0 <= row["hits"] <= row["probes"] <= 3968 and row["probes"] > 0,
            "retrieval count",
        )
        require(
            all(
                0 <= row["safe_20"] <= row[col] <= row["center"] <= row["probes"]
                for col in ("safe_10", "survived")
            ),
            "invalid robustness counts",
        )
        require(
            0 <= row["roundoff"] <= 2e-5 and 0 <= row["max_change"] <= 0.20,
            "invalid perturbation or read discrepancy",
        )
    elif runner == "risk":
        require(row["budget"] == 2304 and 0 < row["probes"] <= 3968, "probe budget")
        pool = 255 if row["method"].endswith("4") else 135
        require(row["capacity"] == pool, "pool capacity")
        require(
            0 <= row["hits"] <= row["probes"] and row["observed"] >= 0, "sampled error"
        )
        require(0 <= row["roundoff"] <= 2.0e-5, "decoded read discrepancy")
        chain = [
            0,
            row["free"],
            row["pool"],
            row["occupied"],
            row["widths"],
            row["policy"],
        ]
        require(min(np.diff(chain)) >= -1.0e-5, "conditional risk inequality")
    elif runner == "planes":
        labels = ("complete", "matching", "star", "wigra")
        costs = [row[m + "_cost"] for m in labels]
        require(
            0 < row["decisions"] <= 248
            and min(costs) >= 0
            and min(np.diff(costs)) >= -1e-5
            and min(row[m + "_future"] for m in labels) >= 0,
            "inconsistent support graph comparison",
        )
    elif runner == "oracle":
        require(
            min(
                row[k]
                for k in ("wigra_future", "stay_future", "oracle_future", "transfers")
            )
            >= 0,
            "invalid cost",
        )
        require(
            0 <= row["oracle_cost"] <= row["wigra_cost"] + 1e-5
            and row["wigra_cost"] <= row["stay_cost"] + 1e-5,
            "spectral inequality",
        )
        require(
            row["decisions"] > 0
            and (row["spearman"] is None or abs(row["spearman"]) <= 1),
            "invalid oracle sample",
        )
    elif runner == "replay":
        require(
            0
            <= row["hindsight"]
            <= min(row["stay"], row["static"], row["causal"]) + 1e-7,
            "hindsight inequality",
        )
        require(
            row["budget"] == opts["budget"]
            and 0 <= row["changed"] <= row["decisions"] <= 27,
            "replay settings",
        )
    elif runner == "stability":
        count = row["decisions"]
        stable = [row[f"stable_{j}"] for j in (1, 5, 20)]
        regret = [row[f"regret_{j}"] for j in (1, 5, 20)]
        require(
            row["budget"] == opts["budget"]
            and 0 < count <= 27
            and 0 <= row["suboptimal"] <= row["revised"] <= count
            and 0 <= row["three"] <= count
            and 0 <= row["static_changed"] <= count
            and 0 <= row["radius_sum"] <= count
            and row["forecast_packet"] >= 0,
            "invalid allocation certificate",
        )
        require(
            count >= stable[0] >= stable[1] >= stable[2] >= 0
            and 0 <= regret[0] <= regret[1] <= regret[2]
            and all(
                (n == count) == (r == 0) for n, r in zip(stable, regret, strict=True)
            ),
            "inconsistent sensitivity curve",
        )
        eps = 1e-12 * (1 + row["forecast_packet"])
        require(
            5 * regret[0] <= regret[1] + eps
            and 4 * regret[1] <= regret[2] + eps
            and regret[2] <= 0.4 * row["forecast_packet"] + eps,
            "infeasible worst excess",
        )
        limit = sum(x * y for x, y in zip([0.01, 0.04, 0.15], stable, strict=True))
        upper = 0.01 * count + sum(
            x * y for x, y in zip([0.04, 0.15, 0.8], stable, strict=True)
        )
        require(
            limit - 1e-10 <= row["radius_sum"] <= upper + 1e-10, "invalid margin sum"
        )
    elif runner == "pricing":
        require(
            row["budget"] == opts["budget"]
            and 0 < row["decisions"] <= 27
            and 0 <= row["revised"] <= row["decisions"]
            and 0 <= row["nonconvex"] <= row["triples"] <= 32 * row["decisions"],
            "invalid price sample",
        )
        eps = 1e-8 * (1 + row["forecast_packet"])
        require(
            0 <= row["spectral"] <= row["limited"] + eps
            and row["limited"] <= min(row["menu"], row["forecast_packet"]) + eps
            and row["menu"] <= row["unrounded"] + eps
            and row["forecast_packet"]
            <= min(row["forecast_plane"], row["forecast_stay"]) + eps,
            "invalid causal lower bounds",
        )
        require(
            0
            <= row["hindsight"]
            <= min(
                row["future_" + k] for k in ("plane", "packet", "unanchored", "stay")
            )
            + 1e-7,
            "invalid future lower bound",
        )
    elif runner == "forecast":
        require(
            row["prediction_ss"] >= 0
            and row["cross"] ** 2 <= row["fixed_sse"] * row["prediction_ss"] + 1e-6,
            "forecast moment",
        )
        require(
            row["count"] == 24 * 32 * (512 - 16)
            and min(row["fixed_sse"], row["causal_sse"]) >= 0,
            "forecast settings",
        )
    elif runner == "timing":
        require(row["state"] > 0 and row["static"] >= 0, "timing resources")
        require(
            row["budget"]
            == opts.get("bits", 3.125 if opts["mode"] in ("codec", "bolt") else 2304),
            "timing bound",
        )
        require(
            len(row["step_ns"]) == opts["steps"]
            and min(row["step_ns"]) > 0
            and row["prefill_ns"] > 0
            and row["encode_ns"] >= 0,
            "invalid timer",
        )
    elif runner == "footprint":
        if row["model"] == "rwkv":
            extra = 393216
            cap = 24 * 32 * 2304
            full = 24 * 32 * 64 * 64 * 4
        else:
            extra = 6279168 + 18432 * row["steps"]
            cap = 1200 * row["length"]
            full = 6144 * row["length"]
        require(
            row["state"] == row["payload"] + extra and row["static"] >= 0,
            "inconsistent state components",
        )
        require(
            row["payload"] == full
            if row["method"] == "dense"
            else row["payload"] <= cap,
            "invalid measured payload",
        )
        require(0 < row["weight_storage"] <= row["weight_arrays"], "parameter storage")
        require(
            row["model"] == opts["mode"] and 0 < row["payload"] <= row["state"],
            "retained memory",
        )
        require(
            all(
                0 < row[k] <= row["peak_rss"]
                for k in (
                    "ready_rss",
                    "carried_rss",
                    "decoded_rss",
                    "prefill_peak",
                    "encoded_peak",
                )
            ),
            "RSS ordering",
        )


def read(directory, name):
    spec = catalog()[name]
    runner, opts = spec["runner"], spec["args"]
    fields = FIELDS[runner].split()
    dims = dimensions(spec)
    expected = set(itertools.product(*dims))
    paired = {}
    rows = {}
    with (directory / f"{name}.csv").open(newline="") as f:
        reader = csv.DictReader(f)
        require(
            reader.fieldnames in (fields, fields + DURATIONS.get(runner, [])),
            "unexpected columns",
        )
        for i, raw in enumerate(reader, 2):
            try:
                require(
                    None not in raw and None not in raw.values(),
                    "truncated or excess fields",
                )
                row = {k: value(k, raw[k]) for k in fields}
                index = key(row)
                require(index in expected, "duplicate or unexpected observation")
                expected.remove(index)
                validate(row, runner, opts)
                signature = tuple(
                    row.get(k) for k in ("probes", "hot", "far", "tokens", "total")
                )
                if runner == "footprint":
                    signature += (row["weight_arrays"], row["weight_storage"])
                if runner == "bolt_eval":
                    signature += (row["decode_bytes"] - row["prefix_bytes"],)
                require(
                    paired.setdefault(
                        index[:1]
                        if runner == "routing" or name == "paper_qa"
                        else index[:2],
                        signature,
                    )
                    == signature,
                    "unpaired observations",
                )
                rows[index] = row
            except (TypeError, ValueError, KeyError) as exc:
                raise ValueError(f"{name} row {i} failed validation ({exc})") from exc
    require(not expected, f"{name} missing {len(expected)} observations")
    return rows


def export(rows, directory, name):
    fields = FIELDS[catalog()[name]["runner"]].split()
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / f"{name}.csv").open("x", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(fields)
        for idx in sorted(rows):
            row = rows[idx]
            writer.writerow(
                "/".join(map(str, row[k])) if k in VECTORS and row[k] else row[k]
                for k in fields
            )
    require(rows == read(directory, name), "export changed values")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument(
        "--export", type=Path, help="write normalized CSV files into a new directory"
    )
    args = parse_runs(parser)
    for name in args.names or protocol()["suites"]:
        data = read(args.source, name)
        if args.export:
            export(data, args.export, name)
        print(name, len(data), flush=True)
