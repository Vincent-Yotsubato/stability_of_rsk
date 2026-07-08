from __future__ import annotations

import csv
import math
from pathlib import Path


SUMMARY_FIELDS = [
    "preset",
    "trial",
    "profile",
    "target_kappa",
    "active_demmel",
    "active_spectral",
    "kkt_margin",
    "rsk_final_error",
    "cas_error",
    "direct_error",
    "cas_accept_iter",
    "certificate_source",
    "support_precision",
    "support_recall",
    "support_exact",
]


def write_summary_csv(rows: list[dict[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in SUMMARY_FIELDS})


def _fmt_sci(value: object) -> str:
    try:
        return f"{float(value):.2e}"
    except (TypeError, ValueError):
        return str(value)


def _fmt_sci_latex(value: float) -> str:
    if not math.isfinite(value):
        return "--"
    mantissa, exponent = f"{value:.2e}".split("e")
    return rf"${mantissa}\times10^{{{int(exponent)}}}$"


def _fmt_range_latex(values: list[float]) -> str:
    finite = [value for value in values if math.isfinite(value)]
    if not finite:
        return "--"
    return f"{_fmt_sci_latex(min(finite))}--{_fmt_sci_latex(max(finite))}"


def _fmt_target_kappa(value: float) -> str:
    exponent = int(round(math.log10(value)))
    if math.isclose(value, 10.0**exponent):
        return rf"$10^{exponent}$"
    return _fmt_sci_latex(value)


def write_latex_table(rows: list[dict[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}rlllll@{}}",
        r"\toprule",
        r"Target $\kappa_{\rm e}(A_J)$ & Plain RSK & Auto certs & Auto CAS-RSK-LSIR & Supplied-support LSIR & Direct LS \\",
        r"\midrule",
    ]

    kappas = sorted({float(row["target_kappa"]) for row in rows})
    for kappa in kappas:
        group = [row for row in rows if float(row["target_kappa"]) == kappa]
        auto_rows = [row for row in group if str(row["certificate_source"]) == "rsk-candidate"]
        supplied_rows = [
            row for row in group if str(row["certificate_source"]) == "certificate-tail"
        ]
        total = len(group)
        auto_count = len(auto_rows)
        auto_range = (
            _fmt_range_latex([float(row["cas_error"]) for row in auto_rows])
            if auto_rows
            else "no cert."
        )
        supplied_range = _fmt_range_latex(
            [float(row["cas_error"]) for row in supplied_rows]
        )
        lines.append(
            " & ".join(
                [
                    _fmt_target_kappa(kappa),
                    _fmt_range_latex([float(row["rsk_final_error"]) for row in group]),
                    f"{auto_count}/{total}",
                    auto_range,
                    supplied_range,
                    _fmt_range_latex([float(row["direct_error"]) for row in group]),
                ]
            )
            + r" \\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")
