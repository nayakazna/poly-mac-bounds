import json
import re

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "font.family": "serif", "mathtext.fontset": "stix", "axes.grid": True,
                     "grid.alpha": .25, "pdf.fonttype": 42})
COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]
OUTPUT_DIR, FIGURE_DIR, TABLE_DIR = "../outputs/", "../docs/figures/", "../docs/tables/"
FIELD_SIZE = {"GF(2^8)": 256, "GF(2^12)": 4096, "GF(251)": 251, "GF(4093)": 4093}
FIELD_TEX = {"GF(2^8)": "GF($2^{8}$)", "GF(2^16)": "GF($2^{16}$)", "GF(2^128)": "GF($2^{128}$)",
             "GF(251)": "GF(251)", "GF(65521)": "GF(65521)", "GF(2^130-5)": "GF($2^{130}\\!-\\!5$)"}
MESSAGE_LENGTHS = [1, 2, 4, 8, 16, 32]
MODIFIED_BLOCKS = [1, 2, 3, 4, 5, 6]
PLOTTED_TAG_BITS = (6, 8, 12)

exp1, exp2, exp3 = [json.load(open(OUTPUT_DIR + f"exp{i}.json")) for i in (1, 2, 3)]


def field_label(name):
    return re.sub(r"2\^(\d+)", r"$2^{\1}$", name)


def write_table(filename, header, rows, footer=""):
    with open(TABLE_DIR + filename, "w") as f:
        f.write(header + "\n".join(rows) + footer + "\n\\bottomrule\n\\end{tabular}\n")


def plot_single_query_forgery():
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    lengths = np.array(MESSAGE_LENGTHS)
    ax.plot(lengths, lengths, "k-", lw=1, label=r"batas $\ell$")
    for (name, cells), color, marker in zip(exp1.items(), COLORS, "osD^"):
        scaled = [cells[str(l)]["adv_mc"] * FIELD_SIZE[name] for l in MESSAGE_LENGTHS]
        ax.plot(lengths, scaled, marker, color=color, ms=4.5, mfc="none", label=field_label(name))
    random_mean = [np.mean([cells[str(l)]["rand_exact"] * FIELD_SIZE[n] for n, cells in exp1.items()])
                   for l in MESSAGE_LENGTHS]
    ax.plot(lengths, random_mean, "x--", color="gray", ms=4.5, label="selisih acak (rata-rata)")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=2)
    ax.set_xlabel(r"panjang pesan $\ell$ (blok)")
    ax.set_ylabel(r"laju pemalsuan $\times\,|F|$")
    ax.legend(fontsize=5.5, frameon=False, loc="upper left",
              title="adversarial per medan", title_fontsize=5.5)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR + "exp1.pdf")
    plt.close(fig)


def plot_key_recovery_time():
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    for (name, timings), color, marker in zip(exp2["time"].items(), COLORS, "osD^"):
        lengths = sorted(int(l) for l in timings)
        ax.plot(lengths, [timings[str(l)] for l in lengths], marker + "-",
                color=color, ms=4, lw=1, label=field_label(name))
    reference = np.array([4, 128.])
    ax.plot(reference, 0.54 * (reference / 4) ** 2, ":", color="gray", lw=1, label=r"$\propto \ell^{2}$")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel(r"panjang pesan $\ell$ (blok)")
    ax.set_ylabel("waktu pemulihan kunci (ms)")
    ax.legend(fontsize=6, frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR + "exp2.pdf")
    plt.close(fig)


def plot_truncated_tags():
    fig, (ax_binary, ax_prime) = plt.subplots(1, 2, figsize=(3.5, 2.5), sharey=True)
    cells = exp3["n16"]

    def series(tag_bits, key):
        return [np.log2(cells[f"{tag_bits},{k}"][key]) for k in MODIFIED_BLOCKS]

    for tag_bits, color in zip(PLOTTED_TAG_BITS, COLORS):
        ax_binary.plot(MODIFIED_BLOCKS, series(tag_bits, "fer_exact"), "o-",
                       color=color, ms=3.5, lw=1, label=f"$t={tag_bits}$")
        ax_binary.plot(MODIFIED_BLOCKS, series(tag_bits, "bound"), "k:", lw=.8)
        ax_binary.plot(MODIFIED_BLOCKS, series(tag_bits, "rand"), "--", color=color, lw=.8)
    ax_binary.set_title(r"(a) $\mathrm{GF}(2^{16})$", fontsize=8)
    ax_binary.set_xlabel(r"$k$ (blok dimodifikasi)")
    ax_binary.set_ylabel(r"$\log_2$ peluang pemalsuan")
    ax_binary.legend(fontsize=6, frameon=False, loc="lower right")

    for tag_bits, color in zip(PLOTTED_TAG_BITS, COLORS):
        ax_prime.plot(MODIFIED_BLOCKS, series(tag_bits, "gp_best"), "s-", color=color, ms=3.5, lw=1)
        ax_prime.plot(MODIFIED_BLOCKS, [-tag_bits] * len(MODIFIED_BLOCKS), "--", color=color, lw=.8)
    ax_prime.set_title(r"(b) $\mathrm{GF}(65521)$", fontsize=8)
    ax_prime.set_xlabel(r"$k$ (blok dimodifikasi)")

    fig.tight_layout()
    fig.savefig(FIGURE_DIR + "exp3.pdf")
    plt.close(fig)


def write_forgery_table():
    rows = []
    for length in MESSAGE_LENGTHS:
        ratios = [f"{exp1[n][str(length)]['adv_mc'] * FIELD_SIZE[n] / length:.2f}" for n in exp1]
        rows.append(f"{length} & " + " & ".join(ratios) + r" \\")
    random_cells = " & ".join(
        f"{np.mean([exp1[n][str(l)]['rand_exact'] * FIELD_SIZE[n] for l in MESSAGE_LENGTHS]):.2f}"
        for n in exp1)
    write_table(
        "tab1.tex",
        "\\begin{tabular}{@{}rcccc@{}}\n\\toprule\n"
        "$\\ell$ & GF($2^8$) & GF($2^{12}$) & GF(251) & GF(4093) \\\\\n\\midrule\n",
        rows,
        "\n\\midrule\nacak$^{\\dagger}$ & " + random_cells + " \\\\")


def write_nonce_reuse_table():
    rows = []
    for name, stats in exp2["dist"].items():
        trials, used = stats["trials"], stats["used"]
        three_queries = 100 * used.get("3", 0) / trials
        four_queries = 100 * used.get("4", 0) / trials
        rows.append(f"{FIELD_TEX[name]} & {trials} & {three_queries:.1f} & {four_queries:.1f} & "
                    f"{stats['key_ok']}/{trials} & {stats['forgery_ok']}/{trials} \\\\")
    write_table(
        "tab2.tex",
        "\\begin{tabular}{@{}lrrrcc@{}}\n\\toprule\n"
        "Medan & Uji & $q{=}3$ (\\%) & $q{=}4$ (\\%) & $h$ pulih & forgery \\\\\n\\midrule\n",
        rows)


def write_truncation_table(tag_bits=8):
    def per_mille(x):
        return f"{x * 1000:.2f}"

    rows = []
    for k in MODIFIED_BLOCKS:
        cell = exp3["n16"][f"{tag_bits},{k}"]
        values = [cell[key] for key in ("bound", "fer_exact", "fer_mc", "rand", "gp_rand", "gp_xfer", "gp_best")]
        rows.append(f"{k} & {cell['ell']} & " + " & ".join(map(per_mille, values)) + " \\\\")
    write_table(
        "tab3.tex",
        "\\begin{tabular}{@{}rrrrrrrrr@{}}\n\\toprule\n"
        " & & & \\multicolumn{3}{c}{GF($2^{16}$)} & \\multicolumn{3}{c}{GF(65521)} \\\\\n"
        "\\cmidrule(lr){4-6}\\cmidrule(l){7-9}\n"
        "$k$ & $\\ell$ & batas & Frob. & Frob.\\,MC & acak & acak & transfer & terbaik \\\\\n\\midrule\n",
        rows)


def print_summary():
    n16, n32 = exp3["n16"].values(), exp3["n32"].values()

    def ratio_to_ideal(key):
        return [c[key] / 2.0 ** -c["t"] for c in n16]

    print("exact==bound everywhere (n=16):", all(abs(c["fer_exact"] - c["bound"]) < 1e-12 for c in n16))
    print("max rel MC dev (rate<=0.01):",
          max(abs(c["fer_mc"] / c["fer_exact"] - 1) for c in n16 if c["fer_exact"] <= 0.01))
    best = ratio_to_ideal("gp_best")
    print("GF(p) best/2^-t range", min(best), max(best), "mean", np.mean(best))
    print("GF(p) rand/2^-t range", min(ratio_to_ideal("gp_rand")), max(ratio_to_ideal("gp_rand")))
    print("GF(p) xfer/2^-t range", min(ratio_to_ideal("gp_xfer")), max(ratio_to_ideal("gp_xfer")))
    print("Frobenius gain at k=6", [c["fer_exact"] / 2.0 ** -c["t"] for c in n16 if c["k"] == 6])
    print("n32 all exact==bound:", all(abs(c["fer_exact"] - c["bound"]) < 1e-12 for c in n32))
    print("n32 max MC/exact dev", max(abs(c["fer_mc"] / c["fer_exact"] - 1) for c in n32 if c["fer_exact"] < 1))
    exp1_cells = [exp1[n][str(l)] for n in exp1 for l in MESSAGE_LENGTHS]
    print("exp1 max MC/bound dev", max(abs(c["adv_mc"] / c["bound"] - 1) for c in exp1_cells),
          "adv_exact==bound", all(c["adv_exact"] == c["bound"] for c in exp1_cells))


if __name__ == "__main__":
    plot_single_query_forgery()
    plot_key_recovery_time()
    plot_truncated_tags()
    write_forgery_table()
    write_nonce_reuse_table()
    write_truncation_table()
    print_summary()
