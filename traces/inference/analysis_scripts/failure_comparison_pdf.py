#!/usr/bin/env python3
"""PDF report: why Swiss AI fails more often than GitHub Copilot.

Run failure_comparison.py first; this script only reads analysis_results/failure_comparison/ (numbers.json and charts)
and writes swissai_vs_copilot_failures.pdf there. Needs reportlab.
"""
import json
from pathlib import Path

import matplotlib
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

DIR = Path(__file__).resolve().parent.parent / "analysis_results" / "failure_comparison"
PDF = DIR / "swissai_vs_copilot_failures.pdf"
SA, GH = "swissai/all", "ghcp-2026/coding-agent"

FONTS = Path(matplotlib.get_data_path()) / "fonts" / "ttf"  # the charts' font, so text and charts match
for name, file in (("Sans", "DejaVuSans.ttf"), ("Sans-Bold", "DejaVuSans-Bold.ttf"), ("Sans-Italic", "DejaVuSans-Oblique.ttf"),
                   ("Sans-BoldItalic", "DejaVuSans-BoldOblique.ttf")):
    pdfmetrics.registerFont(TTFont(name, str(FONTS / file)))
pdfmetrics.registerFontFamily("Sans", normal="Sans", bold="Sans-Bold", italic="Sans-Italic", boldItalic="Sans-BoldItalic")

INK, INK2, RULE, TINT = colors.HexColor("#191919"), colors.HexColor("#666666"), colors.HexColor("#d9d9d9"), colors.HexColor("#f3f6fa")
BLUE, ORANGE = colors.HexColor("#257de0"), colors.HexColor("#f47230")
WIDTH = A4[0] - 2 * 2.2 * cm

S = {
    "title": ParagraphStyle("title", fontName="Sans-Bold", fontSize=20, leading=25, textColor=INK, spaceAfter=6),
    "subtitle": ParagraphStyle("subtitle", fontName="Sans", fontSize=10.5, leading=14, textColor=INK2, spaceAfter=16),
    "h1": ParagraphStyle("h1", fontName="Sans-Bold", fontSize=13.5, leading=17, textColor=INK, spaceBefore=14, spaceAfter=6,
                         keepWithNext=1),
    "h2": ParagraphStyle("h2", fontName="Sans-Bold", fontSize=10.5, leading=14, textColor=INK, spaceBefore=8, spaceAfter=3,
                         keepWithNext=1),
    "body": ParagraphStyle("body", fontName="Sans", fontSize=9, leading=13.2, textColor=INK, spaceAfter=6, alignment=TA_LEFT),
    "bullet": ParagraphStyle("bullet", fontName="Sans", fontSize=9, leading=13.2, textColor=INK, leftIndent=12, bulletIndent=2,
                             spaceAfter=3),
    "caption": ParagraphStyle("caption", fontName="Sans-Italic", fontSize=7.8, leading=10.5, textColor=INK2, spaceBefore=2,
                              spaceAfter=10),
    "cell": ParagraphStyle("cell", fontName="Sans", fontSize=7.8, leading=10, textColor=INK),
    "cellb": ParagraphStyle("cellb", fontName="Sans-Bold", fontSize=7.8, leading=10, textColor=INK),
    "box": ParagraphStyle("box", fontName="Sans", fontSize=9, leading=13.2, textColor=INK, leftIndent=12, bulletIndent=2, spaceAfter=4),
}

r = json.loads((DIR / "numbers.json").read_text())
sa, gh = r[SA], r[GH]
H, G = sa["headline"], gh["headline"]
C, CG = sa["concentration"], gh["concentration"]
I = sa["incidents"]
CP = gh["copilot"]


def pct(x, d=1):
    return f"{x * 100:.{d}f}%"


def n(x):
    return f"{x:,.0f}"


def P(text, style="body"):
    return Paragraph(text, S[style])


def bullets(items, style="bullet"):
    return [Paragraph(t, S[style], bulletText="•") for t in items]


def figure(file, caption, width=WIDTH):
    from PIL import Image as PILImage
    w, h = PILImage.open(DIR / file).size
    return KeepTogether([Image(str(DIR / file), width=width, height=width * h / w), P(caption, "caption")])


def table(rows, widths, header=True, align_right_from=1, zebra=True):
    data = [[c if isinstance(c, Paragraph) else Paragraph(str(c), S["cellb" if header and i == 0 else "cell"]) for c in row]
            for i, row in enumerate(rows)]
    t = Table(data, colWidths=[w * WIDTH for w in widths], repeatRows=1 if header else 0)
    style = [("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
             ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
             ("LINEBELOW", (0, 0), (-1, 0), 0.8, INK2), ("LINEBELOW", (0, -1), (-1, -1), 0.5, RULE)]
    if zebra:
        style += [("BACKGROUND", (0, i), (-1, i), TINT) for i in range(2, len(rows), 2)]
    t.setStyle(TableStyle(style))
    return t


def boxed(flowables):
    t = Table([[flowables]], colWidths=[WIDTH])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), TINT), ("LINEBEFORE", (0, 0), (0, -1), 2.5, BLUE),
                           ("LEFTPADDING", (0, 0), (-1, -1), 10), ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                           ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    return t


def page(canvas, doc):
    canvas.saveState()
    canvas.setFont("Sans", 7.5)
    canvas.setFillColor(INK2)
    canvas.drawString(2.2 * cm, 1.3 * cm, "Failed requests: Swiss AI and GitHub Copilot · LLM Trace Archive")
    canvas.drawRightString(A4[0] - 2.2 * cm, 1.3 * cm, f"{doc.page}")
    canvas.restoreState()


# What happened on each of the 10 worst days (read from the hourly data, see section 4)
PATTERN = {
    "2025-04-01": ("Model down", "100% of requests fail from 01:00 to 07:00 UTC at a fixed 15,200 per hour; normal from 08:00"),
    "2025-05-09": ("Overload", "170,000 requests in the 09:00 hour, about 40× the hours before; 96% fail in that hour"),
    "2025-05-26": ("Mixed", "an evaluation of four experimental Apertus-8B checkpoints; one is down from 00:00 to "
                   "03:00 UTC, two others fail under load and then 100% from 12:00 to 15:00"),
    "2025-06-29": ("Backend failures", "errors take about 1.3 s, none under 0.1 s; 77× the daily requests of the week before"),
    "2025-07-12": ("Overload", "successes capped at about 5,000–6,000 per hour while 20,000–50,000 arrive"),
    "2025-07-13": ("Overload", "same job as 12 July after a quiet night in which demand fell below capacity"),
    "2025-07-24": ("Overload", "new traffic to a vision model; fails once arrivals pass about 12,000 per hour"),
    "2025-07-27": ("Overload", "963,000 requests in one day; 10–58% fail in the busy hours, 97% in the last one"),
    "2025-08-09": ("Overload", "1.2 million requests in one day; 28–54% fail in the evening hours"),
    "2025-10-17": ("Model down", "100% fail from 03:00 to 07:00 UTC with 1.3 s errors; normal from 16:00"),
}


def build():
    ratio = H["error_rate"] / G["error_rate"]
    bands = H["error_latency_bands"]
    two_bands = bands["under 0.1 s"] + bands["1–1.25 s"] + bands["1.25–1.5 s"]
    fl = sa["filters"]
    load = {b["load"]: b for b in sa["load"]["bins"]}
    groups = {g["group"]: g for g in sa["models"]["groups"]}
    top = {t["model"]: t for t in sa["models"]["top"]}
    ini = CP["initiator"]
    story = []

    # ---- title and summary ----
    story += [P(f"Why Swiss AI fails {ratio:.0f} times more often than GitHub Copilot", "title"),
              P("A comparison of the failed requests in two LLM inference traces of the LLM Trace Archive: the Swiss AI serving "
                "platform (July 2024 – October 2025) and one week of GitHub Copilot's coding agent (June 2026).", "subtitle")]
    story.append(boxed([P("<b>Summary</b>", "h2")] + bullets([
        f"<b>{pct(H['error_rate'])} of Swiss AI requests fail, against {pct(G['error_rate'], 2)} in GitHub Copilot</b> "
        f"({n(H['errors'])} of {n(H['requests'])} requests, against {n(G['errors'])} of {n(G['requests'])}).",
        f"<b>Swiss AI errors are mechanical.</b> {pct(two_bands, 0)} of them end at one of two fixed times: within 0.1 s "
        f"({pct(bands['under 0.1 s'], 0)}) or after 1.0–1.5 s ({pct(bands['1–1.25 s'] + bands['1.25–1.5 s'], 0)}). None returns a single "
        f"output token. The request is turned away before or at the start of inference. Copilot errors are spread from 0.1 s to minutes.",
        f"<b>Swiss AI errors come in incidents, not as a background rate.</b> Half of all errors fall in just "
        f"{C['hours_for_half_of_errors']} hours out of {n(C['hours'])}, and {I['count']} incidents (hours in which at least half "
        f"of the requests fail) hold {pct(I['share_of_errors'], 0)} of the errors. In {pct(I['active_hours_without_errors'], 0)} "
        f"of the hours with traffic nothing fails at all. Copilot's error rate stays between 0.3% and 1.4% every hour of its week.",
        "<b>Incidents have three causes:</b> a batch job sends a model far more requests than it can serve and the excess is rejected "
        "(overload); a model is down for hours, often at night, while a script keeps sending; or the backend fails after accepting "
        "the request. Each incident involves one model.",
        f"<b>The models matter less than how they are run.</b> Public models such as Llama-3.3-70B fail {pct(top['meta-llama/Llama-3.3-70B-Instruct']['error_rate'])} "
        f"of the time on Swiss AI, but DeepSeek-R1-Distill-Llama-70B fails only {pct(top['deepseek-ai/DeepSeek-R1-Distill-Llama-70B']['error_rate'], 2)} "
        f"of {n(top['deepseek-ai/DeepSeek-R1-Distill-Llama-70B']['requests'])} requests on the same platform.",
        f"<b>The gap shrinks but does not close.</b> Without the errors under 0.1 s, Swiss AI's error rate is "
        f"{pct(fl['errors under 0.1 s']['error_rate'])}; outside the incident hours it is {pct(I['error_rate_outside'])}. Both are "
        f"still about {I['error_rate_outside'] / G['error_rate']:.0f}–{fl['errors under 0.1 s']['error_rate'] / G['error_rate']:.0f}× Copilot's.",
    ], "box")))
    story.append(Spacer(1, 10))

    story.append(table([
        ["", "Swiss AI", "GitHub Copilot"],
        ["Requests", n(H["requests"]), n(G["requests"])],
        ["Period", f"{H['first_day']} to {H['last_day']} ({H['days_with_requests']} days with traffic)",
         f"{G['first_day']} to {G['last_day']} (7 days)"],
        ["Models", f"{H['models']} model names", f"{G['models']} (anonymised)"],
        ["Requests per day, median", n(H["median_requests_per_day"]), n(G["median_requests_per_day"])],
        ["Error rate", f"<b>{pct(H['error_rate'])}</b>", f"<b>{pct(G['error_rate'], 2)}</b>"],
        ["Cancelled by the user", "not recorded", pct(G["cancelled_rate"], 2)],
        ["Median latency, error / success", f"{H['error_latency_p50']:.3f} s / {H['ok_latency_p50']:.1f} s",
         f"{G['error_latency_p50']:.2f} s / {G['ok_latency_p50']:.1f} s"],
        ["Errors faster than 0.1 s", pct(H["errors_under_100ms"]), pct(G["errors_under_100ms"])],
        ["Errors with any output token", pct(H["errors_with_output_tokens"]), pct(G["errors_with_output_tokens"])],
        ["Half of the errors fall in", f"{C['hours_for_half_of_errors']} of {n(C['hours'])} hours",
         f"{CG['hours_for_half_of_errors']} of {n(CG['hours'])} hours"],
        ["Hours with at least 50% errors", f"{I['hours']} in {I['count']} incidents", "none"],
    ], [0.34, 0.36, 0.30]))
    story.append(P("Table 1. The two traces side by side. Hours count only the hours with at least one request; "
                   "an hour needs at least 100 requests to count as an incident hour.", "caption"))

    # ---- 1. the traces ----
    story.append(P("1. The two traces", "h1"))
    story.append(P(
        "<b>Swiss AI</b> logs every request to the LLM serving platform of the Swiss AI research cluster, an inference service that "
        "researchers call from their own scripts and tools. It serves many open-weight models (Llama, Qwen, DeepSeek and others) and "
        "Swiss AI's own Apertus models and training checkpoints, on A100 and GH200 GPUs. A request has the status <i>DEFAULT</i> "
        "(success) or <i>ERROR</i>; there are no error codes and no user or session identifiers."))
    story.append(P(
        "<b>GitHub Copilot</b> is a uniform sample of the agentic coding sessions of non-enterprise users during one week. Each "
        "row is one LLM call; a session has turns (user messages) and a turn has one or more calls, made by the user or by the "
        "agent. The status is <i>Success</i>, <i>Failure</i>, <i>UserFault</i> (both counted as errors here) or <i>UserCancel</i> "
        "(the user stopped the call; not an error). Model names are anonymised."))
    story.append(P(
        "Neither trace says <i>why</i> a request failed. The causes in this report are inferred from when the errors happen, how "
        "long they take, and which model they hit. Section 9 lists the differences between the traces that limit the comparison."))

    # ---- 2. errors are mechanical ----
    story.append(P("2. Swiss AI errors are rejections, not failed generations", "h1"))
    story.append(P(
        f"The median Swiss AI error returns after <b>{H['error_latency_p50'] * 1000:.0f} ms</b>, against {G['error_latency_p50']:.2f} s "
        f"for Copilot and {H['ok_latency_p50']:.1f} s for a successful Swiss AI request. No Swiss AI error produced an output token, and "
        f"{pct(H['errors_without_token_counts'])} have no token counts at all. A request that fails in a few milliseconds never "
        "reached a GPU: the gateway or router turned it away, for example because no worker for that model was available or its "
        "queue was full."))
    story.append(figure("error_latency_cdf.png",
                        "Figure 1. Cumulative share of the errors by latency. Swiss AI errors fall in two steps, under 0.1 s and "
                        "around 1.3 s; Copilot errors are spread over four orders of magnitude."))
    story.append(table([
        ["Latency of the error", "Swiss AI", "GitHub Copilot"],
        *[[k, pct(H["error_latency_bands"][k]), pct(G["error_latency_bands"][k])] for k in H["error_latency_bands"]],
    ], [0.4, 0.3, 0.3]))
    story.append(P("Table 2. Errors by latency band.", "caption"))
    story.append(P(
        f"The second step is narrow: {pct(bands['1.25–1.5 s'], 0)} of Swiss AI errors take between 1.25 and 1.5 s, spread evenly "
        "between 1.30 and 1.38 s, and they come from a few models (mostly Qwen3-32B, Qwen3-Next-80B and Llama-3.1-70B). A fixed "
        "delay like this points to a mechanism of the platform, such as a router that waits about a second for a worker and then "
        f"gives up, or a worker that fails while it sets up the request. A third, small group ends at <b>30 minutes</b> (1,795–1,810 s; "
        f"{pct(bands['about 30 min'], 2)} of the errors, {n(bands['about 30 min'] * H['errors'])} requests), while only "
        f"{H['ok_requests_about_30_min']} successful requests took that long: a hard 30-minute timeout."))
    story.append(P(
        f"Copilot errors look different. Only {pct(G['errors_under_100ms'])} end within 0.1 s, {pct(G['error_latency_bands']['1.5–30 s'], 0)} "
        f"take 1.5–30 s and {pct(G['errors_over_30s'], 0)} take longer than 30 s. Most of them happen while the request is "
        "being processed, not at the door."))

    # ---- 3. incidents ----
    story.append(P("3. Swiss AI errors come in incidents", "h1"))
    story.append(P(
        f"Errors in Swiss AI are not spread over time. The worst 1% of the hours hold {pct(C['errors_in_worst_1pct_hours'], 0)} of all "
        f"errors and the worst 10% hold {pct(C['errors_in_worst_10pct_hours'], 0)}. The ten days with most errors hold "
        f"{pct(C['errors_in_worst_10_days'], 0)}. In Copilot the worst 10% of the hours hold {pct(CG['errors_in_worst_10pct_hours'], 0)} "
        "of the errors, little more than an even spread would give."))
    story.append(figure("error_concentration.png",
                        "Figure 2. Hours sorted from most to fewest errors, against the share of all errors they hold. The dashed "
                        "line is what the curve would be if every hour had the same number of errors."))
    story.append(P(
        f"We call an <b>incident</b> a run of consecutive hours with at least 100 requests in which at least half of the requests fail. "
        f"Swiss AI has <b>{I['count']} incidents</b> lasting {I['hours']} hours in total (median {I['median_h']:.0f} hour, longest "
        f"{I['longest_h']} hours). They contain {pct(I['share_of_requests'], 0)} of the requests but {pct(I['share_of_errors'], 0)} of "
        f"the errors. Copilot has none: its worst hour has an error rate of 1.4%."))
    story.append(P(
        f"Between incidents, Swiss AI is usually quiet: in {pct(I['active_hours_without_errors'], 0)} of the hours with at least 100 "
        f"requests, not one request failed, and the median hourly error rate is {pct(C['median_hourly_error_rate'])}. Copilot never has "
        f"an hour without errors (at about 55,000 calls per hour, a 0.5% background always shows), and its median hour has "
        f"{pct(CG['median_hourly_error_rate'], 2)}. The two platforms fail in different ways: Swiss AI rarely, but then massively; "
        "Copilot a little, all the time."))
    cl, clg = sa["clustering"], gh["clustering"]
    story.append(P(
        f"Errors also follow each other. If the previous request to the same model failed, the next one fails with probability "
        f"<b>{pct(cl['p_error_after_error'], 0)}</b> in Swiss AI, against {pct(cl['p_error_after_ok'])} after a success. In Copilot the "
        f"same numbers are {pct(clg['p_error_after_error'])} and {pct(clg['p_error_after_ok'], 2)}. In Swiss AI an error says that the "
        "model is in trouble; in Copilot it says little about the next call to that model."))

    story.append(figure("swissai_daily.png", width=0.86 * WIDTH, caption=
                        "Figure 3. Swiss AI requests per day (log scale) and error rate per day, from November 2024. The blue "
                        "days are the ten with most errors. Before November 2024 there is very little traffic."))
    story.append(figure("copilot_hourly.png", width=0.86 * WIDTH, caption=
                        "Figure 4. GitHub Copilot requests and error rate per hour. The error rate stays under 1% except in the "
                        "first hour of the trace (1.4%)."))
    # ---- 4. ten worst days ----
    story.append(P("4. What happened on the ten worst days", "h1"))
    story.append(P(
        "The ten days with most errors are spread over April to October 2025. Only 12 and 13 July are consecutive: the same job hit "
        "Qwen3-32B from the evening of 12 July to the evening of 13 July, with a quiet night in between. On every day one model takes almost all errors, and on most days that model received far "
        "more requests than in the week before. The hourly data show three patterns; 26 May mixes all three."))
    rows = [["Day", "Requests", "Error rate", "Model with most errors", "Errors under 0.1 s", "Pattern", "What the hours show"]]
    for d in sa["top_days"]:
        kind, what = PATTERN[d["day"]]
        rows.append([d["day"], n(d["requests"]), pct(d["error_rate"], 0), d["main_model"].split("/")[-1].replace("-Instruct", ""),
                     pct(d["errors_under_100ms"], 0), f"<b>{kind}</b>", what])
    story.append(table(rows, [0.125, 0.11, 0.07, 0.165, 0.08, 0.12, 0.33]))
    story.append(P("Table 3. The ten days with most errors, in date order. Together they hold "
                   f"{pct(C['errors_in_worst_10_days'], 0)} of all Swiss AI errors.", "caption"))
    story.append(P("Overload (six of the ten days)", "h2"))
    story.append(P(
        "A job sends one model many more requests than it can serve. The model keeps serving at its limit and the gateway turns the "
        "rest away within milliseconds. On 12–13 July (Figure 5) Qwen3-32B served about 5,000 to 6,000 requests per hour no matter how "
        "many arrived; when 20,000 to 50,000 arrived, everything above that limit failed, and the successful requests waited a median "
        "of 50 to 70 s instead of about 25 s. Overnight, when arrivals fell to about 4,000 to 5,000 per hour, the errors stopped."))
    story.append(figure("july_12_13_qwen3_32b.png", width=0.86 * WIDTH, caption=
                        "Figure 5. Qwen3-32B on 12–13 July 2025. The successful requests (grey) stay at the same level every hour; "
                        "everything above it fails (blue). Latency rises with the queue."))
    story.append(P("Model down (two days) and failing checkpoints (one day)", "h2"))
    story.append(P(
        "On 1 April every request to Llama-3.3-70B failed from 01:00 to 07:00 UTC, at an almost constant 15,200 requests per hour, with "
        "the same <i>max_tokens</i> of 50 in most of them: a script sending at a fixed rate to a model that was down. The model came back "
        "at 08:00 UTC, 10:00 in Switzerland, which suggests that someone fixed it at the start of the working day. 17 October shows the "
        "same shape for Qwen3-Next-80B (every request with <i>max_tokens</i> 4096, all failing from 03:00 to 07:00 UTC). 26 May "
        "looks like an evaluation of four experimental Apertus-8B checkpoints: about 43,000 requests per hour to the first one failed "
        "within milliseconds from 00:00 to 03:00 UTC, as if it was not being served; two others failed partly under load in the "
        "morning and then completely from 12:00 to 15:00 UTC, with errors that were no longer instant."))
    story.append(P("Backend failures (one day, and parts of 26 May and 17 October)", "h2"))
    story.append(P(
        "On 29 June Qwen3-32B received 77 times its daily requests of the week before, and none of the errors came back within "
        "0.1 s; they took about 1.3 s. The requests were accepted and then failed, for "
        "example because a worker crashed, ran out of memory or timed out. The trace does not record which."))

    # ---- 5. load ----
    story.append(P("5. Sudden load, not high load", "h1"))
    story.append(P(
        "Removing the busiest 1% of minutes (30% of all requests) does not lower Swiss AI's error rate; it rises from "
        f"{pct(fl['nothing removed']['error_rate'])} to {pct(fl['busiest 1% of minutes']['error_rate'])}. High absolute load is not "
        "the problem: the platform serves over a million requests a day on its good days. What matters is load relative to what a "
        "model was provisioned for. Figure 6 compares each model's requests in an hour with its mean hourly requests in the week "
        f"before. Up to twice its usual load, a model fails {pct(load['1–2×']['error_rate'])} to {pct(load['< 1×']['error_rate'])} of "
        f"the time; at ten times or more, {pct(min(load[k]['error_rate'] for k in ('10–30×', '30–100×', '> 100×')))} to "
        f"{pct(max(load[k]['error_rate'] for k in ('10–30×', '30–100×', '> 100×')))}."))
    story.append(figure("error_rate_vs_load.png",
                        f"Figure 6. Swiss AI error rate per model and hour, grouped by how the hour's requests compare with the "
                        f"model's mean in the 7 days before. {sa['load']['models']} models with at least 10,000 requests that do not "
                        "always fail. Copilot is not shown: its trace is one week long, so there is no week before."))
    story.append(P(
        "Load explains only part of it: errors already happen at normal load (5–8%), and the jump is not steady. Outages that have "
        "nothing to do with load, such as the night of 1 April, add errors at every level."))

    # ---- 6. models ----
    story.append(P("6. Which models fail", "h1"))
    story.append(P(
        f"Swiss AI logs {H['models']} different model names; {sa['models']['models_over_50pct']} of them fail more often than they "
        f"succeed and {sa['models']['always_failing_models']} always fail. Many of these are typos or names that no longer exist "
        "(<i>Qwen/Qwen3-32Bb</i>, <i>meta-llama/meta-llama/Llama-3.3-70B-Instruct</i>, a list instead of a name), the kind of mistakes "
        "hand-written scripts make. They are many names but few requests: "
        f"{pct(groups['always fails (typo, removed model)']['share_of_errors'])} of the errors."))
    story.append(table([
        ["Swiss AI models", "Models", "Requests", "Error rate", "Share of all errors"],
        *[[g["group"][0].upper() + g["group"][1:], n(g["models"]), n(g["requests"]), pct(g["error_rate"]), pct(g["share_of_errors"])]
          for g in sa["models"]["groups"]],
    ], [0.42, 0.12, 0.16, 0.14, 0.16]))
    story.append(P("Table 4. Swiss AI models in three groups: names that always fail; Swiss AI's own Apertus models and "
                   "training checkpoints; and public open-weight models.", "caption"))
    story.append(figure("error_rate_by_model.png",
                        "Figure 7. Error rate of the ten most used models of each trace. Note the different scales: up to 100% "
                        "for Swiss AI, up to 1% for Copilot."))
    story.append(P(
        f"Most errors ({pct(groups['public open-weight models']['share_of_errors'], 0)}) come from the public models that carry most "
        f"of the traffic, because the large batch jobs use them. The in-house checkpoints fail far more often "
        f"({pct(groups['in-house models and checkpoints']['error_rate'], 0)}), as expected for models that are deployed for a short "
        "evaluation and then removed. The clearest evidence that Swiss AI's error rate comes from how models are run, not from the "
        f"models or the platform as such, is DeepSeek-R1-Distill-Llama-70B: {n(top['deepseek-ai/DeepSeek-R1-Distill-Llama-70B']['requests'])} "
        f"requests and an error rate of {pct(top['deepseek-ai/DeepSeek-R1-Distill-Llama-70B']['error_rate'], 2)}, far below Copilot. "
        f"In Copilot every large model stays between 0.3% and 1%."))

    # ---- 7. copilot ----
    story.append(P("7. What Copilot's errors look like", "h1"))
    story.append(P(
        f"Copilot's errors stick to sessions and users, not to models. Calls the user starts fail {pct(ini['user']['error_rate'])} of "
        f"the time and make {pct(ini['user']['share_of_errors'], 0)} of the errors, although they are only "
        f"{pct(ini['user']['requests'] / G['requests'], 0)} of the calls; calls the agent makes on its own fail "
        f"{pct(ini['agent']['error_rate'], 2)} of the time. The status <i>UserFault</i>, a request the service refused because of what "
        "the user sent, is counted as an error and probably explains part of this."))
    story.append(P(
        f"{pct(CP['sessions_with_error'])} of the {n(CP['sessions'])} sessions contain an error. After an error, the next call in the "
        f"same session fails again {pct(CP['next_call_status_after_error']['error'], 0)} of the time and succeeds "
        f"{pct(CP['next_call_status_after_error']['ok'], 0)} of the time; it comes a median of {CP['gap_to_next_call_after_error_s']:.0f} s "
        f"later and is in the same turn only {pct(CP['next_call_same_turn_after_error'], 0)} of the time. "
        f"{pct(1 - CP['errors_followed_by_call_in_session'], 0)} of the errors are the last call of their session, which suggests that "
        "the user gave up. Errors in Copilot are thus mostly about a particular request or session (a prompt that is too long, a "
        "problem in the user's environment, for example), while in Swiss AI they are about the state of a model."))

    # ---- 8. how much of the gap ----
    story.append(P("8. How much of the gap is explained", "h1"))
    story.append(P(
        "Figure 8 removes the requests that the previous sections single out, one group at a time, and applies the same filters to "
        "Copilot."))
    story.append(figure("error_rate_after_filters.png",
                        "Figure 8. Error rate after removing groups of requests. \"All three\": errors under 0.1 s, models that "
                        "always fail, and the ten days with most errors."))
    story.extend(bullets([
        f"<b>Without the errors under 0.1 s: {pct(fl['errors under 0.1 s']['error_rate'])}.</b> This is the most defensible "
        "comparison: it keeps only failures that happen after a request reaches a model, which is what most Copilot errors are. It is a "
        "different measure from the plain error rate, since only errors are removed.",
        f"<b>Outside the incident hours: {pct(I['error_rate_outside'])}</b>, keeping {pct(1 - I['share_of_requests'], 0)} of the requests.",
        f"<b>Without all three: {pct(fl['fast errors + always-failing models + 10 worst days']['error_rate'])}.</b> A lower bound "
        "only: removing the days chosen for their many errors is bound to lower the error rate.",
        "<b>Without the models that always fail, or the busiest minutes:</b> almost no change.",
        f"<b>Copilot</b> stays at {pct(gh['filters']['nothing removed']['error_rate'], 2)} under every filter: it has almost no fast "
        "errors, no dead models and no incidents.",
    ]))
    story.append(P(
        f"So incidents and rejections explain most of the gap, from {ratio:.0f}× to about "
        f"{fl['errors under 0.1 s']['error_rate'] / G['error_rate']:.0f}×, but even on a normal day Swiss AI fails several times as "
        "often as Copilot."))

    # ---- 9. caveats ----
    story.append(P("9. Limits of the comparison", "h1"))
    story.extend(bullets([
        "<b>Different definitions of failure.</b> Copilot separates cancellations (0.8% of calls) from errors and counts "
        "<i>UserFault</i> as an error. Swiss AI only knows success and error; a client that disconnects is probably an error there.",
        "<b>Different time spans.</b> Copilot covers one week, Swiss AI fifteen months. A week without an incident is plausible for "
        "any platform, and Copilot's week may have been a calm one.",
        "<b>Different populations.</b> Copilot is a sample of interactive sessions of real users. Swiss AI holds all traffic, including "
        "tests, development and benchmarks by researchers.",
        "<b>Different vantage points.</b> We do not know where each trace is recorded. If Copilot retries a failed call before it "
        "logs it, some failures never appear in its trace.",
        "<b>No error codes.</b> The causes in sections 2 to 7 are inferred from timing, volume and model, not read from the data.",
        "<b>Licence.</b> The Swiss AI trace may not be redistributed; this report only contains aggregate statistics.",
    ]))

    # ---- 10. conclusion ----
    story.append(P("10. Conclusion", "h1"))
    story.append(P(
        "Swiss AI fails more often than GitHub Copilot mainly because of how it is used and run, not because of the models it serves. "
        "It is a research platform: batch jobs send sudden bursts to models with little spare capacity and no rate limiting on the "
        "client side, models are deployed and removed often and can stay down for hours overnight, and researchers' scripts make "
        "mistakes. The platform protects itself by rejecting requests at once, which produces most of the errors. Copilot is a "
        "production service with steady, interactive demand from many users, capacity sized for that demand, and errors that "
        "come from individual requests and sessions."))
    story.append(P(
        "For anyone using these traces in a simulation: remove the failed requests without token counts first (they never used a "
        "GPU), and treat Swiss AI's failures as model-level outages that last hours, not as an independent per-request probability. "
        "Copilot's failures fit a per-request model much better."))

    # ---- appendix ----
    story.append(P("Appendix: how the numbers were made", "h1"))
    story.append(P(
        "All numbers come from the parsed traces <i>parsed_data/swissai/all.parquet</i> and "
        "<i>parsed_data/ghcp-2026/coding-agent.parquet</i>. <i>analysis_scripts/failure_comparison.py</i> computes them and draws "
        "the charts into <i>analysis_results/failure_comparison/</i> (with <i>numbers.json</i>); "
        "<i>analysis_scripts/failure_comparison_pdf.py</i> writes this report. Definitions:"))
    story.append(table([
        ["Term", "Meaning"],
        ["Error", "Status error: Swiss AI ERROR; Copilot Failure or UserFault. Cancelled calls are not errors."],
        ["Fast error", "An error with a latency under 0.1 s."],
        ["Hour, day", "UTC clock hours and days with at least one request. Error rates per hour or day need at least 100 requests."],
        ["Incident", "A run of consecutive hours, each with at least 100 requests and an error rate of at least 50%."],
        ["Model that always fails", "A model name whose requests all failed."],
        ["Relative load", "Requests to a model in an hour, divided by its mean requests per hour (idle hours included) in the "
                          "168 hours before. Models with at least 10,000 requests that do not always fail."],
        ["Busiest minutes", "Minutes with more requests than the 99th percentile of requests per minute."],
        ["Previous request", "For the clustering numbers: the previous request to the same model, ordered by arrival."],
    ], [0.22, 0.78]))
    doc = SimpleDocTemplate(str(PDF), pagesize=A4, leftMargin=2.2 * cm, rightMargin=2.2 * cm, topMargin=2 * cm, bottomMargin=2 * cm,
                            title="Why Swiss AI fails more often than GitHub Copilot", subject="Failed requests in two LLM inference traces",
                            creator="LLM Trace Archive")
    doc.build(story, onFirstPage=page, onLaterPages=page)
    print(f"  -> {PDF}")


if __name__ == "__main__":
    build()
