"""Native Kibana dashboard, Vega panel, and Elasticsearch input for TV5 replay."""

import argparse
import json
import subprocess
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
INDEX = "rugpull-tv5-demo-validation-v1"
REPORT_INDEX = "rugpull-tv5-demo-report-cases-v1"
DASHBOARD = "rugpull-radar-tv5-replay"
PANEL = "rugpull-radar-tv5-wallets"
TITLE = "Rugpull Radar · TV5"
PALETTE = {
    "ink": "#15263e", "muted": "#455872", "accent": "#06489a", "blue": "#eaf3ff",
    "red": "#a92d28", "green": "#136557", "line": "#d9e2ed", "white": "#ffffff",
}


def val(value):
    return {"value": value}


def sig(expression):
    return {"signal": expression}


def fld(field):
    return {"field": field}


def mark(kind, *, data=None, name=None, **encoding):
    out = {"type": kind, "encode": {"update": {k: v if isinstance(v, dict) else val(v)
                                               for k, v in encoding.items()}}}
    if data:
        out["from"] = {"data": data}
    if name:
        out["name"] = name
    return out


def text(label, x, y, *, size=13, color="ink", weight=400, **kwargs):
    return mark("text", text=label, x=x, y=y, baseline="middle", fontSize=size, fontWeight=weight,
                fill=PALETTE[color], **kwargs)


def panel_spec(index, subtitle):
    marks = [
        text("Rugpull Radar", 22, 29, size=26, weight=700),
        text(subtitle, 22, 56, color="muted"),
        text("Select token", 22, 94, weight=700),
        mark("rect", data="tokens", name="chooseToken", x=sig("126 + datum._source.order * tokenWidth"),
             y=76, width=sig("tokenWidth - 8"), height=34, cornerRadius=6, cursor="pointer",
             fill=sig("datum._source.order === selectedToken ? '#06489a' : '#eaf3ff'")),
        mark("text", data="tokens", name="chooseTokenLabel", text=fld("_source.symbol"),
             x=sig("137 + datum._source.order * tokenWidth"), y=93, limit=sig("tokenWidth - 25"),
             baseline="middle", fontSize=13, fontWeight=700, cursor="pointer",
             fill=sig("datum._source.order === selectedToken ? '#ffffff' : '#06489a'")),
        text("Checkpoint", 22, 139, weight=700),
        mark("rect", data="checkpoints", name="chooseTime", x=sig("126 + datum.i * timeWidth"),
             y=123, width=sig("timeWidth - 8"), height=32, cornerRadius=6, cursor="pointer",
             fill=sig("datum.t === selectedTime ? '#06489a' : '#eaf3ff'")),
        mark("text", data="checkpoints", name="chooseTimeLabel", text=fld("label"),
             x=sig("137 + datum.i * timeWidth"), y=139, baseline="middle", fontSize=13, fontWeight=600,
             cursor="pointer", fill=sig("datum.t === selectedTime ? '#ffffff' : '#06489a'")),
        mark("rect", x=22, y=176, width=sig("width - 44"), height=160, cornerRadius=8,
             fill="#f4f7fb", stroke=PALETTE["line"]),
        text(fld("_source.title"), 36, 197, data="focus", size=18, weight=700),
        text(sig("datum._source.outcome ? 'Dev outcome · ' + datum._source.outcome : ''"),
             sig("max(315, width * 0.55)"), 197, data="focus", color="muted", limit=sig("width * 0.42")),
        text(fld("_source.mint"), 36, 221, data="focus", color="muted",
             limit=sig("width - 80")),
        text(sig("isValid(datum._source.risk_graph) ? 'GBT + graph   ' + format(datum._source.risk_graph, '.1%') : datum._source.closed_reason + ' · Not scored'"), 36, 253,
             data="focus", size=15, weight=700),
        text(sig("isValid(datum._source.risk_content) ? 'GBT + graph + metadata   ' + format(datum._source.risk_content, '.1%') : ''"),
             sig("max(205, width * 0.41)"), 253, data="focus", size=15, weight=700),
        text(sig("datum._source.metadata + '   ·   URI source ' + datum._source.host"),
             36, 286, data="focus", weight=600),
        text(fld("_source.signals"), 36, 311, data="focus", color="muted"),
        text("Wallets active at checkpoint", 22, 365, size=18, weight=700),
        text("Wallet", 28, 397, weight=700),
        text("Role", sig("width * 0.27"), 397, weight=700),
        text("TrustRank", sig("width * 0.52"), 397, weight=700),
        text("BadRank", sig("width * 0.66"), 397, weight=700),
        text("Δ risk", sig("width * 0.79"), 397, weight=700),
        mark("rule", x=22, x2=sig("width - 22"), y=412, stroke=PALETTE["line"]),
        mark("rect", data="wallets", name="walletLine", x=22, y=sig("416 + datum.slot * 34"),
             width=sig("width - 44"), height=31, cornerRadius=4,
             fill=sig("datum.row.position % 2 === 0 ? '#f4f7fb' : '#ffffff'"), cursor="pointer",
             tooltip=sig("datum.row.wallet")),
        mark("text", data="wallets", name="walletAddress", x=28, y=sig("432 + datum.slot * 34"),
             text=sig("substring(datum.row.wallet, 0, 7) + '…' + substring(datum.row.wallet, length(datum.row.wallet) - 5)"),
             font="monospace", fontSize=13, baseline="middle", fontWeight=700,
             fill=PALETTE["accent"], cursor="pointer", tooltip=sig("datum.row.wallet")),
        text(sig("datum.row.position === 0 ? datum.row.role : datum.row.role + ' (+' + datum.row.offset + 's)'"),
             sig("width * 0.27"), sig("432 + datum.slot * 34"), data="wallets",
             limit=sig("width * 0.24")),
        text(sig("format(datum.row.trust, '.3f')"), sig("width * 0.52"), sig("432 + datum.slot * 34"),
             data="wallets", color="green"),
        text(sig("format(datum.row.bad, '.3f')"), sig("width * 0.66"), sig("432 + datum.slot * 34"),
             data="wallets", color="red"),
        mark("text", data="wallets", x=sig("width * 0.79"), y=sig("432 + datum.slot * 34"),
             text=sig("!isValid(datum.row.delta_risk_pp) ? '—' : abs(datum.row.delta_risk_pp) < 0.005 ? '0.00 pp' : format(datum.row.delta_risk_pp, '+.2f') + ' pp'"),
             fill=sig("datum.row.delta_risk_pp >= 0.005 ? '#a92d28' : datum.row.delta_risk_pp <= -0.005 ? '#136557' : '#455872'"),
             fontSize=13, fontWeight=700, baseline="middle"),
        mark("rect", name="pagePrev", x=22, y=594, width=90, height=30, cornerRadius=5,
             fill=PALETTE["blue"], cursor="pointer"),
        text("‹ Prev", 35, 609, name="pagePrevLabel", color="accent", cursor="pointer", weight=700),
        mark("rect", name="pageNext", x=120, y=594, width=94, height=30, cornerRadius=5,
             fill=PALETTE["blue"], cursor="pointer"),
        text("Next ›", 137, 609, name="pageNextLabel", color="accent", cursor="pointer", weight=700),
        text(sig("'Page ' + (page + 1) + '/' + pageCount + ' · ' + length(data('walletsAll')) + ' wallets'"), 231, 609),
        text(sig("selectedWallet || 'Click a wallet to view its full address.'"),
             22, 643, color="accent", limit=sig("width - 44")),
        text("Δ risk = score with wallet minus score when removing wallet from graph features.",
             22, 667, size=12, color="muted", limit=sig("width - 44")),
        text("Risk is 1 − GBT survival score · pp = percentage points.",
             22, 688, size=12, color="muted", limit=sig("width - 44")),
    ]
    return {
        "$schema": "https://vega.github.io/schema/vega/v5.json",
        "autosize": {"type": "fit-x", "contains": "padding"},
        "padding": 0,
        "background": PALETTE["white"],
        "config": {"kibana": {"renderer": "svg"}, "text": {"font": "Inter, system-ui, sans-serif"}},
        "signals": [
            {"name": "tokenWidth", "update": "min(177, (width - 142) / max(1, length(data('tokens'))))"},
            {"name": "timeWidth", "update": "min(100, (width - 142) / 4)"},
            {"name": "selectedToken", "value": 0, "on": [
                {"events": "@chooseToken:click, @chooseTokenLabel:click", "update": "datum._source.order"}]},
            {"name": "selectedTime", "value": 30 if index == REPORT_INDEX else 300, "on": [
                {"events": "@chooseTime:click, @chooseTimeLabel:click", "update": "datum.t"}]},
            {"name": "pageCount", "update": "max(1, ceil(length(data('walletsAll')) / 5))"},
            {"name": "page", "value": 0, "on": [
                {"events": "@pagePrev:click, @pagePrevLabel:click", "update": "max(0, page - 1)"},
                {"events": "@pageNext:click, @pageNextLabel:click", "update": "min(pageCount - 1, page + 1)"},
                {"events": {"signal": "selectedToken"}, "update": "0"},
                {"events": {"signal": "selectedTime"}, "update": "0"}]},
            {"name": "selectedWallet", "value": "", "on": [
                {"events": "@walletLine:click, @walletAddress:click", "update": "datum.row.wallet"},
                {"events": {"signal": "selectedToken"}, "update": "''"},
                {"events": {"signal": "selectedTime"}, "update": "''"},
                {"events": {"signal": "page"}, "update": "''"}]},
        ],
        "data": [
            {"name": "cases", "url": {"index": index, "body": {"size": 100, "query": {"match_all": {}}}},
             "format": {"property": "hits.hits"}},
            {"name": "tokens", "source": "cases",
             "transform": [{"type": "filter", "expr": "datum._source.checkpoint === 0"}]},
            {"name": "checkpoints", "values": [
                {"i": i, "t": t, "label": label}
                for i, (t, label) in enumerate([(0, "≤1 s"), (30, "30 s"), (60, "60 s"), (300, "5 min")])]},
            {"name": "focus", "source": "cases", "transform": [
                {"type": "filter", "expr": "datum._source.order === selectedToken && datum._source.checkpoint === selectedTime"},
            ]},
            {"name": "walletsAll", "source": "focus", "transform": [
                {"type": "flatten", "fields": ["_source.wallets"], "as": ["row"]},
            ]},
            {"name": "wallets", "source": "walletsAll", "transform": [
                {"type": "filter", "expr": "floor(datum.row.position / 5) === page"},
                {"type": "formula", "as": "slot", "expr": "datum.row.position % 5"},
            ]},
        ],
        "marks": marks,
    }


def saved_objects(index, subtitle):
    state = {"title": "Wallet and metadata signals", "type": "vega", "aggs": [],
             "params": {"spec": json.dumps(panel_spec(index, subtitle), ensure_ascii=False)}}
    panel = {"id": PANEL, "type": "visualization", "references": [],
             "attributes": {"title": state["title"], "visState": json.dumps(state, ensure_ascii=False),
                            "uiStateJSON": "{}", "description": subtitle,
                            "kibanaSavedObjectMeta": {"searchSourceJSON": "{}"}}}
    panel_id = "tv5-replay"
    item = {"gridData": {"x": 0, "y": 0, "w": 48, "h": 27, "i": panel_id},
            "panelIndex": panel_id, "panelRefName": f"panel_{panel_id}", "type": "visualization",
            "version": "8.19.26", "embeddableConfig": {"hidePanelTitles": True}}
    dashboard = {"id": DASHBOARD, "type": "dashboard",
                 "references": [{"name": f"panel_{panel_id}", "type": "visualization", "id": PANEL}],
                 "attributes": {"title": TITLE, "description": subtitle,
                                "panelsJSON": json.dumps([item]),
                                "optionsJSON": '{"useMargins":true,"hidePanelTitles":true}',
                                "timeRestore": False, "kibanaSavedObjectMeta": {
                                    "searchSourceJSON": '{"query":{"language":"kuery","query":""},"filter":[]}'}}}
    return [panel, dashboard]


def ndjson(rows):
    return "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows)


def export(cases, directory, is_report=False):
    index = REPORT_INDEX if is_report else INDEX
    subtitle = ("Dev test case study · 25–27/08/2026 UTC" if is_report else
                "Validation replay · 22/08/2026 UTC")
    directory.mkdir(parents=True, exist_ok=True)
    bundle = directory / "tv5_kibana.ndjson"
    bulk_file = directory / "tv5_kibana_bulk.ndjson"
    bundle.write_text(ndjson(saved_objects(index, subtitle)), encoding="utf-8")
    bulk = []
    for row in cases:
        bulk.extend([{"index": {"_index": index, "_id": f"{row['mint']}-{row['checkpoint']}"}}, row])
    bulk_file.write_text(ndjson(bulk), encoding="utf-8")
    return bundle, bulk_file


def install(bundle, bulk_file, elastic, kibana):
    request = Request(elastic.rstrip("/") + "/_bulk?refresh=wait_for", data=bulk_file.read_bytes(),
                      headers={"Content-Type": "application/x-ndjson"}, method="POST")
    with urlopen(request, timeout=30) as response:
        indexed = json.load(response)
    if indexed.get("errors"):
        raise RuntimeError(json.dumps(indexed, ensure_ascii=False))
    imported = subprocess.check_output([
        "curl", "--fail-with-body", "--silent", "--show-error", "--max-time", "30",
        "-H", "kbn-xsrf: tv5-replay", "-F", f"file=@{bundle}",
        kibana.rstrip("/") + "/api/saved_objects/_import?overwrite=true",
    ], text=True)
    if not json.loads(imported).get("success"):
        raise RuntimeError(imported)
    print(f"Indexed {len(indexed['items'])} records")
    print(f"{kibana.rstrip('/')}/app/dashboards#/view/{DASHBOARD}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=ROOT / "experiments/tv5_kibana_cases.json")
    parser.add_argument("--out", type=Path, default=ROOT / "experiments")
    parser.add_argument("--install", action="store_true")
    parser.add_argument("--elastic", default="http://127.0.0.1:19200")
    parser.add_argument("--kibana", default="http://127.0.0.1:15601")
    args = parser.parse_args()
    payload = json.loads(args.cases.read_text(encoding="utf-8"))
    bundle, bulk_file = export(payload["cases"], args.out, payload.get("cohort") == "dev_test")
    if args.install:
        install(bundle, bulk_file, args.elastic, args.kibana)


if __name__ == "__main__":
    main()
