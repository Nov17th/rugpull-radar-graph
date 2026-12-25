"""Kibana dashboard of scripts/replay_demo.py: new tokens as they are scored, and the wallets of one of them.

The upper panel lists the tokens just created and those predicted to survive at their latest checkpoint. A click on
a token sets a dashboard filter, and the lower panel, the one of scripts/tv5_kibana_panel.py, then shows its wallets.
Without a filter it shows the token named on the command line of the replay.
"""
import json
import subprocess
from tempfile import NamedTemporaryFile

from scripts.tv5_kibana_panel import PALETTE, fld, mark, ndjson, panel_spec, saved_objects, sig, text

INDEX, DASHBOARD = "rugpull-demo-live", "rugpull-radar-live"
MAPPING = {"properties": {"mint": {"type": "keyword"}, "checkpoint": {"type": "integer"},
                          "followed": {"type": "boolean"}, "wallets": {"type": "object", "enabled": False}}}
ROWS, TOP, STEP = 8, 150, 28                # lines per list, y of the first line and line height (px)
LEFT, RIGHT = "22", "width * 0.47"          # x of the two lists
CHECKPOINT_X = {0: 0.66, 30: 0.74, 60: 0.82, 300: 0.90}
NAME = "datum._source.symbol + (datum._source.title === datum._source.symbol ? '' : '  ' + datum._source.title)"


def lines(data: str, x: str, width: str) -> list[dict]:
    """Stripes of a list, and on top of all its text an invisible one that takes the click."""
    place = {"data": data, "x": sig(x), "y": sig(f"{TOP - STEP / 2} + (datum.rank - 1) * {STEP}"), "width": sig(width),
             "height": STEP - 3}
    return [mark("rect", **place, cornerRadius=4, fill=sig("datum.rank % 2 ? '#f4f7fb' : '#ffffff'")),
            mark("rect", **place, name=f"pick_{data}", fill="transparent", cursor="pointer",
                 tooltip=fld("_source.mint"))]


def feed_spec() -> dict:
    y = sig(f"{TOP} + (datum.rank - 1) * {STEP}")
    verdict = f"datum._source.survives ? '{PALETTE['green']}' : '{PALETTE['red']}'"
    risk = "isValid(datum._source.risk_graph)"
    new, new_click = lines("new", LEFT, "width * 0.43")
    alive, alive_click = lines("alive", RIGHT, "width * 0.53 - 22")
    marks = [
        text("Rugpull Radar", 22, 29, size=26, weight=700),
        text("Every new token is scored after its first second, then at 30 s, 60 s and 5 min while it is still open.",
             22, 56, color="muted"),
        text("Just launched", sig(LEFT), 92, size=18, weight=700),
        text(sig("'Predicted to survive so far: ' + length(data('open')) + ' of ' + length(data('tokens')) + "
                 "' tokens'"), sig(RIGHT), 92, size=18, weight=700),
        *(text(label, sig(f"width * {x}"), 122, weight=700)
          for label, x in (("Token", 0.12), ("Risk ≤1 s", 0.26), ("Prediction", 0.34))),
        text("Created (UTC)", 28, 122, weight=700), text("Token", sig(f"{RIGHT} + 6"), 122, weight=700),
        *(text(label, sig(f"width * {x}"), 122, weight=700)
          for label, x in zip(("≤1 s", "30 s", "60 s", "5 min"), CHECKPOINT_X.values())),
        new,
        text(sig("substring(datum._source.created, 11)"), 28, y, data="new", color="muted"),
        text(sig(NAME), sig("width * 0.12"), y, data="new", weight=700, limit=sig("width * 0.13")),
        text(sig(f"{risk} ? format(datum._source.risk_graph, '.1%') : ''"), sig("width * 0.26"), y, data="new"),
        mark("text", data="new", x=sig("width * 0.34"), y=y, baseline="middle", fontSize=13, fontWeight=700,
             text=sig(f"{risk} ? (datum._source.survives ? 'survives' : 'does not survive') : "
                      "lower(datum._source.closed_reason)"), fill=sig(f"{risk} ? {verdict} : '{PALETTE['muted']}'")),
        new_click,
        alive,
        text(sig(NAME), sig(f"{RIGHT} + 6"), y, data="alive", weight=700, limit=sig("width * 0.17")),
        mark("text", data="alive_risks", y=y, baseline="middle", fontSize=13, fontWeight=700,
             x=sig(f"width * {json.dumps(CHECKPOINT_X)}[datum.past.checkpoint]"),
             text=sig("format(datum.past.risk, '.1%')"),
             fill=sig(f"datum.past.survives ? '{PALETTE['green']}' : '{PALETTE['red']}'")),
        alive_click,
        text("Risk = 1 − survival score of the main model. Red: above the threshold of its checkpoint, predicted not "
             "to survive 24 h. Green: predicted to survive.", 22, TOP + ROWS * STEP + 14, size=12, color="muted"),
        text("Click a token to see its wallets below. No warning does not mean that a token is worth buying.",
             22, TOP + ROWS * STEP + 34, size=12, color="muted"),
    ]

    def ranked(*sort: tuple[str, str]) -> list[dict]:
        fields, order = zip(*sort)
        return [{"type": "window", "ops": ["row_number"], "as": ["rank"],
                 "sort": {"field": list(fields), "order": list(order)}},
                {"type": "filter", "expr": f"datum.rank <= {ROWS}"}]

    return {
        "$schema": "https://vega.github.io/schema/vega/v5.json",
        "autosize": {"type": "fit-x", "contains": "padding"}, "padding": 0, "background": PALETTE["white"],
        "config": {"kibana": {"renderer": "svg"}, "text": {"font": "Inter, system-ui, sans-serif"}},
        "signals": [{"name": "picked", "value": None, "on": [{
            "events": "@pick_new:click, @pick_alive:click",
            "update": f"kibanaRemoveAllFilters() || kibanaAddFilter({{match_phrase: {{mint: datum._source.mint}}}}, "
                      f"'{INDEX}', datum._source.symbol)"}]}],
        "data": [
            {"name": "tokens", "format": {"property": "hits.hits"}, "url": {"index": INDEX, "body": {
                "size": 10_000, "query": {"match_all": {}}, "_source": {"excludes": ["wallets"]},
                "sort": [{"checkpoint": "desc"}], "collapse": {"field": "mint"}}}},     # latest checkpoint of each
            {"name": "new", "source": "tokens", "transform": ranked(
                ("_source.created", "descending"), ("_source.mint", "ascending"))},
            {"name": "open", "source": "tokens", "transform": [{"type": "filter", "expr": "datum._source.survives"}]},
            {"name": "alive", "source": "open", "transform": ranked(
                ("_source.checkpoint", "descending"), ("_source.risk_graph", "ascending"))},
            {"name": "alive_risks", "source": "alive", "transform": [
                {"type": "flatten", "fields": ["_source.risks"], "as": ["past"]}]}],
        "marks": marks,
    }


def wallet_spec() -> dict:
    """The panel of the precomputed cases, for one token of the replay: verdict instead of metadata and outcome."""
    spec = panel_spec(INDEX, "Token clicked above, or the one named in the command. Remove the filter to go back.")
    spec["data"][0]["url"] = {"%context%": True, "index": INDEX, "body": {
        "size": 4, "sort": [{"followed": "desc"}, {"checkpoint": "asc"}]}}
    spec["data"][0]["transform"] = [
        {"type": "window", "ops": ["first_value"], "fields": ["_source.mint"], "as": ["mint"]},
        {"type": "filter", "expr": "datum._source.mint === datum.mint"}]
    spec["data"].insert(1, {"name": "newest", "source": "cases", "transform": [
        {"type": "aggregate", "ops": ["max"], "fields": ["_source.checkpoint"], "as": ["checkpoint"]}]})
    time = next(s for s in spec["signals"] if s["name"] == "selectedTime")
    del time["value"]
    time["update"] = "data('newest')[0].checkpoint"
    labels = {"Rugpull Radar": "Wallets of one token", "Select token": "Token"}
    fields = {
        "risk_graph": "isValid(datum._source.risk_graph) ? 'Risk   ' + format(datum._source.risk_graph, '.1%') : "
                      "datum._source.closed_reason + ' · Not scored'",
        "risk_content": "isValid(datum._source.risk_graph) ? 'Predicted ' + (datum._source.survives ? '' : 'not ') + "
                        "'to survive 24 h' : ''",
        "outcome": "'Created ' + datum._source.created + ' UTC'",
        "metadata": "'Threshold at this checkpoint: ' + format(datum._source.risk_threshold, '.1%') + "
                    "' (above it, predicted not to survive)'",
        "signals": "''"}
    for item in spec["marks"]:
        shown = item["encode"]["update"].get("text", {})
        if shown.get("value") in labels:
            shown["value"] = labels[shown["value"]]
        for field, expression in fields.items():
            if f"_source.{field}" in str(shown):
                item["encode"]["update"]["text"] = sig(expression)
                if field == "risk_content":
                    item["encode"]["update"]["fill"] = sig(
                        f"datum._source.survives ? '{PALETTE['green']}' : '{PALETTE['red']}'")
                break
    return spec


def live_objects() -> list[dict]:
    """The index pattern (needed by the filter), the two panels and the dashboard, refreshed every second."""
    wallets, dashboard = saved_objects(INDEX, "Replay through Kafka, Spark and the main model")
    panels, grid = [], json.loads(dashboard["attributes"]["panelsJSON"])[0]
    layout, references = [], []
    for name, title, spec, y, height in (("feed", "New tokens", feed_spec(), 0, 16),
                                         ("wallets", "Wallets of one token", wallet_spec(), 16, 27)):
        state = json.loads(wallets["attributes"]["visState"]) | {"title": title}
        state["params"] = {"spec": json.dumps(spec, ensure_ascii=False)}
        panels.append({**wallets, "id": f"{DASHBOARD}-{name}", "attributes": {
            **wallets["attributes"], "title": title, "visState": json.dumps(state, ensure_ascii=False)}})
        layout.append({**grid, "panelIndex": name, "panelRefName": f"panel_{name}",
                       "gridData": {"x": 0, "y": y, "w": 48, "h": height, "i": name}})
        references.append({"name": f"panel_{name}", "type": "visualization", "id": f"{DASHBOARD}-{name}"})
    dashboard |= {"id": DASHBOARD, "references": references}
    dashboard["attributes"] |= {"title": "Rugpull Radar · live replay", "panelsJSON": json.dumps(layout),
                                "timeRestore": True, "timeFrom": "now-15m", "timeTo": "now",
                                "refreshInterval": {"pause": False, "value": 1000}}
    pattern = {"id": INDEX, "type": "index-pattern", "references": [], "attributes": {"title": INDEX}}
    return [pattern, *panels, dashboard]


def install(kibana: str) -> None:
    """Import the dashboard; Kibana needs about a minute after its container starts."""
    with NamedTemporaryFile("w", suffix=".ndjson", encoding="utf-8") as file:
        file.write(ndjson(live_objects()))
        file.flush()
        answer = subprocess.check_output([
            "curl", "-sS", "--fail-with-body", "--retry", "40", "--retry-delay", "3", "--retry-all-errors",
            "-H", "kbn-xsrf: demo", "-F", f"file=@{file.name}",
            f"{kibana.rstrip('/')}/api/saved_objects/_import?overwrite=true"], text=True)
    if not json.loads(answer).get("success"):
        raise RuntimeError(answer)
    print(f"{kibana.rstrip('/')}/app/dashboards#/view/{DASHBOARD}")
