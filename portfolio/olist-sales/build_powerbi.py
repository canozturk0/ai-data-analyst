"""Generate the portable Power BI project from SQL exports."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCHEMA = "https://developer.microsoft.com/json-schemas/fabric/item/report/definition/"
PAGE = "811bcbc8d0244f99840a"
REPORT = ROOT / "Olist.Report"
MODEL = ROOT / "Olist.SemanticModel"


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def read(filename):
    with (ROOT / "data" / filename).open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def table(name, columns, rows, measures):
    m_types = {"string": "text", "int64": "Int64.Type", "double": "number"}
    schema = ", ".join(f'#"{col}" = {m_types[dtype]}' for col, dtype in columns)
    m_rows = [", ".join('"' + v.replace('"', '""') + '"' if isinstance(v, str) else str(v) for v in row)
              for row in rows]
    source = [f"#table(type table [{schema}], {{", *[
        "    {" + row + "}" + ("," if i < len(m_rows)-1 else "") for i, row in enumerate(m_rows)
    ], "})"]
    return {
        "name": name,
        "columns": [
            {"name": col, "dataType": dtype, "sourceColumn": col, "summarizeBy": "none"} for col, dtype in columns
        ],
        "partitions": [{"name": name, "mode": "import", "source": {"type": "m", "expression": source}}],
        "measures": [{"name": key, "expression": expression, "formatString": fmt}
                     for key, expression, fmt in measures],
    }


def field(entity, prop, kind):
    return {"field": {kind: {"Expression": {"SourceRef": {"Entity": entity}}, "Property": prop}},
            "queryRef": f"{entity}.{prop}", "nativeQueryRef": prop}


def literal(value):
    return {"expr": {"Literal": {"Value": value}}}


def visual(i, kind, title, box, bindings, sort=None):
    x, y, w, h = box
    name = f"{i:020x}"
    spec = {
        "visualType": kind,
        "query": {"queryState": {role: {"projections": values} for role, values in bindings.items()}},
        "visualContainerObjects": {"title": [{"properties": {
            "show": literal("true"), "text": literal("'" + title + "'"),
        }}]},
    }
    if sort:
        spec["query"]["sortDefinition"] = {
            "sort": [{"field": sort[0]["field"], "direction": sort[1]}], "isDefaultSort": True,
        }
    save(REPORT / f"definition/pages/{PAGE}/visuals/{name}/visual.json", {
        "$schema": SCHEMA + "visualContainer/2.1.0/schema.json", "name": name,
        "position": {"x": x, "y": y, "width": w, "height": h, "z": i, "tabOrder": i},
        "visual": spec,
    })


def build():
    monthly = read("monthly.csv")
    cats = read("category_mom.csv")
    currency = '"R$ " #,0.00'
    monthly_table = table("Monthly", [("Month", "string"), ("Cents", "int64"), ("Orders", "int64")],
                          [(r["month"], int(r["sales_cents"]), int(r["orders"])) for r in monthly],
                          [("Sales BRL", "DIVIDE(SUM(Monthly[Cents]), 100)", currency),
                           ("August sales BRL", 'CALCULATE([Sales BRL], Monthly[Month] = "2018-08")', currency),
                           ("July sales BRL", 'CALCULATE([Sales BRL], Monthly[Month] = "2018-07")', currency),
                           ("Sales MoM", "DIVIDE([August sales BRL] - [July sales BRL], [July sales BRL])", "0.00%"),
                           ("August orders", 'CALCULATE(SUM(Monthly[Orders]), Monthly[Month] = "2018-08")', "#,0"),
                           ("August average order BRL", "DIVIDE([August sales BRL], [August orders])", currency)])
    top_codes = {r["category"] for r in sorted(cats, key=lambda r: abs(int(r["delta_cents"])), reverse=True)[:8]}
    rows = [(r["category"].replace("_", " ").title(), int(r["july_cents"]), int(r["august_cents"])) for r in cats]
    columns = [("Category", "string"), ("July cents", "int64"), ("August cents", "int64")]
    def category_table(name, selected):
        return table(name, columns, selected, [
            ("July BRL", f"DIVIDE(SUM({name}[July cents]), 100)", currency),
            ("August BRL", f"DIVIDE(SUM({name}[August cents]), 100)", currency),
            ("Change BRL", f"DIVIDE(SUM({name}[August cents]) - SUM({name}[July cents]), 100)", currency),
        ])
    save(MODEL / "definition.pbism", {"version": "4.0", "settings": {}})
    save(MODEL / "model.bim", {"name": "Olist Sales", "compatibilityLevel": 1601, "model": {
        "culture": "en-US", "defaultPowerBIDataSourceVersion": "powerBI_V3",
        "sourceQueryCulture": "en-US", "tables": [
            monthly_table, category_table("Categories", rows),
            category_table("Movers", [r for r, raw in zip(rows, cats, strict=True) if raw["category"] in top_codes]),
        ],
    }})
    save(ROOT / "Olist.pbip", {"version": "1.0", "artifacts": [{"report": {"path": "Olist.Report"}}],
                               "settings": {"enableAutoRecovery": True}})
    save(REPORT / "definition.pbir", {"version": "4.0", "datasetReference": {"byPath": {
        "path": "../Olist.SemanticModel",
    }}})
    save(REPORT / "definition/version.json", {"$schema": SCHEMA + "versionMetadata/1.0.0/schema.json",
                                             "version": "2.0.0"})
    save(REPORT / "definition/report.json", {"$schema": SCHEMA + "report/2.0.0/schema.json",
                                              "themeCollection": {}})
    save(REPORT / "definition/pages/pages.json", {"$schema": SCHEMA + "pagesMetadata/1.0.0/schema.json",
                                                   "pageOrder": [PAGE], "activePageName": PAGE})
    save(REPORT / f"definition/pages/{PAGE}/page.json", {"$schema": SCHEMA + "page/2.0.0/schema.json",
         "name": PAGE, "displayName": "Olist | August 2018 sales review", "displayOption": "FitToPage",
         "width": 1280, "height": 810})
    for i, (metric, title) in enumerate((
        ("August sales BRL", "August 2018 | Delivered merchandise"),
        ("Sales MoM", "Sales change vs. July"),
        ("August orders", "August delivered orders"),
        ("August average order BRL", "August average order value"),
    ), 1):
        visual(i, "card", title, (20+(i-1)*315, 20, 295, 110),
               {"Values": [field("Monthly", metric, "Measure")]})
    month = field("Monthly", "Month", "Column")
    visual(5, "lineChart", "Monthly delivered merchandise sales | BRL", (20, 150, 610, 285),
           {"Category": [month], "Y": [field("Monthly", "Sales BRL", "Measure")]}, (month, "Ascending"))
    change = field("Movers", "Change BRL", "Measure")
    visual(6, "barChart", "Largest category movements | August vs. July", (650, 150, 610, 440),
           {"Category": [field("Movers", "Category", "Column")], "Y": [change]}, (change, "Ascending"))
    delta = field("Categories", "Change BRL", "Measure")
    visual(7, "tableEx", "All categories | July vs. August 2018 | BRL", (20, 455, 610, 335), {
        "Values": [field("Categories", "Category", "Column"), field("Categories", "July BRL", "Measure"),
                   field("Categories", "August BRL", "Measure"), delta],
    }, (delta, "Ascending"))


if __name__ == "__main__":
    build()
