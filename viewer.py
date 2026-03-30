from pathlib import Path
from io import StringIO
import html
import re
import pandas as pd
from pathlib import Path
from html.parser import HTMLParser
import json

SECTION_NAMES = {
    "bus__trip_pls__map",
    "bus__trip_pls__map_order",
    "bus__trip_pls__map_detail",
}
# Сравнение gid

def prepare_map(map_df: pd.DataFrame) -> pd.DataFrame:
    map_df = map_df.copy()
    map_df["num"] = map_df["num"].astype(int)
    map_df["p1"] = map_df["p1"].astype(int)
    map_df["p2"] = map_df["p2"].astype(int)
    map_df["gid"] = map_df["gid"].fillna(0).astype(int)
    map_df["type_of"] = map_df["type_of"].fillna("").astype(str)
    return map_df

def group_detail_orders(detail_df: pd.DataFrame, route: list[int]) -> dict[tuple[int, int], dict]:
    route_index = build_route_index(route)

    detail_orders = {}

    rows = detail_df[detail_df["type_of"] == "order"].copy()

    for (seat, gid), grp in rows.groupby(["num", "gid"], dropna=False):
        seat = int(seat)
        gid = int(gid)

        segments = []
        for _, row in grp.iterrows():
            p1 = int(row["p1"])
            p2 = int(row["p2"])
            if p1 not in route_index or p2 not in route_index:
                continue
            segments.append({
                "p1": p1,
                "p2": p2,
                "start_idx": route_index[p1],
                "end_idx": route_index[p2],
            })

        segments.sort(key=lambda x: x["start_idx"])

        contiguous = True
        for i in range(1, len(segments)):
            if segments[i - 1]["end_idx"] != segments[i]["start_idx"]:
                contiguous = False
                break

        detail_orders[(seat, gid)] = {
            "seat": seat,
            "gid": gid,
            "segments": segments,
            "segment_count": len(segments),
            "start_idx": segments[0]["start_idx"] if segments else None,
            "end_idx": segments[-1]["end_idx"] if segments else None,
            "start_p1": segments[0]["p1"] if segments else None,
            "end_p2": segments[-1]["p2"] if segments else None,
            "contiguous": contiguous,
        }

    return detail_orders

def group_map_order_orders(map_order_df: pd.DataFrame, route: list[int]) -> dict[tuple[int, int], dict]:
    route_index = build_route_index(route)

    order_groups = {}

    for (seat, gid), grp in map_order_df.groupby(["num", "gid"], dropna=False):
        seat = int(seat)
        gid = int(gid)

        ranges = []
        order_ids = set()
        ticket_ids = set()

        for _, row in grp.iterrows():
            p1 = int(row["p1"])
            p2 = int(row["p2"])

            if p1 not in route_index or p2 not in route_index:
                continue

            ranges.append({
                "p1": p1,
                "p2": p2,
                "start_idx": route_index[p1],
                "end_idx": route_index[p2],
            })

            order_ids.add(int(row["order_id"]))
            if "ticket_id" in row:
                ticket_ids.add(int(row["ticket_id"]))

        ranges.sort(key=lambda x: x["start_idx"])

        contiguous = True
        for i in range(1, len(ranges)):
            if ranges[i - 1]["end_idx"] != ranges[i]["start_idx"]:
                contiguous = False
                break

        order_groups[(seat, gid)] = {
            "seat": seat,
            "gid": gid,
            "ranges": ranges,
            "range_count": len(ranges),
            "start_idx": ranges[0]["start_idx"] if ranges else None,
            "end_idx": ranges[-1]["end_idx"] if ranges else None,
            "start_p1": ranges[0]["p1"] if ranges else None,
            "end_p2": ranges[-1]["p2"] if ranges else None,
            "contiguous": contiguous,
            "order_ids": sorted(order_ids),
            "ticket_ids": sorted(ticket_ids),
        }

    return order_groups

def group_map_gids(map_df: pd.DataFrame) -> dict[int, set[int]]:
    result = {}

    rows = map_df[map_df["type_of"] == "order"].copy()

    for seat, grp in rows.groupby("num", dropna=False):
        seat = int(seat)
        gids = set(int(x) for x in grp["gid"].tolist())
        result[seat] = gids

    return result

def audit_order_groups_consistency(
    map_df: pd.DataFrame | None,
    detail_df: pd.DataFrame,
    map_order_df: pd.DataFrame,
    route: list[int],
) -> list[dict]:
    alerts: list[dict] = []

    map_gids_by_seat = group_map_gids(map_df) if map_df is not None else {}
    detail_groups = group_detail_orders(detail_df, route)
    order_groups = group_map_order_orders(map_order_df, route)

    all_seats = sorted(
        set(map_gids_by_seat.keys())
        | {seat for seat, _ in detail_groups.keys()}
        | {seat for seat, _ in order_groups.keys()}
    )

    for seat in all_seats:
        map_gids = map_gids_by_seat.get(seat, set())
        detail_gids = {gid for s, gid in detail_groups.keys() if s == seat}
        order_gids = {gid for s, gid in order_groups.keys() if s == seat}

        # 1. GID mismatch by seat
        if map_df is not None:
            if map_gids != detail_gids or map_gids != order_gids:
                alerts.append({
                    "level": "warn",
                    "type": "seat_gid_sets_mismatch",
                    "seat": seat,
                    "gid": None,
                    "message": (
                        f"seat {seat}: map gids={sorted(map_gids)}, "
                        f"detail gids={sorted(detail_gids)}, "
                        f"map_order gids={sorted(order_gids)}"
                    )
                })
        else:
            if detail_gids != order_gids:
                alerts.append({
                    "level": "warn",
                    "type": "detail_vs_order_gid_sets_mismatch",
                    "seat": seat,
                    "gid": None,
                    "message": (
                        f"seat {seat}: detail gids={sorted(detail_gids)}, "
                        f"map_order gids={sorted(order_gids)}"
                    )
                })

        # 2. detail group exists, but no map_order group
        for gid in sorted(detail_gids - order_gids):
            grp = detail_groups[(seat, gid)]
            alerts.append({
                "level": "error",
                "type": "detail_group_missing_in_map_order",
                "seat": seat,
                "gid": gid,
                "message": (
                    f"seat {seat} gid {gid}: есть группа в detail "
                    f"({grp['start_p1']}→{grp['end_p2']}, segments={grp['segment_count']}), "
                    f"но отсутствует в map_order"
                )
            })

        # 3. map_order group exists, but no detail group
        for gid in sorted(order_gids - detail_gids):
            grp = order_groups[(seat, gid)]
            alerts.append({
                "level": "error",
                "type": "map_order_group_missing_in_detail",
                "seat": seat,
                "gid": gid,
                "message": (
                    f"seat {seat} gid {gid}: есть группа в map_order "
                    f"({grp['start_p1']}→{grp['end_p2']}, ranges={grp['range_count']}), "
                    f"но отсутствует в detail"
                )
            })

        # 4. compare same seat+gid between detail and map_order
        common_gids = sorted(detail_gids & order_gids)
        for gid in common_gids:
            d = detail_groups[(seat, gid)]
            o = order_groups[(seat, gid)]

            if d["start_p1"] != o["start_p1"] or d["end_p2"] != o["end_p2"]:
                alerts.append({
                    "level": "warn",
                    "type": "group_range_mismatch",
                    "seat": seat,
                    "gid": gid,
                    "message": (
                        f"seat {seat} gid {gid}: detail range "
                        f"{d['start_p1']}→{d['end_p2']} != map_order range "
                        f"{o['start_p1']}→{o['end_p2']}"
                    )
                })

            if not d["contiguous"]:
                alerts.append({
                    "level": "warn",
                    "type": "detail_group_not_contiguous",
                    "seat": seat,
                    "gid": gid,
                    "message": (
                        f"seat {seat} gid {gid}: group in detail is not contiguous"
                    )
                })

            if not o["contiguous"]:
                alerts.append({
                    "level": "warn",
                    "type": "map_order_group_not_contiguous",
                    "seat": seat,
                    "gid": gid,
                    "message": (
                        f"seat {seat} gid {gid}: group in map_order is not contiguous"
                    )
                })

            if len(o["order_ids"]) > 1:
                alerts.append({
                    "level": "error",
                    "type": "same_gid_multiple_orders",
                    "seat": seat,
                    "gid": gid,
                    "message": (
                        f"seat {seat} gid {gid}: несколько order_id в map_order: {o['order_ids']}"
                    )
                })

    return alerts

def print_gid_audit(alerts: list[dict], label: str = "") -> None:
    prefix = f"[GID AUDIT {label}]" if label else "[GID AUDIT]"

    if not alerts:
        print(f"{prefix} inconsistencies not found")
        return

    print(f"{prefix} found {len(alerts)} alerts")
    for alert in alerts:
        print(f"[{alert['level'].upper()}] {alert['message']}")
# конец сравнения

# Генерация CSV
def export_audit_alerts_to_csv(alerts: list[dict], output_path: str) -> None:
    if not alerts:
        df = pd.DataFrame(columns=["level", "type", "seat", "gid", "message"])
    else:
        df = pd.DataFrame(alerts)

    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"Audit CSV saved: {output_path}")

def export_audit_context_to_csv(
    alerts: list[dict],
    map_df: pd.DataFrame | None,
    detail_df: pd.DataFrame,
    map_order_df: pd.DataFrame,
    output_path: str,
) -> None:
    rows = []

    for idx, alert in enumerate(alerts, start=1):
        seat = alert["seat"]
        gid = alert.get("gid")

        # map
        seat_map_rows = pd.DataFrame()
        if map_df is not None:
            seat_map_rows = map_df[map_df["num"] == seat].copy()

        # detail
        seat_detail_rows = detail_df[detail_df["num"] == seat].copy()

        # map_order
        seat_order_rows = map_order_df[map_order_df["num"] == seat].copy()

        def df_to_lines(df: pd.DataFrame, table_name: str) -> list[dict]:
            if df.empty:
                return [{
                    "alert_index": idx,
                    "alert_level": alert["level"],
                    "alert_type": alert["type"],
                    "seat": seat,
                    "gid": gid,
                    "message": alert["message"],
                    "table_name": table_name,
                    "table_row_index": "",
                    "table_row_json": "",
                }]

            result = []
            for row_idx, (_, row) in enumerate(df.iterrows(), start=1):
                result.append({
                    "alert_index": idx,
                    "alert_level": alert["level"],
                    "alert_type": alert["type"],
                    "seat": seat,
                    "gid": gid,
                    "message": alert["message"],
                    "table_name": table_name,
                    "table_row_index": row_idx,
                    "table_row_json": row.to_json(force_ascii=False),
                })
            return result

        rows.extend(df_to_lines(seat_map_rows, "bus__trip_pls__map"))
        rows.extend(df_to_lines(seat_detail_rows, "bus__trip_pls__map_detail"))
        rows.extend(df_to_lines(seat_order_rows, "bus__trip_pls__map_order"))

    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"Audit context CSV saved: {output_path}")

# helper alert
def build_seat_alert_map(alerts: list[dict]) -> dict[int, list[dict]]:
    seat_alerts: dict[int, list[dict]] = {}
    for alert in alerts:
        seat = int(alert["seat"])
        seat_alerts.setdefault(seat, []).append(alert)
    return seat_alerts

class BusLayoutParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.sections = {
            "LeftBusSection": [],
            "CenterBusSection": [],
            "RightBusSection": [],
        }
        self.current_section = None
        self.in_float = False
        self.current_items = []
        self.capture_span = False

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        cls = attrs.get("class", "")

        if tag == "div" and cls in self.sections:
            self.current_section = cls
            return

        if tag == "div" and cls == "floatContainer":
            self.in_float = True
            self.current_items = []
            return

        if self.in_float and tag == "a":
            a_cls = attrs.get("class", "")
            if "free" in a_cls:
                self.current_items.append({"kind": "seat", "seat": None})
            elif "employedMini" in a_cls:
                self.current_items.append({"kind": "empty"})
            return

        if self.in_float and tag == "img":
            src = attrs.get("src", "")
            filename = Path(src).name.lower()

            label = "IMG"
            if "rul" in filename:
                label = "DRIVER"
            elif "tualet" in filename:
                label = "WC"
            elif "vhod" in filename:
                label = "EXIT"

            self.current_items.append({"kind": "icon", "label": label})
            return

        if self.in_float and tag == "span":
            cls = attrs.get("class", "")
            if "mapPlsDirect" in cls or "mapPlsReverse" in cls:
                self.capture_span = True

    def handle_endtag(self, tag):
        if tag == "span":
            self.capture_span = False

        if tag == "div" and self.in_float:
            if self.current_section:
                self.sections[self.current_section].append({
                    "items": self.current_items[:]
                })
            self.current_items = []
            self.in_float = False

    def handle_data(self, data):
        if self.capture_span:
            text = data.strip()
            if text.isdigit():
                for item in reversed(self.current_items):
                    if item["kind"] == "seat" and item["seat"] is None:
                        item["seat"] = int(text)
                        break


def parse_bus_layout(bus_html: str) -> dict:
    parser = BusLayoutParser()
    parser.feed(bus_html)

    left_rows = parser.sections.get("LeftBusSection", [])
    right_rows = parser.sections.get("RightBusSection", [])
    center_rows = parser.sections.get("CenterBusSection", [])

    def only_seat_rows(rows):
        result = []
        for row in rows:
            items = row["items"]
            seats = [x for x in items if x.get("kind") == "seat" and x.get("seat") is not None]
            if seats:
                result.append(seats)
        return result

    def only_icons(rows):
        result = []
        for idx, row in enumerate(rows):
            items = row["items"]
            icons = [x for x in items if x.get("kind") == "icon"]
            empties = [x for x in items if x.get("kind") == "empty"]
            if icons or empties:
                result.append({
                    "source_index": idx,
                    "icons": icons,
                    "empties": empties,
                })
        return result

    return {
        "left_seat_rows": only_seat_rows(left_rows),
        "right_seat_rows": only_seat_rows(right_rows),
        "center_rows": center_rows,
        "left_meta": only_icons(left_rows),
        "right_meta": only_icons(right_rows),
    }

def render_bus_layout(
    layout: dict,
    seat_orders: dict[int, list[dict]] | None = None,
    keep_original_order: bool = False,
) -> str:

    left = layout["LeftBusSection"]
    center = layout["CenterBusSection"]
    right = layout["RightBusSection"]

    all_rows = []
    for section in (left, center, right):
        all_rows.extend([r["norm_row"] for r in section["seat_rows"]])

    min_row = min(all_rows) if all_rows else 0
    max_row = max(all_rows) if all_rows else 0

    left_map = {r["norm_row"]: r["items"] for r in left["seat_rows"]}
    center_map = {r["norm_row"]: r["items"] for r in center["seat_rows"]}
    right_map = {r["norm_row"]: r["items"] for r in right["seat_rows"]}

    html_parts = []
    html_parts.append("<div class='bus-schematic-wrapper'>")
    html_parts.append("<div class='bus-schematic-grid'>")

    for row in range(min_row, max_row + 1):
        html_parts.append("<div class='bus-row'>")

        html_parts.append("<div class='bus-col left'>")
        left_items = reorder_row_items_for_aisle(
            left_map.get(row, []),
            "left",
            keep_original_order=keep_original_order,
        )
        for item in left_items:
            html_parts.append(render_bus_item(item, seat_orders))
        html_parts.append("</div>")

        html_parts.append("<div class='bus-col center'>")
        for item in center_map.get(row, []):
            html_parts.append(render_bus_item(item, seat_orders))
        html_parts.append("</div>")

        html_parts.append("<div class='bus-col right'>")
        right_items = reorder_row_items_for_aisle(
            right_map.get(row, []),
            "right",
            keep_original_order=keep_original_order,
        )
        for item in right_items:
            html_parts.append(render_bus_item(item, seat_orders))
        html_parts.append("</div>")

        html_parts.append("</div>")

    html_parts.append("</div>")

    # overlays
    html_parts.append("<div class='bus-overlays'>")
    for section_name, section in layout.items():
        col_class = (
            "left" if section_name == "LeftBusSection"
            else "center" if section_name == "CenterBusSection"
            else "right"
        )

        for overlay in section["overlays"]:
            row = overlay["norm_row"]
            top = (row - min_row) * 46

            html_parts.append(f"<div class='bus-overlay {col_class}' style='top:{top}px'>")
            for item in overlay["items"]:
                html_parts.append(render_bus_overlay_item(item))
            html_parts.append("</div>")

    html_parts.append("</div>")
    html_parts.append("</div>")
    return "".join(html_parts)


def render_bus_seat(item: dict) -> str:
    seat = item.get("seat")
    return f"<div class='bus-seat' data-seat='{seat}'>{seat}</div>"



def render_bus_item(item: dict, seat_orders: dict[int, list[dict]] | None = None) -> str:
    if item["kind"] != "seat":
        return ""

    seat = item["seat"]
    orders = seat_orders.get(seat, []) if seat_orders else []

    order_ids = [x["order_id"] for x in orders]
    ticket_ids = [x["ticket_id"] for x in orders]

    title_lines = [f"Seat: {seat}"]
    for x in orders:
        extra = f" / {x['transfer_label']}" if x.get("transfer_label") else ""
        title_lines.append(
            f"order {x['order_id']} / ticket {x['ticket_id']} / {x['seat_choice_type']}{extra}"
        )

    title = html.escape("\n".join(title_lines))

    return (
        f"<div class='bus-seat interactive-seat' "
        f"data-seat='{seat}' "
        f"data-orders='{html.escape(json.dumps(order_ids))}' "
        f"data-tickets='{html.escape(json.dumps(ticket_ids))}' "
        f"title='{title}'>"
        f"{seat}"
        f"</div>"
    )

def reorder_row_items_for_aisle(
    items: list[dict],
    side: str,
    keep_original_order: bool = False,
) -> list[dict]:
    if keep_original_order:
        return items

    seats = [x for x in items if x.get("kind") == "seat" and x.get("seat") is not None]
    other = [x for x in items if x.get("kind") != "seat"]

    if not seats:
        return items

    seats = sorted(seats, key=lambda x: x["seat"])

    if side == "left":
        # слева проход справа, значит ближе к проходу должен быть последний элемент
        # хотим: нечётный, потом чётный -> [1,2], [5,6], ...
        pass
    elif side == "right":
        # справа проход слева, значит ближе к проходу должен быть первый элемент
        # хотим: чётный, потом нечётный -> [4,3], [8,7], ...
        reordered = []
        for i in range(0, len(seats), 2):
            pair = seats[i:i+2]
            if len(pair) == 2:
                reordered.extend([pair[1], pair[0]])
            else:
                reordered.extend(pair)
        seats = reordered

    return seats + other

def render_bus_overlay_item(item: dict) -> str:
    if item["kind"] == "icon":
        label = html.escape(item["label"])
        return f"<div class='bus-icon'>{label}</div>"

    if item["kind"] == "empty":
        return "<div class='bus-empty'></div>"

    return ""


def load_bus_layout_html(path: str) -> str:
    p = Path(path)
    if not p.exists():
        return "<div class='bus-layout-missing'>bus.txt not found</div>"
    return p.read_text(encoding="utf-8")

def split_bus_containers(bus_html: str) -> list[dict]:
    pattern = re.compile(
        r'(<section\s+class="busContainer">.*?</section>)',
        flags=re.DOTALL | re.IGNORECASE
    )
    blocks = pattern.findall(bus_html)

    # fallback для старых/простых схем:
    if not blocks:
        return [{
            "label": "Автобус",
            "html": bus_html,
        }]

    result = []

    for i, block in enumerate(blocks, start=1):
        m = re.search(
            r'<span[^>]*class="[^"]*uppercase[^"]*"[^>]*>\s*([^<]+?)\s*</span>',
            block,
            flags=re.DOTALL | re.IGNORECASE
        )
        label = m.group(1).strip() if m else f"Этаж {i}"

        result.append({
            "label": label,
            "html": block,
        })

    return result

def parse_bus_layout_floors(bus_html: str) -> list[dict]:
    floors = split_bus_containers(bus_html)

    parsed = []
    for floor in floors:
        parsed.append({
            "label": floor["label"],
            "layout": normalize_bus_sections(floor["html"]),
        })

    return parsed

def normalize_bus_sections(bus_html: str) -> dict:
    parser = BusLayoutParser()
    parser.feed(bus_html)

    result = {}

    for section_name, rows in parser.sections.items():
        first_seat_idx = None

        for idx, row in enumerate(rows):
            has_seat = any(
                item["kind"] == "seat" and item.get("seat") is not None
                for item in row["items"]
            )
            if has_seat:
                first_seat_idx = idx
                break

        if first_seat_idx is None:
            first_seat_idx = 0

        normalized_rows = []
        overlays = []

        for idx, row in enumerate(rows):
            seats = [x for x in row["items"] if x["kind"] == "seat" and x.get("seat") is not None]
            icons = [x for x in row["items"] if x["kind"] == "icon"]
            empties = [x for x in row["items"] if x["kind"] == "empty"]

            norm_row = idx - first_seat_idx

            if seats:
                normalized_rows.append({
                    "norm_row": norm_row,
                    "items": seats,
                })

            if icons or empties:
                overlays.append({
                    "norm_row": norm_row,
                    "items": icons + empties,
                })

        result[section_name] = {
            "seat_rows": normalized_rows,
            "overlays": overlays,
        }

    return result

def normalize_bus_layout_html(bus_html: str, base_dir: Path) -> str:
    def replace_src(match):
        original_src = match.group(1)

        filename = Path(original_src).name
        local_file = base_dir / filename

        if local_file.exists():
            return f'src="{filename}"'

        print(f"[MISS IMG] {filename}")
        return f'src="{original_src}"'

    return re.sub(r'src="([^"]+)"', replace_src, bus_html)

def parse_multisection_csv(path: str) -> dict[str, pd.DataFrame]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()

    sections = {}
    current_name = None
    current_lines = []

    def flush():
        nonlocal current_name, current_lines
        if current_name and current_lines:
            raw_csv = "\n".join(current_lines).strip()
            if raw_csv:
                sections[current_name] = pd.read_csv(StringIO(raw_csv), sep=";")
        current_name = None
        current_lines = []

    for line in lines:
        line = line.strip()
        if not line:
            continue

        if line in SECTION_NAMES:
            flush()
            current_name = line
            continue

        if current_name:
            current_lines.append(line)

    flush()
    return sections

def debug_order_candidates_for_segment(seat, seg_p1, seg_p2, order_ranges, route):
    route_index = build_route_index(route)
    seg_start = route_index.get(seg_p1)
    seg_end = route_index.get(seg_p2)

    if seg_start is None or seg_end is None:
        return []

    result = []
    for item in order_ranges:
        if item["seat"] != seat:
            continue

        covers = item["start_idx"] <= seg_start and item["end_idx"] >= seg_end
        if covers:
            result.append(item)

    return result

def prepare_detail(detail: pd.DataFrame) -> pd.DataFrame:
    detail = detail.copy()
    detail["num"] = detail["num"].astype(int)
    detail["p1"] = detail["p1"].astype(int)
    detail["p2"] = detail["p2"].astype(int)
    detail["gid"] = detail["gid"].fillna(0).astype(int)
    detail["type_of"] = detail["type_of"].astype(str)
    return detail


import re

def prepare_map_order(map_order: pd.DataFrame) -> pd.DataFrame:
    map_order = map_order.copy()
    map_order["num"] = map_order["num"].astype(int)
    map_order["p1"] = map_order["p1"].astype(int)
    map_order["p2"] = map_order["p2"].astype(int)
    map_order["gid"] = map_order["gid"].fillna(0).astype(int)
    map_order["order_id"] = map_order["order_id"].fillna(0).astype(int)

    map_order["sale_type"] = map_order["sale_type"].fillna("").astype(str)
    map_order["order_type"] = map_order["order_type"].fillna("").astype(str)
    map_order["tm"] = map_order["tm"].fillna("").astype(str)
    map_order["before_detail"] = map_order["before_detail"].fillna("").astype(str)
    map_order["ticket_info"] = map_order["ticket_info"].fillna("").astype(str)

    def parse_ticket_info(s: str) -> tuple[int, str, str]:
        s = (s or "").strip()
        if not s:
            return 0, "", ""

        nums = re.findall(r"\d+", s)
        ticket_id = int(nums[1]) if len(nums) >= 2 else 0

        m = re.search(r"\(([^)]+)\)", s)
        seat_choice_type = m.group(1).strip() if m else ""

        m2 = re.search(r"\b(п\d+)\b", s, flags=re.IGNORECASE)
        transfer_label = m2.group(1) if m2 else ""

        return ticket_id, seat_choice_type, transfer_label

    parsed = map_order["ticket_info"].apply(parse_ticket_info)
    map_order["ticket_id"] = parsed.apply(lambda x: x[0]).astype(int)
    map_order["seat_choice_type"] = parsed.apply(lambda x: x[1]).astype(str)
    map_order["transfer_label"] = parsed.apply(lambda x: x[2]).astype(str)

    return map_order


def parse_tetris_log(path: str) -> dict:
    text = Path(path).read_text(encoding="utf-8")

    route_id = None
    trip_id = None
    places_order = []

    m = re.search(r"route:(\d+)", text)
    if m:
        route_id = int(m.group(1))

    m = re.search(r"trip:(\d+)", text)
    if m:
        trip_id = int(m.group(1))

    m = re.search(r"places:\[([^\]]*)\]", text)
    if m:
        raw_places = m.group(1).strip()
        if raw_places:
            places_order = [int(x.strip()) for x in raw_places.split(",") if x.strip()]

    moves_by_after_seat = {}
    moves_by_ticket = {}
    moved_seats = set()
    moved_ticket_ids = set()
    move_sequence = []

    move_index = 1

    for line in text.splitlines():
        line = line.strip()
        if not line or ">" not in line:
            continue

        parts = line.split()
        if len(parts) != 4:
            continue

        if not (parts[0].isdigit() and parts[1].isdigit() and parts[3].isdigit()):
            continue

        ticket_id = int(parts[0])
        seat_before = int(parts[1])
        seat_after = int(parts[3])

        item = {
            "move_index": move_index,
            "ticket_id": ticket_id,
            "seat_before": seat_before,
            "seat_after": seat_after,
            "moved": seat_before != seat_after,
        }

        move_sequence.append(item)
        moves_by_after_seat.setdefault(seat_after, []).append(item)
        moves_by_ticket[ticket_id] = item

        if seat_before != seat_after:
            moved_seats.add(seat_after)
            moved_ticket_ids.add(ticket_id)

        move_index += 1

    return {
        "route_id": route_id,
        "trip_id": trip_id,
        "places_order": places_order,
        "moves_by_after_seat": moves_by_after_seat,
        "moves_by_ticket": moves_by_ticket,
        "moved_seats": moved_seats,
        "moved_ticket_ids": moved_ticket_ids,
        "move_sequence": move_sequence,
    }


def build_route(detail: pd.DataFrame) -> list[int]:
    pairs = detail[["p1", "p2"]].drop_duplicates()

    next_map = {}
    prev_map = {}

    for _, row in pairs.iterrows():
        p1 = int(row["p1"])
        p2 = int(row["p2"])
        next_map[p1] = p2
        prev_map[p2] = p1

    starts = [p for p in next_map.keys() if p not in prev_map]
    if len(starts) != 1:
        raise ValueError(f"Не удалось однозначно определить старт маршрута. starts={starts}")

    route = [starts[0]]
    seen = set()

    while route[-1] in next_map:
        cur = route[-1]
        if cur in seen:
            raise ValueError("Обнаружен цикл при построении маршрута")
        seen.add(cur)
        route.append(next_map[cur])

    return route


def build_segments_from_route(route: list[int]) -> list[tuple[int, int]]:
    return [(route[i], route[i + 1]) for i in range(len(route) - 1)]


def build_seat_order(detail: pd.DataFrame) -> list[int]:
    return sorted(int(x) for x in detail["num"].unique())


def build_detail_lookup(detail: pd.DataFrame) -> dict[tuple[int, int, int], dict]:
    lookup = {}
    for _, row in detail.iterrows():
        key = (int(row["num"]), int(row["p1"]), int(row["p2"]))
        lookup[key] = {
            "type_of": row["type_of"],
            "gid": int(row["gid"]),
        }
    return lookup

def build_route_index(route: list[int]) -> dict[int, int]:
    return {stop_id: idx for idx, stop_id in enumerate(route)}

def build_order_ranges(map_order: pd.DataFrame, route: list[int]) -> list[dict]:
    route_index = build_route_index(route)
    ranges = []

    for _, row in map_order.iterrows():
        seat = int(row["num"])
        gid = int(row["gid"])
        p1 = int(row["p1"])
        p2 = int(row["p2"])

        if p1 not in route_index or p2 not in route_index:
            continue

        start_idx = route_index[p1]
        end_idx = route_index[p2]

        ranges.append({
            "seat": seat,
            "gid": gid,
            "p1": p1,
            "p2": p2,
            "start_idx": start_idx,
            "end_idx": end_idx,
            "order_id": int(row["order_id"]),
            "ticket_id": int(row["ticket_id"]),
            "seat_choice_type": row["seat_choice_type"],
            "ticket_info": row["ticket_info"],
            "sale_type": row["sale_type"],
            "order_type": row["order_type"],
            "tm": row["tm"],
            "before_detail": row["before_detail"],
            "transfer_label": row["transfer_label"]
        })

    return ranges

def find_order_for_segment(
    seat: int,
    gid: int,
    seg_p1: int,
    seg_p2: int,
    order_ranges: list[dict],
    route: list[int]
) -> dict | None:
    route_index = build_route_index(route)

    if seg_p1 not in route_index or seg_p2 not in route_index:
        return None

    seg_start = route_index[seg_p1]
    seg_end = route_index[seg_p2]

    # 1. Сначала строгий матч: seat + gid + range
    strict_matches = []
    for item in order_ranges:
        if item["seat"] != seat:
            continue
        if item["gid"] != gid:
            continue
        if item["start_idx"] <= seg_start and item["end_idx"] >= seg_end:
            strict_matches.append(item)

    if strict_matches:
        strict_matches.sort(key=lambda x: (x["end_idx"] - x["start_idx"]))
        return strict_matches[0]

    # 2. Fallback: если gid=0, ищем по seat + range без gid
    if gid == 0:
        soft_matches = []
        for item in order_ranges:
            if item["seat"] != seat:
                continue
            if item["start_idx"] <= seg_start and item["end_idx"] >= seg_end:
                soft_matches.append(item)

        if soft_matches:
            soft_matches.sort(key=lambda x: (x["end_idx"] - x["start_idx"]))
            return soft_matches[0]

    return None

def debug_order_candidates(seat, gid, order_ranges):
    return [
        x for x in order_ranges
        if x["seat"] == seat and x["gid"] == gid
    ]

def make_cells_for_seat(
    seat: int,
    segments: list[tuple[int, int]],
    detail_lookup: dict,
    order_ranges: list[dict],
    route: list[int],
    moved_ticket_ids: set[int] | None = None,
    moves_by_ticket: dict | None = None,
) -> list[dict]:
    cells = []

    for p1, p2 in segments:
        row = detail_lookup.get((seat, p1, p2))

        if moved_ticket_ids is None:
            moved_ticket_ids = set()

        if row is None:
            cells.append({
                "kind": "missing",
                "label": "",
                "title": f"{p1} → {p2}",
                "p1": p1,
                "p2": p2,
            })
            continue

        type_of = row["type_of"]
        gid = row["gid"]

        if type_of == "free":
            cells.append({
                "kind": "free",
                "label": "",
                "gid": gid,
                "title": f"{p1} → {p2}\nFREE\nGID: {gid}",
                "p1": p1,
                "p2": p2,
            })
        elif type_of == "order":
            order_info = find_order_for_segment(
                seat=seat,
                gid=gid,
                seg_p1=p1,
                seg_p2=p2,
                order_ranges=order_ranges,
                route=route,
            )

            if order_info is None:
                print(f"[MISS ORDER] seat={seat} seg={p1}->{p2} gid={gid}")
                candidates = debug_order_candidates_for_segment(seat, p1, p2, order_ranges, route)

                if not candidates:
                    print("  no candidates by seat+range")
                else:
                    for c in candidates:
                        print(
                            f"  candidate: seat={c['seat']} gid={c['gid']} "
                            f"range={c['p1']}->{c['p2']} order_id={c['order_id']} "
                            f"ticket_id={c['ticket_id']}"
                        )
            order_id = order_info["order_id"] if order_info else 0
            ticket_id = order_info["ticket_id"] if order_info else 0
            seat_choice_type = order_info["seat_choice_type"] if order_info else ""
            ticket_info = order_info["ticket_info"] if order_info else ""
            sale_type = order_info["sale_type"] if order_info else ""
            order_type = order_info["order_type"] if order_info else ""
            tm = order_info["tm"] if order_info else ""
            before_detail = order_info["before_detail"] if order_info else ""
            transfer_label = order_info["transfer_label"] if order_info else ""

            choice = seat_choice_type.strip().lower()
            extra_class = ""
            if "тетрис" in choice:
                extra_class = " tetris"
            elif "руч" in choice:
                extra_class = " manual"

            is_moved = ticket_id in moved_ticket_ids if ticket_id else False

            top_line = str(order_id) if order_id else f"?{gid}"

            bottom_parts = []
            if ticket_id:
                bottom_parts.append(str(ticket_id))
            if seat_choice_type:
                bottom_parts.append(str(seat_choice_type))

            bottom_line = " · ".join(bottom_parts)

            move_item = moves_by_ticket.get(ticket_id) if ticket_id else None
            move_index = move_item["move_index"] if move_item else None

            move_badge = (
                f"<div class='move-badge'>#{move_index}</div>"
                if move_index is not None else ""
            )
            transfer_badge = (
                f"<div class='transfer-badge'>{html.escape(transfer_label)}</div>"
                if transfer_label else ""
            )

            if bottom_line:
                label = (
                    f"{move_badge}"
                    f"{transfer_badge}"
                    f"<div class='order-main'>{html.escape(top_line)}</div>"
                    f"<div class='order-sub'>{html.escape(bottom_line)}</div>"
                )
            else:
                label = (
                    f"{move_badge}"
                    f"{transfer_badge}"
                    f"<div class='order-main'>{html.escape(top_line)}</div>"
                )

            title = (
                f"{p1} → {p2}\n"
                f"ORDER\n"
                f"ORDER_ID: {order_id}\n"
                f"TICKET_ID: {ticket_id}\n"
                f"SEAT_CHOICE_TYPE: {seat_choice_type}\n"
                f"TICKET_INFO: {ticket_info}\n"
                f"MOVED: {'YES' if is_moved else 'NO'}\n"
                f"GID: {gid}\n"
                f"SALE_TYPE: {sale_type}\n"
                f"ORDER_TYPE: {order_type}\n"
                f"BEFORE_DETAIL: {before_detail}\n"
                f"TM: {tm}"
            )

            cells.append({
                "kind": "order",
                "label": label,
                "extra_class": extra_class,
                "is_moved": is_moved,
                "gid": gid,
                "order_id": order_id,
                "ticket_id": ticket_id,
                "seat_choice_type": seat_choice_type,
                "ticket_info": ticket_info,
                "sale_type": sale_type,
                "order_type": order_type,
                "tm": tm,
                "before_detail": before_detail,
                "title": title,
                "p1": p1,
                "p2": p2,
                "transfer_label": transfer_label
            })

    return cells


def compress_cells(cells: list[dict]) -> list[dict]:
    if not cells:
        return []

    def cell_key(cell: dict):
        if cell["kind"] == "order":
            return (
                "order",
                cell.get("order_id", 0),
                cell.get("ticket_id", 0),
                cell.get("extra_class", ""),
                cell.get("is_moved", False),
                cell.get("move_index", None),
            )
        return None

    groups = []
    current = dict(cells[0])
    current["span"] = 1
    current["from_p1"] = cells[0]["p1"]
    current["to_p2"] = cells[0]["p2"]

    for cell in cells[1:]:
        current_key = cell_key(current)
        next_key = cell_key(cell)

        can_merge = (
            current_key is not None
            and next_key is not None
            and current_key == next_key
        )

        if can_merge:
            current["span"] += 1
            current["to_p2"] = cell["p2"]

            if current["kind"] == "order":
                current["title"] = (
                    f"{current['from_p1']} → {current['to_p2']}\n"
                    f"ORDER\n"
                    f"ORDER_ID: {current.get('order_id', 0)}\n"
                    f"TICKET_ID: {current.get('ticket_id', 0)}\n"
                    f"SEAT_CHOICE_TYPE: {current.get('seat_choice_type', '')}\n"
                    f"MOVED: {'YES' if current.get('is_moved', False) else 'NO'}\n"
                    f"MOVE_INDEX: {current.get('move_index', '-')}\n"
                    f"GID: {current.get('gid', 0)}\n"
                    f"SALE_TYPE: {current.get('sale_type', '')}\n"
                    f"ORDER_TYPE: {current.get('order_type', '')}\n"
                    f"BEFORE_DETAIL: {current.get('before_detail', '')}\n"
                    f"TM: {current.get('tm', '')}"
                )
        else:
            groups.append(current)
            current = dict(cell)
            current["span"] = 1
            current["from_p1"] = cell["p1"]
            current["to_p2"] = cell["p2"]

    groups.append(current)
    return groups


def build_seat_move_title(seat: int, move_info: dict | None) -> str:
    if not move_info:
        return f"SEAT: {seat}\nНет данных по пересадкам"

    items = move_info["moves_by_after_seat"].get(seat, [])
    if not items:
        return f"SEAT: {seat}\nНет билетов в txt-логе"

    lines = [f"SEAT: {seat}", f"TICKETS ON SEAT: {len(items)}"]
    for item in items:
        mark = "MOVED" if item["moved"] else "STATIC"
        lines.append(
            f"ticket {item['ticket_id']}: {item['seat_before']} -> {item['seat_after']} [{mark}]"
        )
    return "\n".join(lines)

def build_bus_seat_orders(detail: pd.DataFrame, map_order: pd.DataFrame, route: list[int]) -> dict[int, list[dict]]:
    detail_lookup = build_detail_lookup(detail)
    order_ranges = build_order_ranges(map_order, route)
    segments = build_segments_from_route(route)

    seat_map: dict[int, dict[tuple[int, int], dict]] = {}
    seats = sorted(int(x) for x in detail["num"].unique())

    for seat in seats:
        seat_map[seat] = {}

        for p1, p2 in segments:
            row = detail_lookup.get((seat, p1, p2))
            if not row or row["type_of"] != "order":
                continue

            gid = row["gid"]

            order_info = find_order_for_segment(
                seat=seat,
                gid=gid,
                seg_p1=p1,
                seg_p2=p2,
                order_ranges=order_ranges,
                route=route,
            )
            if not order_info:
                continue

            order_id = int(order_info["order_id"])
            ticket_id = int(order_info["ticket_id"])
            seat_choice_type = str(order_info["seat_choice_type"])
            transfer_label = str(order_info.get("transfer_label", ""))

            key = (order_id, ticket_id)
            seat_map[seat][key] = {
                "order_id": order_id,
                "ticket_id": ticket_id,
                "seat_choice_type": seat_choice_type,
                "transfer_label": transfer_label,
            }

    return {seat: list(items.values()) for seat, items in seat_map.items()}

def render_html(
    detail: pd.DataFrame,
    map_order: pd.DataFrame,
    move_info: dict | None = None,
    output_path: str = "seatmap_rendered_v2.html",
    bus_layout_html: str = "",
    gid_alerts: list[dict] | None = None,
):
    route = build_route(detail)
    segments = build_segments_from_route(route)
    seats = build_seat_order(detail)

    detail_lookup = build_detail_lookup(detail)
    order_ranges = build_order_ranges(map_order, route)

    moved_ticket_ids = move_info["moved_ticket_ids"] if move_info else set()
    moves_by_ticket = move_info["moves_by_ticket"] if move_info else {}
    seat_alerts = build_seat_alert_map(gid_alerts or [])

    html_parts = []

    html_parts.append("""
<!DOCTYPE html>
<html lang="ru">
<head>
    <meta charset="UTF-8">
    <title>Seatmap Viewer</title>
    <link rel="stylesheet" href="style.css">
    <link rel="stylesheet" href="ui.css">
    <link rel="stylesheet" href="default.css">
    <style>
body {
    font-family: Arial, sans-serif;
    background: #f2f2f2;
    margin: 20px;
}

h1, h2 {
    margin: 0 0 10px 0;
}

.meta {
    margin-bottom: 14px;
    font-size: 14px;
}

.route {
    margin-bottom: 10px;
    font-size: 13px;
    line-height: 1.5;
    word-break: break-word;
}

.legend {
    margin-bottom: 16px;
    font-size: 13px;
    line-height: 1.6;
}

/* ===== TABLE ===== */

table {
    border-collapse: collapse;
    background: white;
    width: max-content;
    min-width: 100%;
    margin-bottom: 20px;
}

th, td {
    border: 1px solid #000;
    padding: 0;
    text-align: center;
    vertical-align: middle;
}

th {
    background: #ececec;
    font-size: 12px;
    font-weight: bold;
    padding: 6px 8px;
}

.seat-col {
    min-width: 74px;
    background: #f7f7f7;
    font-weight: bold;
    padding: 6px;
}
.seat-col-inner {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 4px;
    min-height: 44px;
    padding: 4px 6px;
}

.seat-number {
    font-weight: 700;
}

.seat-has-alerts {
    background: #fff3cd;
}

.seat-alert-badge {
    font-size: 10px;
    font-weight: 700;
    color: #7a5200;
    background: #ffe08a;
    border-radius: 10px;
    padding: 1px 6px;
    line-height: 1.2;
}

.point-col {
    min-width: 96px;
}

/* ===== CELLS ===== */

.blk {
    min-height: 44px;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-direction: column;
    padding: 4px 6px;
    text-align: center;
    line-height: 1.1;
    position: relative;
}

.seg-free {
    background: #a8d5dc;
    color: transparent;
}

.order {
    color: #fff;
}

/* ===== ORDER TYPES ===== */

.order.tetris {
    background: #d9534f;
}

.order.tetris:hover {
    background: #c9302c;
}

.order.manual {
    background: #5cb85c;
}

.order.manual:hover {
    background: #449d44;
}

/* fallback */
.order:not(.tetris):not(.manual) {
    background: #777;
}

/* ===== LABELS ===== */

.order-main {
    font-size: 13px;
    font-weight: 700;
}

.order-sub {
    font-size: 10px;
    font-weight: 600;
    opacity: 0.85;
    margin-top: 2px;
}

/* ===== BADGES ===== */

.move-badge {
    position: absolute;
    top: 3px;
    right: 5px;
    font-size: 9px;
    font-weight: 700;
    background: rgba(255,255,255,0.2);
    color: white;
    padding: 1px 4px;
    border-radius: 8px;
}

.transfer-badge {
    position: absolute;
    top: 3px;
    left: 5px;
    font-size: 9px;
    font-weight: 700;
    background: rgba(255,255,255,0.22);
    color: white;
    padding: 1px 4px;
    border-radius: 8px;
}

/* ===== STATES ===== */

.moved-order {
    box-shadow: inset 0 0 0 2px #ffd54f;
}

.order:hover {
    outline: 2px solid #000;
    z-index: 2;
}

.missing {
    background: #f4f4f4;
    color: #888;
}

.other {
    background: #ddd;
    color: #222;
}

/* ===== MOVES TABLE ===== */

.moves-table th,
.moves-table td {
    padding: 6px 8px;
    color: #222;
}

.moves-table td {
    background: #fff;
}

/* ===== BUS WRAPPER (НЕ ТРОГАЕМ ВНУТРЕННИЕ КЛАССЫ) ===== */


.bus-rotated-stage {
    margin: 16px 0 24px 0;
    padding: 20px;
    background: #fff;
    border: 1px solid #000;
    overflow: auto;
    min-height: 780px;

    display: flex;
    justify-content: center;
    align-items: flex-start;
}

.bus-rotated-inner {
    display: inline-block;
    transform: rotate(-90deg) translateX(-100%);
    transform-origin: top left;
}

.bus-schematic-wrapper {
    margin: 0;
    padding: 18px;
    background: transparent;
    border: none;
    overflow: visible;
}

.bus-schematic-grid {
    position: relative;
    display: flex;
    flex-direction: column;
    gap: 10px;
    width: max-content;
    min-width: 760px;
    padding: 18px 22px;
    background: #efefef;
    border: 1px solid #cfcfcf;
    border-radius: 22px;
    box-shadow: 0 1px 3px rgba(0,0,0,0.06);
}

.bus-row {
    display: grid;
    grid-template-columns: 240px 120px 240px;
    align-items: center;
    column-gap: 18px;
    min-height: 36px;
}

.bus-col {
    display: flex;
    gap: 8px;
    min-height: 36px;
}

.bus-col.left {
    justify-content: flex-end;
}

.bus-col.center {
    justify-content: center;
}

.bus-col.right {
    justify-content: flex-start;
}

.bus-seat {
    width: 34px;
    height: 34px;
    border: 1px solid #6b6b6b;
    border-radius: 8px;
    background: #fafafa;
    display: flex;
    align-items: center;
    justify-content: center;
    font-weight: 700;
    font-size: 13px;
    color: #111;
    box-sizing: border-box;
    box-shadow: inset 0 1px 0 rgba(255,255,255,0.8);
}

.bus-seat:hover {
    background: #f0f0f0;
}

.bus-overlay.left {
    left: 0;
    width: 240px;
    justify-content: flex-end;
}

.bus-overlay.center {
    left: 258px;
    width: 120px;
    justify-content: center;   
}

.bus-overlay.right {
    left: 396px;
    width: 240px;
    justify-content: flex-start;
}

.bus-icon {
    min-width: 36px;
    height: 30px;
    padding: 0 8px;
    border-radius: 6px;
    background: #e7e7e7;
    color: #6b6b6b;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-size: 10px;
    font-weight: 700;
    box-sizing: border-box;
    letter-spacing: 0.2px;
}

.bus-empty {
    width: 36px;
    height: 30px;
}
/*===== interactive ========*/
.interactive-order {
    cursor: pointer;
    transition: transform 0.08s ease, box-shadow 0.12s ease, filter 0.12s ease;
}

.interactive-order:hover {
    transform: translateY(-1px);
    filter: brightness(1.03);
}

.interactive-order.active-order {
    box-shadow: inset 0 0 0 3px #111;
}
    </style>
<script>
document.addEventListener('DOMContentLoaded', function () {

    const orderBlocks = Array.from(document.querySelectorAll('.interactive-order'));
    const busSeats = Array.from(document.querySelectorAll('.interactive-seat'));

    function colorForOrder(orderId) {
        const palette = [
            '#d9534f', '#5cb85c', '#5bc0de', '#f0ad4e',
            '#6f42c1', '#20c997', '#fd7e14', '#e83e8c',
            '#198754', '#0d6efd', '#795548', '#7f8c8d'
        ];
        return palette[Math.abs(Number(orderId)) % palette.length];
    }

    function parseOrders(el) {
        try {
            return JSON.parse(el.dataset.orders || '[]');
        } catch {
            return [];
        }
    }

    function resetBusSeats() {
        busSeats.forEach(el => {
            el.style.background = '';
            el.style.color = '';
            el.style.borderColor = '';
        });
    }

    function resetOrderBlocks() {
        orderBlocks.forEach(el => {
            el.classList.remove('active-order');
        });
    }

    function highlightOrder(orderId) {
        resetBusSeats();
        resetOrderBlocks();

        const color = colorForOrder(orderId);

        orderBlocks.forEach(el => {
            if (String(el.dataset.orderId) === String(orderId)) {
                el.classList.add('active-order');
            }
        });

        busSeats.forEach(el => {
            const orders = parseOrders(el);
            if (orders.includes(Number(orderId))) {
                el.style.background = color;
                el.style.color = '#fff';
                el.style.borderColor = '#222';
            }
        });
    }

    orderBlocks.forEach(el => {
        el.addEventListener('click', () => {
            const orderId = el.dataset.orderId;
            if (!orderId || orderId === '0') return;
            highlightOrder(orderId);
        });
    });

});
</script>
</head>
<body>
""")


    html_parts.append("<h1>Seatmap</h1>")

    meta_chunks = [
        f"Мест: {len(seats)}",
        f"Точек маршрута: {len(route)}",
        f"Сегментов: {len(segments)}",
    ]
    if move_info:
        meta_chunks.append(f"Route txt: {move_info.get('route_id')}")
        meta_chunks.append(f"Trip txt: {move_info.get('trip_id')}")
        meta_chunks.append(f"Moved tickets: {len(move_info.get('moved_ticket_ids', []))}")

    html_parts.append(f"<div class='meta'>{' | '.join(meta_chunks)}</div>")
    html_parts.append(f"<div class='route'><b>Маршрут:</b> {' → '.join(map(str, route))}</div>")
    html_parts.append(
        "<div class='legend'>"
        "<b>Легенда:</b> "
        "красный = Тетрис, "
        "зелёный = Ручной, "
        "жёлтая рамка = билет реально пересаживался, "
        "бейдж #N = порядок пересадки."
        "</div>"
    )

    html_parts.append("<table>")
    html_parts.append("<tr>")
    html_parts.append("<th class='seat-col'>Seat</th>")

    for idx, (p1, p2) in enumerate(segments):
        html_parts.append(
            f"<th class='point-col'>point {idx+1}<br>{p1} → {p2}</th>"
        )

    html_parts.append("</tr>")

    for seat in seats:
        cells = make_cells_for_seat(
            seat,
            segments,
            detail_lookup,
            order_ranges,
            route,
            moved_ticket_ids,
            moves_by_ticket,
        )

        blocks = compress_cells(cells)

        html_parts.append("<tr>")
        alerts_for_seat = seat_alerts.get(seat, [])
        alert_count = len(alerts_for_seat)

        seat_title_lines = [f"Seat {seat}"]
        for a in alerts_for_seat:
            seat_title_lines.append(f"[{a['level'].upper()}] {a['type']}: {a['message']}")

        seat_title = html.escape("\n".join(seat_title_lines))

        alert_badge = ""
        if alert_count > 0:
            alert_badge = f"<div class='seat-alert-badge'>⚠ {alert_count}</div>"

        seat_alert_class = " seat-has-alerts" if alert_count > 0 else ""

        html_parts.append(
            f"<td class='seat-col{seat_alert_class}' title='{seat_title}'>"
            f"<div class='seat-col-inner'>"
            f"<div class='seat-number'>{seat}</div>"
            f"{alert_badge}"
            f"</div>"
            f"</td>"
        )

        for block in blocks:
            kind = block["kind"]
            title = html.escape(block.get("title", ""))

            if kind == "free":
                html_parts.append(
                    f"<td colspan='{block['span']}'><div class='blk seg-free'>.</div></td>"
                )

            elif kind == "order":
                label_html = block.get("label", "")
                extra_class = block.get("extra_class", "")
                moved_class = " moved-order" if block.get("is_moved", False) else ""

                order_id_attr = block.get("order_id", 0)

                html_parts.append(
                    f"<td colspan='{block['span']}' title='{title}'>"
                    f"<div class='blk order{extra_class}{moved_class} interactive-order' "
                    f"data-order-id='{order_id_attr}'>"
                    f"{label_html}"
                    f"</div></td>"
                )

            elif kind == "missing":
                html_parts.append(
                    f"<td colspan='{block['span']}'><div class='blk missing'>MISS</div></td>"
                )

            else:
                html_parts.append(
                    f"<td colspan='{block['span']}'><div class='blk other'>?</div></td>"
                )

        html_parts.append("</tr>")

    html_parts.append("</table>")
    if gid_alerts:
        html_parts.append("<h2>GID Audit</h2>")
        html_parts.append("<table class='moves-table'>")
        html_parts.append("<tr><th>Level</th><th>Type</th><th>Seat</th><th>GID</th><th>Message</th></tr>")

        for alert in gid_alerts:
            gid_value = "" if alert["gid"] is None else str(alert["gid"])
            html_parts.append(
                f"<tr>"
                f"<td>{html.escape(alert['level'])}</td>"
                f"<td>{html.escape(alert['type'])}</td>"
                f"<td>{alert['seat']}</td>"
                f"<td>{gid_value}</td>"
                f"<td>{html.escape(alert['message'])}</td>"
                f"</tr>"
            )

        html_parts.append("</table>")

    if move_info and move_info.get("move_sequence"):
        html_parts.append("<h2>Порядок пересадок</h2>")
        html_parts.append("<table class='moves-table'>")
        html_parts.append(
            "<tr>"
            "<th>#</th>"
            "<th>Ticket</th>"
            "<th>From</th>"
            "<th>To</th>"
            "<th>Status</th>"
            "</tr>"
        )

        for item in move_info["move_sequence"]:
            status = "MOVED" if item["moved"] else "STATIC"
            row_class = "move-row moved" if item["moved"] else "move-row static"

            html_parts.append(
                f"<tr class='{row_class}'>"
                f"<td>{item['move_index']}</td>"
                f"<td>{item['ticket_id']}</td>"
                f"<td>{item['seat_before']}</td>"
                f"<td>{item['seat_after']}</td>"
                f"<td>{status}</td>"
                f"</tr>"
            )

        html_parts.append("</table>")

    if bus_layout_html:
        floor_layouts = parse_bus_layout_floors(bus_layout_html)
        seat_orders = build_bus_seat_orders(detail, map_order, route)

        html_parts.append("<h2>Схема автобуса</h2>")

        keep_original_order = False

        for floor in floor_layouts:
            floor_label = html.escape(floor["label"])
            bus_schematic_html = render_bus_layout(
                floor["layout"],
                seat_orders,
                keep_original_order=keep_original_order,
            )

            html_parts.append(f"<h3>{floor_label}</h3>")
            html_parts.append("<div class='bus-schematic-rotated-wrapper'>")
            html_parts.append("<div class='bus-schematic-rotated'>")
            html_parts.append(bus_schematic_html)
            html_parts.append("</div>")
            html_parts.append("</div>")

    html_parts.append("</body></html>")

    Path(output_path).write_text("".join(html_parts), encoding="utf-8")
    print(f"HTML сохранён: {output_path}")

if __name__ == "__main__":
    BASE_DIR = Path(__file__).resolve().parent

    bus_txt_path = BASE_DIR / "bus.txt"

    bus_layout_html = ""
    if bus_txt_path.exists():
        raw_bus_html = load_bus_layout_html(str(bus_txt_path))
        bus_layout_html = normalize_bus_layout_html(raw_bus_html, BASE_DIR)
    else:
        print("bus.txt not found")

    before_csv = BASE_DIR / "116857_i1_before.csv"
    after_csv = BASE_DIR / "116857_i1_after.csv"
    txt_path = BASE_DIR / "116857_i1_data.txt"
    
    move_info = None
    if txt_path.exists():
        move_info = parse_tetris_log(str(txt_path))

    # BEFORE
    before_sections = parse_multisection_csv(str(before_csv))

    before_map = None
    if "bus__trip_pls__map" in before_sections:
        before_map = prepare_map(before_sections["bus__trip_pls__map"])

    before_detail = prepare_detail(before_sections["bus__trip_pls__map_detail"])
    before_map_order = prepare_map_order(before_sections["bus__trip_pls__map_order"])
    before_route = build_route(before_detail)
    before_gid_alerts = audit_order_groups_consistency(
        before_map,
        before_detail,
        before_map_order,
        before_route,
    )
    print_gid_audit(before_gid_alerts, "BEFORE")

    export_audit_alerts_to_csv(before_gid_alerts, "before_gid_audit.csv")
    export_audit_context_to_csv(
        before_gid_alerts,
        before_map,
        before_detail,
        before_map_order,
        "before_gid_audit_context.csv",
    )

    render_html(
        detail=before_detail,
        map_order=before_map_order,
        move_info=move_info,
        output_path="seatmap_before.html",
        bus_layout_html=bus_layout_html,
        gid_alerts=before_gid_alerts,
    )



    # AFTER
    after_sections = parse_multisection_csv(str(after_csv))

    after_map = None
    if "bus__trip_pls__map" in after_sections:
        after_map = prepare_map(after_sections["bus__trip_pls__map"])

    after_detail = prepare_detail(after_sections["bus__trip_pls__map_detail"])
    after_map_order = prepare_map_order(after_sections["bus__trip_pls__map_order"])

    after_route = build_route(after_detail)
    after_gid_alerts = audit_order_groups_consistency(
        after_map,
        after_detail,
        after_map_order,
        after_route,
    )
    print_gid_audit(after_gid_alerts, "AFTER")

    export_audit_alerts_to_csv(after_gid_alerts, "after_gid_audit.csv")
    export_audit_context_to_csv(
        after_gid_alerts,
        after_map,
        after_detail,
        after_map_order,
        "after_gid_audit_context.csv",
    )

    render_html(
        detail=after_detail,
        map_order=after_map_order,
        move_info=move_info,
        output_path="seatmap_after.html",
        bus_layout_html=bus_layout_html,
        gid_alerts=after_gid_alerts,
    )

    print("Готово: seatmap_before.html и seatmap_after.html")