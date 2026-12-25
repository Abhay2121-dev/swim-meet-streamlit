import hashlib
import io
import json
import math
import os
import re
import time
from datetime import datetime
from typing import Any

import pandas as pd
import streamlit as st
from fpdf import FPDF
from google import genai
from google.genai import types
from PIL import Image
from supabase import Client, create_client

DEFAULT_MEET_ID = "00000000-0000-0000-0000-000000000001"
MEET_NAME = "IMC Swimming Competition 2026"
MAX_LANES = 8
MODEL_CANDIDATES = [
    "gemini-4-hydrogen",
    "gemini-4-helium",
    "gemini-4-argon",
    "gemini-4-carbon",
    "gemini-4-neon",
    "gemini-helium",
    "gemini-2.5-flash-lite",
    "gemini-2.5-flash",
    "gemini-2.5-pro",
    "gemini-flash-latest",
]

EXTRACTION_SYSTEM_PROMPT = """You are an expert swim meet entry clerk extracting swimmer registration entries from real-world printed tables, handwritten forms, photocopies, and pasted text.

HOW TO READ REAL SWIM MEET SHEETS:
1. ROTATION: Images may be rotated 90 or 180 degrees. Read them accurately regardless of orientation.
2. LANGUAGES (ALWAYS OUTPUT ENGLISH): Sheets may contain English AND/OR regional scripts (such as Devanagari/Marathi/Hindi, or any other language). ALWAYS transliterate/convert ALL club names, swimmer names, and event names into English (Latin alphabet) — never leave names in non-English scripts. If a handwritten word is illegible, do NOT guess — set it to "REVIEW_NEEDED" and set needs_review: true.
3. CLUB NAME: Look in the title/header/top of the page (e.g. "Swimmers' Club Belgaum") and apply it to all swimmers on that sheet unless a row specifies another club.
4. TABLE FORMATS (Event Matrix):
   - Columns may list events like "50 FS", "100 FS", "50 BK", "100 BK", "50 BR", "100 BR", "50 FLY", "100 FLY".
   - A "Y", checkmark, tick, or slash inside an event cell means the swimmer IS entered in that event.
   - Normalize event abbreviations:
     - FS / Free -> "Freestyle" (e.g., "50m Freestyle", "100m Freestyle")
     - BK / Back -> "Backstroke" (e.g., "50m Backstroke", "100m Backstroke")
     - BR / Breast -> "Breaststroke" (e.g., "50m Breaststroke", "100m Breaststroke")
     - FLY / Fly -> "Butterfly" (e.g., "50m Butterfly", "100m Butterfly")
   - Also check for HANDWRITTEN rows added at the bottom or margins of a printed sheet!
5. HANDWRITTEN CHECKMARKS / SLASHES:
   - Clerks often draw a diagonal slash/tick through "Y" or through event names when counting/verifying entries. Do NOT treat small verification ticks/slashes as deletions.
   - If an ENTIRE swimmer row has a big X through it or is heavily scribbled out, still include it with needs_review: true and review_reason: "Row appears crossed out".
6. AGE GROUP:
   - Sheets often use Roman numeral groups ("I", "II", "III", "IV", "V", "VI"). Use "Group I", "Group II", etc., or the exact age group/birth year shown.
7. GENDER:
   - Exactly one of "Girls", "Boys", "Mixed", or "REVIEW_NEEDED".
8. NEVER GUESS unreadable text: Return ONLY valid JSON matching the schema.
"""

SWIMMER_SCHEMA = types.Schema(
    type=types.Type.OBJECT,
    properties={
        "swimmers": types.Schema(
            type=types.Type.ARRAY,
            items=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "club_name": types.Schema(type=types.Type.STRING),
                    "name": types.Schema(type=types.Type.STRING),
                    "gender": types.Schema(
                        type=types.Type.STRING,
                        enum=["Girls", "Boys", "Mixed", "REVIEW_NEEDED"],
                    ),
                    "age_group": types.Schema(type=types.Type.STRING),
                    "events": types.Schema(
                        type=types.Type.ARRAY,
                        items=types.Schema(type=types.Type.STRING),
                    ),
                    "needs_review": types.Schema(type=types.Type.BOOLEAN),
                    "review_reason": types.Schema(type=types.Type.STRING, nullable=True),
                },
                required=[
                    "club_name",
                    "name",
                    "gender",
                    "age_group",
                    "events",
                    "needs_review",
                    "review_reason",
                ],
            ),
        )
    },
    required=["swimmers"],
)


def get_api_key() -> str | None:
    if "GEMINI_API_KEY" in st.secrets:
        return str(st.secrets["GEMINI_API_KEY"]).strip()
    return os.environ.get("GEMINI_API_KEY")


def get_supabase_client() -> Client | None:
    url = str(st.secrets.get("SUPABASE_URL", os.environ.get("SUPABASE_URL", ""))).strip()
    key = str(st.secrets.get("SUPABASE_ANON_KEY", os.environ.get("SUPABASE_ANON_KEY", ""))).strip()
    if not url or not key or "your-project.supabase.co" in url:
        return None
    return create_client(url, key)


def sb_load_swimmers(sb: Client) -> list[dict[str, Any]]:
    resp = (
        sb.table("swimmers")
        .select("id, name, gender, age_group, events, clubs(name)")
        .eq("meet_id", DEFAULT_MEET_ID)
        .execute()
    )
    out: list[dict[str, Any]] = []
    for row in resp.data or []:
        club_rel = row.get("clubs") or {}
        club_name = club_rel.get("name", "") if isinstance(club_rel, dict) else ""
        events = row.get("events") or []
        out.append(
            {
                "id": row.get("id"),
                "club_name": club_name,
                "name": row.get("name", ""),
                "gender": row.get("gender", "Mixed"),
                "age_group": row.get("age_group", ""),
                "events": ", ".join(events) if isinstance(events, list) else str(events),
            }
        )
    return out


def sb_hash_exists(sb: Client, file_hash: str) -> bool:
    resp = (
        sb.table("upload_batches")
        .select("id")
        .eq("meet_id", DEFAULT_MEET_ID)
        .eq("file_hash", file_hash)
        .execute()
    )
    return bool(resp.data)


def sb_get_or_create_club(sb: Client, club_name: str) -> str:
    clean = club_name.strip() or "Unknown Club"
    existing = sb.table("clubs").select("id").ilike("name", clean).execute()
    if existing.data:
        return str(existing.data[0]["id"])
    short_code = "".join(w[0].upper() for w in clean.split() if w)[:4] or "CLB"
    created = sb.table("clubs").insert({"name": clean, "short_code": short_code}).execute()
    return str(created.data[0]["id"])


def sb_save_swimmers(
    sb: Client, records: list[dict[str, Any]], file_hash: str | None
) -> tuple[int, int]:
    if not records:
        return 0, 0
    club_cache: dict[str, str] = {}
    for r in records:
        cname = str(r.get("club_name", "")).strip() or "Unknown Club"
        if cname.lower() not in club_cache:
            club_cache[cname.lower()] = sb_get_or_create_club(sb, cname)

    # Load existing swimmers so we only insert unique (normalized_name, club_id) entries
    existing_resp = (
        sb.table("swimmers")
        .select("normalized_name, club_id")
        .eq("meet_id", DEFAULT_MEET_ID)
        .execute()
    )
    existing_keys = {
        (str(row.get("normalized_name", "")).strip(), str(row.get("club_id", "")).strip())
        for row in (existing_resp.data or [])
    }

    batch_id = None
    if file_hash:
        existing_batch = (
            sb.table("upload_batches")
            .select("id")
            .eq("meet_id", DEFAULT_MEET_ID)
            .eq("file_hash", file_hash)
            .execute()
        )
        if existing_batch.data:
            batch_id = existing_batch.data[0]["id"]
        else:
            first_club_id = next(iter(club_cache.values()))
            batch_resp = (
                sb.table("upload_batches")
                .insert(
                    {
                        "meet_id": DEFAULT_MEET_ID,
                        "club_id": first_club_id,
                        "file_hash": file_hash,
                        "source_type": "photo",
                        "source_label": "Streamlit upload",
                    }
                )
                .execute()
            )
            if batch_resp.data:
                batch_id = batch_resp.data[0]["id"]

    rows_to_insert = []
    skipped = 0
    for r in records:
        cname = str(r.get("club_name", "")).strip() or "Unknown Club"
        cid = club_cache[cname.lower()]
        name = str(r.get("name", "")).strip()
        norm = normalize_name(name)
        key = (norm, cid)
        if not norm or key in existing_keys:
            skipped += 1
            continue
        existing_keys.add(key)

        events_raw = r.get("events", "")
        events_list = (
            [e.strip() for e in events_raw.split(",") if e.strip()]
            if isinstance(events_raw, str)
            else [str(e).strip() for e in events_raw if str(e).strip()]
        )
        gender = str(r.get("gender", "Mixed"))
        if gender not in ("Girls", "Boys", "Mixed"):
            gender = "Mixed"
        rows_to_insert.append(
            {
                "meet_id": DEFAULT_MEET_ID,
                "club_id": cid,
                "batch_id": batch_id,
                "name": name,
                "normalized_name": norm,
                "gender": gender,
                "age_group": str(r.get("age_group", "")).strip() or "Open",
                "events": events_list,
                "needs_review": False,
            }
        )
    if rows_to_insert:
        sb.table("swimmers").insert(rows_to_insert).execute()
    return len(rows_to_insert), skipped


def center_out_lanes(max_lanes: int = MAX_LANES) -> list[int]:
    order: list[int] = []
    left = math.ceil(max_lanes / 2)
    right = left + 1
    while len(order) < max_lanes:
        if left >= 1:
            order.append(left)
            left -= 1
        if len(order) < max_lanes and right <= max_lanes:
            order.append(right)
            right += 1
    return order


def normalize_name(raw: str) -> str:
    cleaned = re.sub(r"[^a-z0-9\s]", " ", raw.lower().strip())
    return re.sub(r"\s+", " ", cleaned).strip()


def compute_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def generate_heats(swimmers: list[dict[str, Any]], max_lanes: int = MAX_LANES) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str], dict[str, Any]] = {}
    seen_in_group: dict[tuple[str, str, str], set[tuple[str, str]]] = {}
    for s in swimmers:
        club = str(s.get("club_name", "")).strip() or "Unknown Club"
        name = str(s.get("name", "")).strip() or "Unknown"
        age_group = str(s.get("age_group", "")).strip() or "Open"
        gender = str(s.get("gender", "")).strip() or "Mixed"
        events_raw = s.get("events", "")
        if isinstance(events_raw, str):
            events = [e.strip() for e in events_raw.split(",") if e.strip()]
        else:
            events = [str(e).strip() for e in events_raw if str(e).strip()]

        norm_swimmer = (normalize_name(name), normalize_name(club))
        seen_events = set()
        for ev in events:
            ev_key = ev.lower()
            if ev_key in seen_events:
                continue
            seen_events.add(ev_key)
            g_key = (ev.lower(), age_group.lower(), gender.lower())
            if g_key not in groups:
                groups[g_key] = {"event": ev, "age_group": age_group, "gender": gender, "entries": []}
                seen_in_group[g_key] = set()
            if norm_swimmer in seen_in_group[g_key]:
                continue
            seen_in_group[g_key].add(norm_swimmer)
            groups[g_key]["entries"].append({"name": name, "club_name": club})

    lane_order = center_out_lanes(max_lanes)
    heats: list[dict[str, Any]] = []

    for _, group in sorted(
        groups.items(),
        key=lambda kv: (kv[1]["gender"], kv[1]["age_group"], kv[1]["event"]),
    ):
        entries = group["entries"]
        total = len(entries)
        heat_count = math.ceil(total / max_lanes)
        base, rem = divmod(total, heat_count)
        capacities = [base + 1 if i < rem else base for i in range(heat_count)]

        buckets: list[dict[str, Any]] = [
            {"cap": cap, "entries": [], "club_counts": {}} for cap in capacities
        ]

        by_club: dict[str, list[dict[str, str]]] = {}
        for e in entries:
            by_club.setdefault(e["club_name"].lower(), []).append(e)

        for club_key, club_entries in sorted(by_club.items(), key=lambda kv: (-len(kv[1]), kv[0])):
            for swimmer in sorted(club_entries, key=lambda x: x["name"]):
                best_idx = min(
                    (i for i, b in enumerate(buckets) if len(b["entries"]) < b["cap"]),
                    key=lambda i: (
                        buckets[i]["club_counts"].get(club_key, 0),
                        len(buckets[i]["entries"]),
                        i,
                    ),
                )
                buckets[best_idx]["entries"].append(swimmer)
                buckets[best_idx]["club_counts"][club_key] = (
                    buckets[best_idx]["club_counts"].get(club_key, 0) + 1
                )

        for idx, b in enumerate(buckets):
            # Pick center-out lane numbers, then sort ascending so we place left-to-right
            # and ensure no two swimmers from the same club are in adjacent lanes.
            assigned_lane_nums = sorted(lane_order[: len(b["entries"])])

            # Group this heat's swimmers by club
            heat_by_club: dict[str, list[dict[str, str]]] = {}
            for e in b["entries"]:
                heat_by_club.setdefault(e["club_name"].lower(), []).append(e)
            for clist in heat_by_club.values():
                clist.sort(key=lambda x: x["name"])

            ordered_for_lanes: list[dict[str, str]] = []
            prev_club: str | None = None
            while any(heat_by_club.values()):
                candidates = [
                    (ck, cl)
                    for ck, cl in heat_by_club.items()
                    if cl and ck != prev_club
                ]
                if not candidates:
                    # Only unavoidable if one club has > ceil(N/2) swimmers in this heat
                    candidates = [(ck, cl) for ck, cl in heat_by_club.items() if cl]
                candidates.sort(key=lambda item: (-len(item[1]), item[0]))
                chosen_club = candidates[0][0]
                ordered_for_lanes.append(heat_by_club[chosen_club].pop(0))
                prev_club = chosen_club

            # Check if any adjacent lanes share a club; if so and empty lanes exist,
            # spread swimmers across lanes 1..max_lanes with empty buffer lanes between same-club pairs.
            has_adj_collision = any(
                ordered_for_lanes[i]["club_name"].lower()
                == ordered_for_lanes[i + 1]["club_name"].lower()
                for i in range(len(ordered_for_lanes) - 1)
            )
            if has_adj_collision and len(ordered_for_lanes) < max_lanes:
                spaced_lanes: list[tuple[int, dict[str, str]]] = []
                used_lanes: set[int] = set()
                # Prefer center-out lanes that have no same-club neighbor already placed
                for e in ordered_for_lanes:
                    ck = e["club_name"].lower()
                    chosen_lane = None
                    for ln in lane_order:
                        if ln in used_lanes:
                            continue
                        left_conflict = any(
                            l == ln - 1 and sw["club_name"].lower() == ck
                            for l, sw in spaced_lanes
                        )
                        right_conflict = any(
                            l == ln + 1 and sw["club_name"].lower() == ck
                            for l, sw in spaced_lanes
                        )
                        if not left_conflict and not right_conflict:
                            chosen_lane = ln
                            break
                    if chosen_lane is None:
                        chosen_lane = next(ln for ln in lane_order if ln not in used_lanes)
                    used_lanes.add(chosen_lane)
                    spaced_lanes.append((chosen_lane, e))
                spaced_lanes.sort(key=lambda item: item[0])
                lanes = [
                    {
                        "lane": ln,
                        "name": e["name"],
                        "club_name": e["club_name"],
                    }
                    for ln, e in spaced_lanes
                ]
            else:
                lanes = [
                    {
                        "lane": assigned_lane_nums[i],
                        "name": e["name"],
                        "club_name": e["club_name"],
                    }
                    for i, e in enumerate(ordered_for_lanes)
                ]
            heats.append(
                {
                    "id": f"{group['event']}|{group['age_group']}|{group['gender']}|{idx + 1}",
                    "event": group["event"],
                    "age_group": group["age_group"],
                    "gender": group["gender"],
                    "heat_number": idx + 1,
                    "total_heats": heat_count,
                    "lanes": lanes,
                }
            )

    return heats


def extract_with_gemini(text: str, uploaded_files: list[Any]) -> tuple[list[dict[str, Any]], str]:
    api_key = get_api_key()
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not configured. Add it in Streamlit Cloud Secrets (or .streamlit/secrets.toml)."
        )

    client = genai.Client(api_key=api_key)
    contents: list[Any] = []
    if text.strip():
        contents.append(f"Extract all swim meet swimmer entries from this text:\n\n{text.strip()}")
    if uploaded_files:
        contents.append(
            "Extract all swim meet swimmer entries from the attached entry sheet photo(s). Always transliterate names to English."
        )
        for uf in uploaded_files:
            contents.append(Image.open(uf))

    last_err: Exception | None = None
    for model in MODEL_CANDIDATES:
        for attempt in range(2):
            try:
                resp = client.models.generate_content(
                    model=model,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        system_instruction=EXTRACTION_SYSTEM_PROMPT,
                        response_mime_type="application/json",
                        response_schema=SWIMMER_SCHEMA,
                        temperature=0.1,
                    ),
                )
                data = json.loads(resp.text or '{"swimmers":[]}')
                return data.get("swimmers", []), model
            except Exception as exc:
                last_err = exc
                msg = str(exc)
                if any(k in msg for k in ("503", "UNAVAILABLE", "429", "404", "NOT_FOUND", "high demand")):
                    if attempt == 0 and ("503" in msg or "UNAVAILABLE" in msg):
                        time.sleep(2)
                        continue
                    break
                raise

    if last_err and ("503" in str(last_err) or "UNAVAILABLE" in str(last_err)):
        raise RuntimeError(
            "Google Gemini is temporarily busy (high demand). Please wait 10–30 seconds and try again."
        )
    raise last_err or RuntimeError("Extraction failed.")


def pdf_safe(value: Any) -> str:
    return (
        str(value)
        .replace("\u2014", "-")
        .replace("\u2013", "-")
        .replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .encode("latin-1", "replace")
        .decode("latin-1")
    )


class OfficialHeatSheetPDF(FPDF):
    def footer(self) -> None:
        self.set_y(-15)
        self.set_draw_color(203, 213, 225)
        self.line(14, self.get_y(), 196, self.get_y())
        self.set_font("Helvetica", "", 8.5)
        self.set_text_color(71, 85, 105)
        self.cell(0, 10, pdf_safe(f"{MEET_NAME} - Official Heat Sheet"), align="L")
        self.cell(0, 10, f"Page {self.page_no()} of {{nb}}", align="R")


def build_heat_sheet_pdf(heats: list[dict[str, Any]]) -> bytes:
    pdf = OfficialHeatSheetPDF(orientation="P", unit="mm", format="A4")
    pdf.alias_nb_pages()
    pdf.set_auto_page_break(auto=True, margin=18)

    # Group heats by (event, age_group, gender) so every new event starts on a new page
    grouped_events: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for heat in heats:
        key = (heat["event"], heat["age_group"], heat["gender"])
        grouped_events.setdefault(key, []).append(heat)

    for event_heats in grouped_events.values():
        for idx, heat in enumerate(event_heats):
            # New page at the start of every event, and max 2 heats per page within that event
            if idx % 2 == 0:
                pdf.add_page()
            else:
                pdf.ln(14)

            # Plain, professional event & heat heading (no date, no banner)
            pdf.set_text_color(15, 23, 42)
            pdf.set_font("Helvetica", "B", 13)
            pdf.cell(
                132,
                8,
                pdf_safe(f"{heat['event']} - {heat['age_group']} {heat['gender']}"),
                align="L",
            )
            pdf.set_font("Helvetica", "B", 11)
            pdf.cell(
                50,
                8,
                pdf_safe(f"Heat {heat['heat_number']} of {heat['total_heats']}"),
                align="R",
                ln=1,
            )
            pdf.set_draw_color(30, 41, 59)
            pdf.line(14, pdf.get_y() + 1, 196, pdf.get_y() + 1)
            pdf.ln(5)

            # Plain, crisp table header
            pdf.set_fill_color(241, 245, 249)
            pdf.set_draw_color(100, 116, 139)
            pdf.set_text_color(15, 23, 42)
            pdf.set_font("Helvetica", "B", 10)
            pdf.cell(16, 9, "Lane", border=1, fill=True, align="C")
            pdf.cell(74, 9, "Swimmer Name", border=1, fill=True, align="L")
            pdf.cell(58, 9, "Club", border=1, fill=True, align="L")
            pdf.cell(34, 9, "Time", border=1, fill=True, align="C", ln=1)

            # Always show lanes 1 to 8 (empty lanes, including lane 8 if unused, remain blank)
            lane_map = {int(l["lane"]): l for l in heat["lanes"]}
            pdf.set_font("Helvetica", "", 10)
            pdf.set_draw_color(148, 163, 184)
            for lane_num in range(1, MAX_LANES + 1):
                lane = lane_map.get(lane_num)
                name = pdf_safe(lane["name"])[:40] if lane else ""
                club = pdf_safe(lane["club_name"])[:30] if lane else ""
                pdf.cell(16, 10, str(lane_num), border=1, align="C")
                pdf.cell(74, 10, name, border=1, align="L")
                pdf.cell(58, 10, club, border=1, align="L")
                pdf.cell(34, 10, "", border=1, align="C", ln=1)

    return bytes(pdf.output())


# ---------------- UI Setup ----------------
st.set_page_config(page_title=MEET_NAME, page_icon="🏊", layout="wide")

st.markdown(
    """
    <style>
    .imc-banner {
        background: linear-gradient(90deg, #0B1E36 0%, #0F2744 55%, #16365C 100%);
        color: white;
        padding: 1.25rem 1.5rem;
        border-radius: 10px;
        margin-bottom: 1.25rem;
    }
    .imc-banner h1 { color: white; font-size: 1.55rem; margin: 0; font-weight: 700; }
    .imc-banner p { color: #CBD5E1; font-size: 0.85rem; margin: 0.25rem 0 0 0; letter-spacing: 0.06em; text-transform: uppercase; }
    </style>
    <div class="imc-banner">
        <h1>IMC Swimming Competition 2026</h1>
        <p>Official Entry, Heat Sheet &amp; Results Portal</p>
    </div>
    """,
    unsafe_allow_html=True,
)

for key, default in [
    ("step", 1),
    ("upload_hashes", set()),
    ("draft_df", pd.DataFrame()),
    ("saved_swimmers", []),
    ("heats", []),
    ("results", {}),
    ("sb_loaded", False),
]:
    if key not in st.session_state:
        st.session_state[key] = default

sb = get_supabase_client()
if sb is not None and not st.session_state.sb_loaded:
    try:
        st.session_state.saved_swimmers = sb_load_swimmers(sb)
        st.session_state.sb_loaded = True
    except Exception as exc:
        st.warning(f"Could not load swimmers from Supabase: {exc}")

status_col, refresh_col = st.columns([4, 1])
with status_col:
    st.caption(
        "Database: **Cloud Sync (Supabase)**"
        if sb
        else "Database: **Local Session Mode** (add SUPABASE_URL & SUPABASE_ANON_KEY to secrets.toml to sync)"
    )
with refresh_col:
    if sb is not None and st.button("Refresh DB", use_container_width=True):
        try:
            st.session_state.saved_swimmers = sb_load_swimmers(sb)
            st.session_state.sb_loaded = True
            st.toast(f"Loaded {len(st.session_state.saved_swimmers)} swimmers from database.")
            st.rerun()
        except Exception as exc:
            st.error(f"Could not refresh DB: {exc}")

step = st.session_state.step
st.progress(step / 5, text=f"Step {step} of 5")

if step == 1:
    st.subheader("1. Upload Entry Sheet or Paste Text")
    st.caption(
        "AI automatically reads the club name, swimmer names (converted to English), age groups, genders, and events."
    )
    uploaded_files = st.file_uploader(
        "Upload photo(s) of entry sheets",
        type=["png", "jpg", "jpeg", "webp"],
        accept_multiple_files=True,
    )
    pasted_text = st.text_area(
        "Or paste swimmer entries here",
        height=130,
        placeholder="Swimmers Club | Maya Lin | Girls | Group IV | 50m Freestyle, 50m Backstroke",
    )

    if st.button("Read Entries with AI", type="primary", use_container_width=True):
        if not uploaded_files and not pasted_text.strip():
            st.error("Please upload at least one photo or paste text first.")
        else:
            raw_sig = pasted_text.strip().encode("utf-8")
            for uf in uploaded_files or []:
                raw_sig += uf.getvalue()
            h = compute_sha256(raw_sig)
            with st.spinner("Reading entries with Gemini AI..."):
                try:
                    swimmers, used_model = extract_with_gemini(pasted_text, uploaded_files or [])
                    rows = [
                        {
                            "club_name": s.get("club_name", ""),
                            "name": s.get("name", ""),
                            "gender": s.get("gender", "REVIEW_NEEDED"),
                            "age_group": s.get("age_group", ""),
                            "events": ", ".join(s.get("events", [])),
                        }
                        for s in swimmers
                    ]
                    st.session_state.draft_df = pd.DataFrame(rows)
                    st.session_state.last_model = used_model
                    st.session_state.pending_hash = h
                    st.session_state.step = 2
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))

    if st.session_state.saved_swimmers:
        st.divider()
        if st.button(
            f"Already Entered ({len(st.session_state.saved_swimmers)} Swimmers) — Go to Heats",
            use_container_width=True,
        ):
            st.session_state.step = 3
            st.rerun()

elif step == 2:
    st.subheader("2. Review & Edit Entries")
    if st.session_state.get("last_model"):
        st.caption(f"Model used: **`{st.session_state.last_model}`**")
    st.info("Review each swimmer card below. Edit any field using the dropdowns and text boxes, or remove a swimmer.")

    AGE_GROUP_OPTIONS = [
        "Group I",
        "Group II",
        "Group III",
        "Group IV",
        "Group V",
        "Group VI",
        "8 & Under",
        "9-10",
        "11-12",
        "13-14",
        "15-18",
        "Open",
        "REVIEW_NEEDED",
    ]
    GENDER_OPTIONS = ["Girls", "Boys", "Mixed", "REVIEW_NEEDED"]
    EVENT_OPTIONS = [
        "50m Freestyle",
        "100m Freestyle",
        "200m Freestyle",
        "50m Backstroke",
        "100m Backstroke",
        "50m Breaststroke",
        "100m Breaststroke",
        "50m Butterfly",
        "100m Butterfly",
        "200m Individual Medley",
    ]

    col_back, col_add = st.columns([1, 2])
    with col_back:
        if st.button("← Back", use_container_width=True):
            st.session_state.step = 1
            st.rerun()
    with col_add:
        if st.button("+ Add Blank Swimmer", use_container_width=True):
            new_row = pd.DataFrame(
                [
                    {
                        "club_name": "",
                        "name": "",
                        "gender": "Girls",
                        "age_group": "Group IV",
                        "events": "50m Freestyle",
                    }
                ]
            )
            st.session_state.draft_df = pd.concat(
                [st.session_state.draft_df, new_row], ignore_index=True
            )
            st.rerun()

    df = st.session_state.draft_df.reset_index(drop=True)
    st.caption(f"Showing **{len(df)}** swimmer(s).")

    updated_rows: list[dict[str, str]] = []
    delete_idx: int | None = None

    for idx, row in df.iterrows():
        raw_name = str(row.get("name", "")).strip() or "New Swimmer"
        raw_club = str(row.get("club_name", "")).strip()
        raw_gender = str(row.get("gender", "REVIEW_NEEDED")).strip() or "REVIEW_NEEDED"
        raw_age = str(row.get("age_group", "REVIEW_NEEDED")).strip() or "REVIEW_NEEDED"
        raw_events = str(row.get("events", "")).strip()
        selected_events = [e.strip() for e in raw_events.split(",") if e.strip()]

        age_opts = AGE_GROUP_OPTIONS if raw_age in AGE_GROUP_OPTIONS else [raw_age] + AGE_GROUP_OPTIONS
        gender_opts = GENDER_OPTIONS if raw_gender in GENDER_OPTIONS else [raw_gender] + GENDER_OPTIONS
        event_opts = list(dict.fromkeys(EVENT_OPTIONS + selected_events))

        with st.container(border=True):
            hdr_col, del_col = st.columns([6, 1])
            with hdr_col:
                st.markdown(f"#### #{idx + 1} — {raw_name}")
            with del_col:
                if st.button("Remove", key=f"del_swimmer_{idx}", use_container_width=True):
                    delete_idx = idx

            c1, c2 = st.columns(2)
            with c1:
                new_name = st.text_input(
                    "Swimmer Name",
                    value=str(row.get("name", "")),
                    key=f"name_{idx}",
                )
            with c2:
                new_club = st.text_input(
                    "Club Name",
                    value=raw_club,
                    key=f"club_{idx}",
                )

            c3, c4 = st.columns(2)
            with c3:
                new_gender = st.selectbox(
                    "Gender",
                    options=gender_opts,
                    index=gender_opts.index(raw_gender),
                    key=f"gender_{idx}",
                )
            with c4:
                new_age = st.selectbox(
                    "Age Group",
                    options=age_opts,
                    index=age_opts.index(raw_age),
                    key=f"age_{idx}",
                )

            new_events = st.multiselect(
                "Events",
                options=event_opts,
                default=selected_events,
                key=f"events_{idx}",
            )

            updated_rows.append(
                {
                    "club_name": new_club.strip(),
                    "name": new_name.strip(),
                    "gender": new_gender,
                    "age_group": new_age,
                    "events": ", ".join(new_events),
                }
            )

    if delete_idx is not None:
        remaining = [r for i, r in enumerate(updated_rows) if i != delete_idx]
        st.session_state.draft_df = pd.DataFrame(remaining)
        st.rerun()

    st.session_state.draft_df = pd.DataFrame(updated_rows)

    if st.button("Confirm & Save Swimmers", type="primary", use_container_width=True):
        records = [
            r
            for r in updated_rows
            if r.get("name", "").strip() or r.get("club_name", "").strip()
        ]
        pending_hash = st.session_state.get("pending_hash")
        if sb is not None:
            try:
                sb_save_swimmers(sb, records, pending_hash)
                st.session_state.saved_swimmers = sb_load_swimmers(sb)
            except Exception as exc:
                st.error(f"Could not save to Supabase: {exc}")
                st.stop()
        else:
            st.session_state.saved_swimmers.extend(records)
        if pending_hash:
            st.session_state.upload_hashes.add(pending_hash)
        st.session_state.step = 3
        st.rerun()

elif step == 3:
    st.subheader("3. Generate Heats")
    col1, col2 = st.columns(2)
    with col1:
        if st.button("← Upload More Entries", use_container_width=True):
            st.session_state.step = 1
            st.rerun()
    with col2:
        if st.button(
            f"Generate Heats ({len(st.session_state.saved_swimmers)} Swimmers)",
            type="primary",
            use_container_width=True,
        ):
            st.session_state.heats = generate_heats(st.session_state.saved_swimmers, MAX_LANES)
            st.rerun()

    heats = st.session_state.heats
    if heats:
        for heat in heats:
            with st.container(border=True):
                st.markdown(
                    f"**{heat['event']} — {heat['age_group']} {heat['gender']}**  "
                    f"`Heat {heat['heat_number']} of {heat['total_heats']}`"
                )
                st.dataframe(
                    pd.DataFrame(heat["lanes"]).rename(
                        columns={"lane": "Lane", "name": "Swimmer Name", "club_name": "Club"}
                    ),
                    hide_index=True,
                    use_container_width=True,
                )

        if st.button("Next: Download Official PDF", type="primary", use_container_width=True):
            st.session_state.step = 4
            st.rerun()

elif step == 4:
    st.subheader("4. Download Official Heat Sheet PDF")
    if st.button("← Back to Heats"):
        st.session_state.step = 3
        st.rerun()

    pdf_bytes = build_heat_sheet_pdf(st.session_state.heats)
    st.download_button(
        label="Download Heat Sheet PDF",
        data=pdf_bytes,
        file_name="imc-swimming-competition-2026-heat-sheet.pdf",
        mime="application/pdf",
        type="primary",
        use_container_width=True,
    )

    st.divider()
    if st.button("Next: Enter & Save Results", use_container_width=True):
        st.session_state.step = 5
        st.rerun()

elif step == 5:
    st.subheader("5. Enter & Save Results")
    if st.button("← Back to PDF"):
        st.session_state.step = 4
        st.rerun()

    heats = st.session_state.heats
    if not heats:
        st.info("No heats generated yet.")
    else:
        labels = [
            f"{h['event']} — {h['age_group']} {h['gender']} (Heat {h['heat_number']}/{h['total_heats']})"
            for h in heats
        ]
        selected_idx = st.selectbox("Choose Heat", range(len(heats)), format_func=lambda i: labels[i])
        active = heats[selected_idx]

        rows = []
        for l in active["lanes"]:
            prev = st.session_state.results.get(f"{active['id']}::{l['lane']}", {})
            rows.append(
                {
                    "Lane": l["lane"],
                    "Swimmer": l["name"],
                    "Club": l["club_name"],
                    "Time": prev.get("time", ""),
                    "DQ": prev.get("dq", False),
                }
            )
        res_df = st.data_editor(
            pd.DataFrame(rows),
            hide_index=True,
            disabled=["Lane", "Swimmer", "Club"],
            use_container_width=True,
        )
        if st.button("Save Heat Results", type="primary", use_container_width=True):
            for _, r in res_df.iterrows():
                st.session_state.results[f"{active['id']}::{r['Lane']}"] = {
                    "time": str(r["Time"]),
                    "dq": bool(r["DQ"]),
                }
            st.success(f"Saved results for {labels[selected_idx]}!")
