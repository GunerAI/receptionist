#!/usr/bin/env python3
# streamlit run app.py
import os
import json
import re
import datetime as dt
from typing import Any, Dict, List, Optional, Tuple
from pathlib import Path
import uuid

import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError
from openai import OpenAI  # pip install openai>=1.40
from zoneinfo import ZoneInfo
from langsmith import traceable

# ─────────────────────────────────────────────────────────────────────────────
# Config / Secrets (prefer env vars; fall back to st.secrets)
# ─────────────────────────────────────────────────────────────────────────────
def _get_secret(key: str, env: str, default: Optional[str] = None) -> Optional[str]:
    v = os.getenv(env)
    if v:
        return v
    try:
        return st.secrets.get(key, default)
    except StreamlitSecretNotFoundError:
        return default

ADMIN_USER = _get_secret("ADMIN_USER", "ADMIN_USER")
ADMIN_PASS = _get_secret("ADMIN_PASS", "ADMIN_PASS")
if not ADMIN_USER or not ADMIN_PASS:
    st.error("Missing admin credentials. Set ADMIN_USER and ADMIN_PASS via environment or .streamlit/secrets.toml")
    st.stop()

OPENAI_API_KEY = _get_secret("OPENAI_API_KEY", "OPENAI_API_KEY", "")
# Default to the assignment’s required model
OPENAI_MODEL   = _get_secret("OPENAI_MODEL", "OPENAI_MODEL", "gpt-5-chat-latest")

TIME_FMT = "%H:%M"
DATE_FMT = "%Y-%m-%d"

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)
BUSINESS_FILE = DATA_DIR / "business.json"
SERVICES_FILE = DATA_DIR / "services.json"
APPTS_FILE    = DATA_DIR / "appointments.json"
CONVOS_FILE   = DATA_DIR / "conversations.json"

# ─────────────────────────────────────────────────────────────────────────────
# Page
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(page_title="Salon Scheduler", page_icon="💇", layout="wide")

# Fail fast if API key missing (we need it for LLM-crafted wording)
if not OPENAI_API_KEY:
    st.error("Missing OPENAI_API_KEY. Set it in environment or .streamlit/secrets.toml")
    st.stop()

client = OpenAI(api_key=OPENAI_API_KEY)

# ─────────────────────────────────────────────────────────────────────────────
# Defaults (NO DB; JSON files only)
# ─────────────────────────────────────────────────────────────────────────────
DEFAULT_BUSINESS = {
    "name": "Edge & Fade Studio",
    "phone": "+1 (555) 010-2025",
    "email": "hello@edgefade.example",
    "address": "123 Main St, Greensboro, NC",
    "working_hours": {
        "0": None,  # Mon
        "1": {"open": "10:00", "close": "18:00"},
        "2": {"open": "10:00", "close": "18:00"},
        "3": {"open": "10:00", "close": "18:00"},
        "4": {"open": "10:00", "close": "18:00"},
        "5": {"open": "10:00", "close": "16:00"},
        "6": None,  # Sun
    },
    "timezone": "America/New_York",
    "policies": "Please arrive 5 minutes early. 24h cancellation notice.",
    "currency": "USD",
}

DEFAULT_SERVICES: List[Dict[str, Any]] = [
    {"id": "cut-basic",    "name": "Basic Haircut", "duration_min": 30, "price_usd": 30.0},
    {"id": "cut-skinfade", "name": "Skin Fade",     "duration_min": 45, "price_usd": 45.0},
    {"id": "cut-beard",    "name": "Beard Trim",    "duration_min": 20, "price_usd": 20.0},
    {"id": "color-partial","name": "Partial Color", "duration_min": 60, "price_usd": 85.0},
    {"id": "color-full",   "name": "Full Color",    "duration_min": 90, "price_usd": 120.0},
]

# ─────────────────────────────────────────────────────────────────────────────
# JSON Persistence Helpers
# ─────────────────────────────────────────────────────────────────────────────
def _read_json(path: Path, default):
    if path.exists():
        try:
            with path.open("r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return default
    return default

def _write_json(path: Path, data):
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

def load_business() -> Dict[str, Any]:
    return _read_json(BUSINESS_FILE, DEFAULT_BUSINESS)

def save_business(data: Dict[str, Any]):
    _write_json(BUSINESS_FILE, data)

def load_services() -> List[Dict[str, Any]]:
    return _read_json(SERVICES_FILE, DEFAULT_SERVICES)

def save_services(data: List[Dict[str, Any]]):
    _write_json(SERVICES_FILE, data)

def load_appts() -> Dict[str, List[Dict[str, Any]]]:
    return _read_json(APPTS_FILE, {})

def save_appts(data: Dict[str, List[Dict[str, Any]]]):
    _write_json(APPTS_FILE, data)

# Conversations (keep last 10)
def load_conversations() -> List[Dict[str, Any]]:
    convos = _read_json(CONVOS_FILE, [])
    for c in convos:
        c.setdefault("started_at", c.get("updated_at", dt.datetime.now().isoformat()))
        c.setdefault("messages", [])
    convos.sort(key=lambda x: x.get("updated_at", ""), reverse=True)
    return convos

def save_conversations(convos: List[Dict[str, Any]]):
    convos.sort(key=lambda x: x.get("updated_at", ""), reverse=True)
    convos = convos[:10]
    _write_json(CONVOS_FILE, convos)

def start_new_conversation() -> str:
    conv_id = str(uuid.uuid4())
    now = dt.datetime.now().isoformat(timespec="seconds")
    conv = {"id": conv_id, "started_at": now, "updated_at": now, "messages": []}
    convos = load_conversations()
    convos.insert(0, conv)
    save_conversations(convos)
    return conv_id

def append_conversation_message(conv_id: str, role: str, content: str):
    convos = load_conversations()
    for c in convos:
        if c["id"] == conv_id:
            c["messages"].append({"role": role, "content": content, "ts": dt.datetime.now().isoformat(timespec="seconds")})
            c["updated_at"] = dt.datetime.now().isoformat(timespec="seconds")
            break
    else:
        c = {
            "id": conv_id,
            "started_at": dt.datetime.now().isoformat(timespec="seconds"),
            "updated_at": dt.datetime.now().isoformat(timespec="seconds"),
            "messages": [{"role": role, "content": content, "ts": dt.datetime.now().isoformat(timespec="seconds")}],
        }
        convos.insert(0, c)
    save_conversations(convos)

# ─────────────────────────────────────────────────────────────────────────────
# Utility
# ─────────────────────────────────────────────────────────────────────────────
def parse_hhmm(s: str) -> dt.time:
    return dt.datetime.strptime(s, TIME_FMT).time()

def add_minutes(t: dt.time, mins: int) -> dt.time:
    d = dt.datetime.combine(dt.date.today(), t) + dt.timedelta(minutes=mins)
    return d.time()

def valid_email(s: str) -> bool:
    return bool(re.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", s.strip()))

def valid_phone(s: str) -> bool:
    return bool(re.match(r"^[\+\d\-\s\(\)]{7,20}$", s.strip()))

def weekday_hours(business: Dict[str, Any], day: dt.date) -> Optional[Dict[str, str]]:
    wh_map = business.get("working_hours", {})
    return wh_map.get(str(day.weekday()))

def booked_blocks(appts: Dict[str, Any], date_str: str) -> List[Dict[str, Any]]:
    return appts.get(date_str, [])

def is_free(appts: Dict[str, Any], date_str: str, start: dt.time, end: dt.time) -> bool:
    for b in booked_blocks(appts, date_str):
        b_start = parse_hhmm(b["start"]); b_end = parse_hhmm(b["end"])
        if start < b_end and end > b_start:
            return False
    return True

# ─────────────────────────────────────────────────────────────────────────────
# Tools (Business Logic) — traced
# ─────────────────────────────────────────────────────────────────────────────
@traceable(name="tool_get_business_info", run_type="tool")
def tool_get_business_info(_: Dict[str, Any]) -> Dict[str, Any]:
    return load_business()

@traceable(name="tool_get_services", run_type="tool")
def tool_get_services(_: Dict[str, Any]) -> Dict[str, Any]:
    business = load_business()
    services = load_services()
    return {"services": services, "currency": business.get("currency", "USD")}

@traceable(name="tool_check_availability", run_type="tool")
def tool_check_availability(args: Dict[str, Any]) -> Dict[str, Any]:
    business = load_business()
    services = load_services()
    appts = load_appts()

    date_str = args.get("date")
    if not date_str:
        return {"error": "date is required (YYYY-MM-DD)"}
    try:
        day = dt.datetime.strptime(date_str, DATE_FMT).date()
    except Exception:
        return {"error": "invalid date format (YYYY-MM-DD)"}

    wh = weekday_hours(business, day)
    if not wh:
        return {"slots": [], "note": "Closed on this day."}

    slot_size = int(args.get("slot_size_min", 15))
    service_ids = args.get("service_ids") or []
    id_to_svc = {s["id"]: s for s in services}
    total_minutes = sum(id_to_svc.get(sid, {"duration_min": 30})["duration_min"] for sid in service_ids) or 30

    open_t = parse_hhmm(wh["open"]); close_t = parse_hhmm(wh["close"])
    slots = []
    cursor = open_t
    while add_minutes(cursor, total_minutes) <= close_t:
        end_t = add_minutes(cursor, total_minutes)
        if is_free(appts, date_str, cursor, end_t):
            slots.append({"start": cursor.strftime(TIME_FMT), "end": end_t.strftime(TIME_FMT)})
        cursor = add_minutes(cursor, slot_size)

    return {"slots": slots, "duration_min": total_minutes}

@traceable(name="tool_book_appointment", run_type="tool")
def tool_book_appointment(args: Dict[str, Any]) -> Dict[str, Any]:
    business = load_business()
    services = load_services()
    appts = load_appts()

    required = ["date", "start", "services", "name", "phone", "email"]
    missing = [k for k in required if not args.get(k)]
    if missing:
        return {"error": f"Missing fields: {', '.join(missing)}"}

    date_str = args["date"]
    try:
        day = dt.datetime.strptime(date_str, DATE_FMT).date()
    except Exception:
        return {"error": "invalid date format (YYYY-MM-DD)"}

    if not valid_phone(args["phone"]):  return {"error": "invalid phone format"}
    if not valid_email(args["email"]):  return {"error": "invalid email format"}

    wh = weekday_hours(business, day)
    if not wh: return {"error": "Cannot book: business closed that day"}

    id_to_svc = {s["id"]: s for s in services}

    durations = []
    total_price = 0.0
    chosen_names = []
    for sid in args["services"]:
        svc = id_to_svc.get(sid)
        if not svc:
            return {"error": f"Unknown service: {sid}"}
        durations.append(int(svc.get("duration_min", 30)))
        price_val = svc.get("price", svc.get("price_usd", 0.0))
        try:
            total_price += float(price_val)
        except Exception:
            pass
        chosen_names.append(svc.get("name", sid))
    total_minutes = sum(durations) or 30

    start_t = parse_hhmm(args["start"])
    end_t = add_minutes(start_t, total_minutes)

    if start_t < parse_hhmm(wh["open"]) or end_t > parse_hhmm(wh["close"]):
        return {"error": "Selected time is outside business hours"}
    if not is_free(appts, date_str, start_t, end_t):
        return {"error": "Time slot is no longer available"}

    # generate appointment id sequentially for the day
    day_list = appts.setdefault(date_str, [])
    appt_num = len(day_list) + 1
    appt_id = f"APT-{day.strftime('%Y%m%d')}-{appt_num:03d}"

    appt = {
        "id": appt_id,
        "start": start_t.strftime(TIME_FMT),
        "end": end_t.strftime(TIME_FMT),
        "name": args["name"].strip(),
        "phone": args["phone"].strip(),
        "email": args["email"].strip(),
        "services": args["services"],
        "created_at": dt.datetime.now().isoformat(timespec="seconds"),
        "total_price": round(total_price, 2),
        "currency": business.get("currency", "USD"),
        "duration_min": total_minutes,
        "service_names": chosen_names,
    }
    day_list.append(appt)
    day_list.sort(key=lambda x: x["start"])
    save_appts(appts)
    return {"ok": True, "appointment": appt}

# ─────────────────────────────────────────────────────────────────────────────
# Prompt (policy; LLM will only craft wording, not call tools)
# ─────────────────────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are a helpful hair salon booking assistant for Edge & Fade Studio.

TOOLS:
- get_business_info: address, hours, policies, timezone, currency.
- get_services: list services, durations, prices (and currency).
- check_availability: given a date (YYYY-MM-DD) and service_ids, return time slots for the total duration.
- book_appointment: book after confirming all details.

POLICY:
- First collect a specific service name. Do not proceed until a service is provided.
- When asking for the date, REQUIRE the format MM/DD (e.g., 10/14). Do NOT accept 'tomorrow', weekdays, or parts of day.
- After receiving MM/DD, convert to YYYY-MM-DD using the salon timezone and current year, then call check_availability.
- List 2–6 available slots; if closed or none available, say so and ask for another MM/DD.
- Then collect time (HH:MM 24-hour), and contact info (name → phone → email, validating phone/email).
- Finally call book_appointment and summarize with date, time, services, duration, total with currency, and appointment ID.
- Be concise, friendly, and proactive.
"""

# ─────────────────────────────────────────────────────────────────────────────
# Deterministic Client Flow Helpers (strict gating)
# ─────────────────────────────────────────────────────────────────────────────
def _normalize(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip().lower()

def _match_services_from_text(user_text: str, services: List[Dict[str, Any]]) -> Tuple[List[str], List[str]]:
    """
    Returns (matched_ids, matched_names) by substring matching against service names and IDs.
    """
    text = _normalize(user_text)
    if not text:
        return [], []

    name_to_id = {}
    id_to_name = {}
    for s in services:
        sid = s.get("id", "")
        name = s.get("name", "")
        if sid and name:
            id_to_name[sid] = name
            name_to_id[_normalize(name)] = sid
            name_to_id[sid.lower()] = sid  # allow id mention

    hits = []
    for nrm_name, sid in name_to_id.items():
        if nrm_name and nrm_name in text and sid not in hits:
            hits.append(sid)

    return hits, [id_to_name[sid] for sid in hits]

def _render_service_list_message() -> str:
    business = load_business()
    currency = business.get("currency", "USD")
    services = load_services()
    lines = ["Here are our services:"]
    for s in services:
        price = s.get("price", s.get("price_usd", 0))
        dur = s.get("duration_min", 0)
        lines.append(f"• {s['name']} — {price} {currency} ({dur} min)")
    lines.append("")
    lines.append("You can choose more than one. Example: **Basic Haircut + Beard Trim**.")
    return "\n".join(lines)

_MMDD_RE = re.compile(r"^\s*(\d{1,2})/(\d{1,2})\s*$")

def _parse_mmdd_to_iso(mmdd: str) -> Optional[str]:
    """Accept only MM/DD, return YYYY-MM-DD using the salon timezone and current year."""
    m = _MMDD_RE.match(mmdd or "")
    if not m:
        return None
    month = int(m.group(1))
    day = int(m.group(2))
    biz = load_business()
    tz = biz.get("timezone", "America/New_York")
    now = dt.datetime.now(ZoneInfo(tz))
    year = now.year
    try:
        d = dt.date(year, month, day)
    except ValueError:
        return None
    return d.strftime("%Y-%m-%d")

_HHMM_RE = re.compile(r"^\s*(\d{1,2}):(\d{2})\s*$")

def _is_valid_hhmm(hhmm: str) -> bool:
    m = _HHMM_RE.match(hhmm or "")
    if not m:
        return False
    h = int(m.group(1)); mi = int(m.group(2))
    return 0 <= h <= 23 and 0 <= mi <= 59

def _list_slots_markdown(date_iso: str, slots: List[Dict[str, str]]) -> str:
    md = dt.datetime.strptime(date_iso, "%Y-%m-%d").strftime("%m/%d")
    lines = [f"Available time slots for **{md}**:"]
    for s in slots[:12]:
        lines.append(f"- {s['start']}")
    lines.append("")
    lines.append("Please type your preferred **start time** in **HH:MM** (24-hour).")
    return "\n".join(lines)

def _nice_services(names: List[str]) -> str:
    return ", ".join(names) if names else "selected services"

# NEW: compute totals for a set of services
def _compute_totals(service_ids: List[str]) -> Tuple[int, float, List[str], str]:
    services = load_services()
    biz = load_business()
    currency = biz.get("currency", "USD")
    id_to_svc = {s["id"]: s for s in services}
    total_min = 0
    total_price = 0.0
    names = []
    for sid in service_ids:
        svc = id_to_svc.get(sid)
        if not svc:
            continue
        total_min += int(svc.get("duration_min", 0))
        try:
            total_price += float(svc.get("price", svc.get("price_usd", 0.0)))
        except Exception:
            pass
        names.append(svc.get("name", sid))
    return total_min, round(total_price, 2), names, currency

def _context_date_line() -> str:
    biz = load_business()
    tz = biz.get("timezone", "America/New_York")
    now = dt.datetime.now(ZoneInfo(tz))
    return (
        f"Context: Today is {now:%Y-%m-%d} and local time is {now:%H:%M} in timezone {tz}. "
        "Dates must be provided as MM/DD."
    )

# ─────────────────────────────────────────────────────────────────────────────
# LLM helper — crafts the assistant wording only — traced
# ─────────────────────────────────────────────────────────────────────────────
@traceable(name="llm_say")
def _llm_say(
    phase: str,
    user_input: str,
    policy_hint: str,
    tool_context: Dict[str, Any],
    fallback_text: str,
    temperature: float = 0.6,
    max_tokens: int = 300,
) -> str:
    try:
        sys = (
            SYSTEM_PROMPT
            + "\n\n"
            + _context_date_line()
            + "\n\nTone & Style: Warm, helpful, a touch of playful humor. Be concise. "
              "Follow the POLICY strictly. Never invent services/slots/prices. "
              "If 'verbatim_md' is provided in the Tool Context, include it verbatim (unchanged)."
        )

        tool_ctx_json = json.dumps(tool_context, ensure_ascii=False)
        usr = (
            f"PHASE: {phase}\n\n"
            f"USER_INPUT:\n{user_input}\n\n"
            f"POLICY_HINT:\n{policy_hint}\n\n"
            f"TOOL_CONTEXT_JSON:\n{tool_ctx_json}\n\n"
            "Write ONE assistant message that moves the flow forward according to POLICY_HINT.\n"
            "- If this is a validation issue, apologize briefly and ask exactly for the right format.\n"
            "- If 'verbatim_md' is present, add a friendly intro/outro but include that markdown exactly as-is.\n"
            "- Keep it under ~120 words."
        )

        resp = client.chat.completions.create(
            model=OPENAI_MODEL or "gpt-5-chat-latest",
            messages=[{"role": "system", "content": sys}, {"role": "user", "content": usr}],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return (resp.choices[0].message.content or "").strip()
    except Exception:
        return fallback_text

# ─────────────────────────────────────────────────────────────────────────────
# Admin UI (Settings only)
# ─────────────────────────────────────────────────────────────────────────────
def render_admin_settings():
    st.title("🛠️ Admin Settings")
    business = load_business()

    # Top bar with Exit Admin
    c_exit, c_sp = st.columns([1, 5])
    with c_exit:
        if st.button("⬅️ Exit Admin", use_container_width=True):
            st.session_state.admin_mode = False
            st.rerun()

    st.markdown("### Business Information & Hours")
    c1, c2 = st.columns(2)
    with c1:
        business["name"]   = st.text_input("Business Name", value=business.get("name", ""))
        business["phone"]  = st.text_input("Phone", value=business.get("phone", ""))
        business["email"]  = st.text_input("Email", value=business.get("email", ""))
    with c2:
        business["address"]  = st.text_input("Address", value=business.get("address", ""))
        business["timezone"] = st.text_input("Timezone", value=business.get("timezone", "America/New_York"))
        business["policies"] = st.text_area("Policies", value=business.get("policies", ""), height=80)
        business["currency"] = st.text_input("Currency (e.g., USD, EUR, TRY)", value=business.get("currency", "USD"))

    st.markdown("#### Working Hours")
    WH = business.get("working_hours", {})
    weekday_labels = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    new_WH = {}
    for i, label in enumerate(weekday_labels):
        row = st.container(border=True)
        with row:
            cols = st.columns([1, 1, 1, 1])
            with cols[0]:
                st.caption(label)
            is_open = st.checkbox(
                f"{label} open?",
                value=WH.get(str(i)) is not None,
                key=f"open_{i}"
            )
            if is_open:
                with cols[1]:
                    open_time = st.text_input(
                        "Open",
                        value=(WH.get(str(i)) or {"open": "10:00"}).get("open", "10:00"),
                        key=f"open_t_{i}"
                    )
                with cols[2]:
                    close_time = st.text_input(
                        "Close",
                        value=(WH.get(str(i)) or {"close": "18:00"}).get("close", "18:00"),
                        key=f"close_t_{i}"
                    )
                new_WH[str(i)] = {"open": open_time, "close": close_time}
            else:
                new_WH[str(i)] = None
    business["working_hours"] = new_WH

    if st.button("Save Business Settings", type="primary"):
        save_business(business)
        st.success("Business info saved.")

    st.markdown("---")
    st.markdown("### Services")
    services = load_services()

    for idx, svc in enumerate(services):
        with st.container(border=True):
            c1, c2, c3, c4 = st.columns([2, 3, 2, 2])
            with c1: svc["id"] = st.text_input("ID", value=svc["id"], key=f"svc_id_{idx}")
            with c2: svc["name"] = st.text_input("Name", value=svc["name"], key=f"svc_name_{idx}")
            with c3: svc["duration_min"] = st.number_input("Duration (min)", min_value=5, max_value=600,
                                                           value=int(svc["duration_min"]), step=5, key=f"svc_dur_{idx}")
            with c4: svc["price_usd"] = st.number_input("Price", min_value=0.0,
                                                        value=float(svc.get("price", svc.get("price_usd", 0.0))),
                                                        step=1.0, key=f"svc_price_{idx}")
        services[idx] = svc

    with st.expander("➕ Add a new service"):
        new_id = st.text_input("New ID", key="new_id")
        new_name = st.text_input("New Name", key="new_name")
        new_dur = st.number_input("New Duration (min)", min_value=5, max_value=600, value=30, step=5, key="new_dur")
        new_price = st.number_input("New Price", min_value=0.0, value=30.0, step=1.0, key="new_price")
        if st.button("Add Service"):
            if new_id and new_name:
                services.append({"id": new_id, "name": new_name, "duration_min": int(new_dur), "price_usd": float(new_price)})
                save_services(services)
                st.success(f"Service '{new_name}' added.")
            else:
                st.error("Please provide ID and Name.")

    if st.button("Save Services"):
        save_services(services)
        st.success("Services saved.")

    st.markdown("---")
    st.markdown("### Appointments & Weekly Schedule")
    appts = load_appts()
    today = dt.date.today()
    monday = today - dt.timedelta(days=today.weekday())
    week_start = st.date_input("Week starting (Monday)", value=monday)
    if week_start.weekday() != 0:
        week_start = week_start - dt.timedelta(days=week_start.weekday())

    for d in range(7):
        day = week_start + dt.timedelta(days=d)
        date_str = day.strftime(DATE_FMT)
        with st.container(border=True):
            st.write(f"**{day.strftime('%a %Y-%m-%d')}**")
            day_appts = appts.get(date_str, [])
            if not day_appts:
                st.caption("No appointments.")
            else:
                for a in day_appts:
                    names = a.get("service_names", a.get("services", []))
                    if isinstance(names, list):
                        names_disp = ", ".join(names)
                    else:
                        names_disp = str(names)
                    total = a.get("total_price", "")
                    currency = a.get("currency", "")
                    st.write(
                        f"• {a['start']}–{a['end']} | {a['name']} | {names_disp} | {a['phone']} | {a['email']} "
                        f"| {total} {currency} | #{a.get('id','')}"
                    )

    st.markdown("---")
    st.markdown("### Last 10 Conversations (Admin Only)")
    convos = load_conversations()
    if not convos:
        st.caption("No conversations yet.")
    else:
        for i, c in enumerate(convos):
            with st.expander(f"#{i+1} • Started: {c.get('started_at','?')} • Updated: {c.get('updated_at','?')}", expanded=False):
                msgs = c.get("messages", [])
                if not msgs:
                    st.caption("_Empty conversation_")
                else:
                    for m in msgs:
                        role = m.get("role", "assistant"); ts = m.get("ts", ""); content = m.get("content", "")
                        st.write(f"**{role}**  ·  {ts}")
                        st.code(content)

# ─────────────────────────────────────────────────────────────────────────────
# Client Chat (Strict flow; multi-service confirm/edit)
# ─────────────────────────────────────────────────────────────────────────────
def render_client_chat():
    st.title("💬 Edge & Fade Studio — Client Chat")
    st.caption("We’ll book step by step: services → date (MM/DD) → time (HH:MM) → contact → confirm.")

    # Init session state (client only)
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "You are now connected to Edge & Fade Studio’s booking assistant."}
        ]
    if "chat_log" not in st.session_state:
        greet_md = _render_service_list_message()
        greet_text = _llm_say(
            phase="greet",
            user_input="",
            policy_hint="Greet and ask the user to choose one or more services by name; include the service list markdown verbatim.",
            tool_context={"verbatim_md": greet_md},
            fallback_text="Hi! I can help you book a visit. Which services would you like today?\n\n" + greet_md,
        )
        st.session_state.chat_log = [{"role": "assistant", "content": greet_text}]
        # create a new conversation record
        st.session_state.current_conv_id = start_new_conversation()
        append_conversation_message(st.session_state.current_conv_id, "assistant", greet_text)

    # Working state
    st.session_state.setdefault("booking_phase", "collect_service")
    st.session_state.setdefault("service_editing", False)  # in the "add/remove, reply 'done'" loop
    st.session_state.setdefault("selected_total_minutes", 0)
    st.session_state.setdefault("selected_total_price", 0.0)
    st.session_state.setdefault("selected_service_ids", [])
    st.session_state.setdefault("selected_service_names", [])
    st.session_state.setdefault("selected_date_iso", None)
    st.session_state.setdefault("selected_start_time", None)
    st.session_state.setdefault("last_slots", [])
    st.session_state.setdefault("contact_step", None)  # None|name|phone|email
    st.session_state.setdefault("contact", {"name": "", "phone": "", "email": ""})
    st.session_state.setdefault("conversation_closed", False)

    # Render transcript
    for m in st.session_state.chat_log:
        with st.chat_message(m["role"] if m["role"] in ("user", "assistant") else "assistant"):
            st.markdown(m["content"])

    if st.session_state.get("conversation_closed", False):
        st.info("This conversation is closed. Please refresh the page to start a new chat.")
        return

    # Input bar
    user_input = st.chat_input("Type your message...")
    if not user_input:
        return

    # Persist user turn
    st.session_state.chat_log.append({"role": "user", "content": user_input})
    st.session_state.messages.append({"role": "user", "content": user_input})
    append_conversation_message(st.session_state.current_conv_id, "user", user_input)

    # ────────────────────────── PHASE 1: COLLECT SERVICE ──────────────────────────
    if st.session_state.booking_phase == "collect_service":
        services = load_services()
        matched_ids, matched_names = _match_services_from_text(user_input, services)

        if not matched_ids:
            # Ask again & re-list using LLM
            service_md = _render_service_list_message()
            ask_again = _llm_say(
                phase="collect_service",
                user_input=user_input,
                policy_hint="User didn't give a valid service. Ask them to choose by exact name(s); include the list markdown verbatim.",
                tool_context={"verbatim_md": service_md},
                fallback_text="I didn't catch a specific service. Please choose from the options below by typing their names exactly.\n\n" + service_md,
            )
            st.session_state.chat_log.append({"role": "assistant", "content": ask_again})
            st.session_state.messages.append({"role": "assistant", "content": ask_again})
            append_conversation_message(st.session_state.current_conv_id, "assistant", ask_again)
            st.rerun()

        # Accept ALL matches and ask user to confirm/edit until 'done'
        st.session_state.selected_service_ids = list(dict.fromkeys(matched_ids))  # de-dupe, keep order
        st.session_state.selected_service_names = matched_names

        found_str = ", ".join(st.session_state.selected_service_names)
        confirm_text = _llm_say(
            phase="collect_service",
            user_input=user_input,
            policy_hint=(
                "You parsed multiple services. Show them as found and ask: "
                "“I found: <list>. Add/remove anything? Reply ‘done’ when finished.” "
                "Explain they can type service names or 'remove <name>'."
            ),
            tool_context={"found": st.session_state.selected_service_names},
            fallback_text=f"I found: {found_str}. Add/remove anything? Reply ‘done’ when finished."
        )
        st.session_state.chat_log.append({"role": "assistant", "content": confirm_text})
        st.session_state.messages.append({"role": "assistant", "content": confirm_text})
        append_conversation_message(st.session_state.current_conv_id, "assistant", confirm_text)

        st.session_state.booking_phase = "confirm_services"
        st.session_state.service_editing = True
        st.rerun()

    # ────────────────────────── PHASE 1b: CONFIRM/EDIT SERVICES ──────────────────
    elif st.session_state.booking_phase == "confirm_services":
        text = _normalize(user_input)
        services = load_services()

        # If user is done
        if text in ("done", "done.", "finished", "finish", "no", "that's all", "thats all"):
            if not st.session_state.selected_service_ids:
                # must have at least one
                service_md = _render_service_list_message()
                ask_again = _llm_say(
                    phase="collect_service",
                    user_input=user_input,
                    policy_hint="No services selected. Ask them to choose again; include the list markdown verbatim.",
                    tool_context={"verbatim_md": service_md},
                    fallback_text="Please choose at least one service.\n\n" + service_md,
                )
                st.session_state.chat_log.append({"role": "assistant", "content": ask_again})
                st.session_state.messages.append({"role": "assistant", "content": ask_again})
                append_conversation_message(st.session_state.current_conv_id, "assistant", ask_again)
                st.session_state.booking_phase = "collect_service"
                st.session_state.service_editing = False
                st.rerun()

            # Compute totals now (used before offering slots)
            mins, price, names, currency = _compute_totals(st.session_state.selected_service_ids)
            st.session_state.selected_total_minutes = mins
            st.session_state.selected_total_price = price
            st.session_state.selected_service_names = names

            # Move to date
            summary = f"Great — {', '.join(names)}. Total: {mins} min, {price} {currency}."
            prompt_for_date = _llm_say(
                phase="collect_date",
                user_input=user_input,
                policy_hint="Acknowledge the final service list and ask for a date in MM/DD strictly.",
                tool_context={"summary": summary, "chosen_services": names, "totals": {"min": mins, "price": price, "currency": currency}},
                fallback_text=summary + "\n\nPlease enter your preferred date in **MM/DD** (e.g., **10/14**).",
            )
            st.session_state.chat_log.append({"role": "assistant", "content": prompt_for_date})
            st.session_state.messages.append({"role": "assistant", "content": prompt_for_date})
            append_conversation_message(st.session_state.current_conv_id, "assistant", prompt_for_date)
            st.session_state.booking_phase = "collect_date"
            st.session_state.service_editing = False
            st.rerun()

        # Otherwise, treat message as add/remove intent
        to_ids, to_names = _match_services_from_text(user_input, services)
        if not to_ids:
            # no recognizable service; reprint current list & instructions
            found_str = ", ".join(st.session_state.selected_service_names) or "(none yet)"
            again = _llm_say(
                phase="collect_service",
                user_input=user_input,
                policy_hint="Could not parse a service; restate current list and repeat instructions to add/remove, or reply 'done'.",
                tool_context={"current": st.session_state.selected_service_names},
                fallback_text=f"Current: {found_str}. Add/remove anything? Or reply ‘done’.",
            )
            st.session_state.chat_log.append({"role": "assistant", "content": again})
            st.session_state.messages.append({"role": "assistant", "content": again})
            append_conversation_message(st.session_state.current_conv_id, "assistant", again)
            st.rerun()

        if "remove" in text or "delete" in text:
            # remove any matched
            existing = [sid for sid in st.session_state.selected_service_ids if sid not in to_ids]
            st.session_state.selected_service_ids = existing
        else:
            # add matched (de-dupe, preserve order)
            existing = list(st.session_state.selected_service_ids)
            for sid in to_ids:
                if sid not in existing:
                    existing.append(sid)
            st.session_state.selected_service_ids = existing

        # Refresh names & echo state
        _, _, names, _ = _compute_totals(st.session_state.selected_service_ids)
        st.session_state.selected_service_names = names
        found_str = ", ".join(names) or "(none)"
        echo = _llm_say(
            phase="collect_service",
            user_input=user_input,
            policy_hint="Reflect updated list and remind 'done' to proceed.",
            tool_context={"updated": names},
            fallback_text=f"Updated: {found_str}. Add/remove anything? Reply ‘done’ when finished.",
        )
        st.session_state.chat_log.append({"role": "assistant", "content": echo})
        st.session_state.messages.append({"role": "assistant", "content": echo})
        append_conversation_message(st.session_state.current_conv_id, "assistant", echo)
        st.rerun()

    # ────────────────────────── PHASE 2: COLLECT DATE (MM/DD only) ─────────────────
    elif st.session_state.booking_phase == "collect_date":
        iso_date = _parse_mmdd_to_iso(user_input)
        if not iso_date:
            msg = _llm_say(
                phase="collect_date",
                user_input=user_input,
                policy_hint="User gave an invalid date; ask again for MM/DD with a short example. Be friendly and brief.",
                tool_context={"validation_error": "invalid_mmdd"},
                fallback_text=(
                    "Please enter the date in **MM/DD** format (e.g., **10/14**). "
                    "I can’t accept inputs like “tomorrow”, weekdays, or “afternoon”."
                ),
            )
            st.session_state.chat_log.append({"role": "assistant", "content": msg})
            st.session_state.messages.append({"role": "assistant", "content": msg})
            append_conversation_message(st.session_state.current_conv_id, "assistant", msg)
            st.rerun()

        st.session_state.selected_date_iso = iso_date

        # Recompute totals (in case user edited services)
        mins, price, names, currency = _compute_totals(st.session_state.selected_service_ids)
        st.session_state.selected_total_minutes = mins
        st.session_state.selected_total_price = price
        st.session_state.selected_service_names = names

        # Check availability now
        result = tool_check_availability({
            "date": iso_date,
            "service_ids": st.session_state.selected_service_ids,
            "slot_size_min": 15,
        })
        totals_line = f"For {', '.join(names)}: **{mins} min**, **{price} {currency}**."

        if "error" in result:
            msg = _llm_say(
                phase="collect_date",
                user_input=user_input,
                policy_hint="Explain the error briefly and ask for another MM/DD date.",
                tool_context={"error": result["error"]},
                fallback_text=f"Sorry—{result['error']}\n\nPlease provide another date in **MM/DD** format.",
            )
            st.session_state.chat_log.append({"role": "assistant", "content": msg})
            st.session_state.messages.append({"role": "assistant", "content": msg})
            append_conversation_message(st.session_state.current_conv_id, "assistant", msg)
            st.rerun()

        slots = result.get("slots", [])
        st.session_state.last_slots = slots

        if not slots:
            note = result.get("note", "No available slots for that day.")
            msg = _llm_say(
                phase="collect_date",
                user_input=user_input,
                policy_hint="Tell them there are no slots (or closed) and politely ask for another MM/DD date.",
                tool_context={"note": note},
                fallback_text=f"{note}\n\nPlease provide another date in **MM/DD** format.",
            )
            st.session_state.chat_log.append({"role": "assistant", "content": msg})
            st.session_state.messages.append({"role": "assistant", "content": msg})
            append_conversation_message(st.session_state.current_conv_id, "assistant", msg)
            st.rerun()

        # Show slots and ask for start time HH:MM — include our computed markdown verbatim
        slots_md = _list_slots_markdown(st.session_state.selected_date_iso, slots)
        preface = f"{totals_line}\n\n"
        msg = _llm_say(
            phase="collect_time",
            user_input=user_input,
            policy_hint=(
                "Briefly restate total duration/price, then introduce the slots and ask for HH:MM. "
                "Include the slots markdown verbatim after your one-line preface."
            ),
            tool_context={"verbatim_md": preface + slots_md, "slots_count": len(slots), "totals": {"min": mins, "price": price, "currency": currency}},
            fallback_text=preface + slots_md,
        )
        st.session_state.chat_log.append({"role": "assistant", "content": msg})
        st.session_state.messages.append({"role": "assistant", "content": msg})
        append_conversation_message(st.session_state.current_conv_id, "assistant", msg)

        st.session_state.booking_phase = "collect_time"
        st.rerun()

    # ────────────────────────── PHASE 3: COLLECT START TIME (HH:MM) ────────────────
    elif st.session_state.booking_phase == "collect_time":
        if not _is_valid_hhmm(user_input):
            msg = _llm_say(
                phase="collect_time",
                user_input=user_input,
                policy_hint="Kindly remind them to enter HH:MM (24-hour), with one short example.",
                tool_context={"validation_error": "invalid_hhmm"},
                fallback_text="Please type your preferred **start time** in **HH:MM** (24-hour). Example: **14:00**.",
            )
            st.session_state.chat_log.append({"role": "assistant", "content": msg})
            st.session_state.messages.append({"role": "assistant", "content": msg})
            append_conversation_message(st.session_state.current_conv_id, "assistant", msg)
            st.rerun()

        # Confirm the time is one of the offered slots
        chosen = user_input.strip()
        offered = {s["start"]: s for s in (st.session_state.last_slots or [])}
        if chosen not in offered:
            msg = _llm_say(
                phase="collect_time",
                user_input=user_input,
                policy_hint="Let them know that time wasn't in the offered list and ask to pick one shown above.",
                tool_context={"validation_error": "time_not_offered"},
                fallback_text="That time wasn’t one of the available slots. Please pick one from the list above.",
            )
            st.session_state.chat_log.append({"role": "assistant", "content": msg})
            st.session_state.messages.append({"role": "assistant", "content": msg})
            append_conversation_message(st.session_state.current_conv_id, "assistant", msg)
            st.rerun()

        st.session_state.selected_start_time = chosen

        # Start contact info collection — name first (via LLM wording)
        st.session_state.contact_step = "name"
        ask_name = _llm_say(
            phase="collect_contact",
            user_input=user_input,
            policy_hint="Ask for full name, friendly and brief.",
            tool_context={},
            fallback_text="Great! Please share your **full name**.",
        )
        st.session_state.chat_log.append({"role": "assistant", "content": ask_name})
        st.session_state.messages.append({"role": "assistant", "content": ask_name})
        append_conversation_message(st.session_state.current_conv_id, "assistant", ask_name)

        st.session_state.booking_phase = "collect_contact"
        st.rerun()

    # ────────────────────────── PHASE 4: COLLECT CONTACT INFO & BOOK ──────────────
    elif st.session_state.booking_phase == "collect_contact":
        step = st.session_state.contact_step

        if step == "name":
            st.session_state.contact["name"] = user_input.strip()
            st.session_state.contact_step = "phone"
            ask_phone = _llm_say(
                phase="collect_contact",
                user_input=st.session_state.contact["name"],
                policy_hint="Thank them and ask for phone number.",
                tool_context={},
                fallback_text="Thanks. What is your **phone number**?",
            )
            st.session_state.chat_log.append({"role": "assistant", "content": ask_phone})
            st.session_state.messages.append({"role": "assistant", "content": ask_phone})
            append_conversation_message(st.session_state.current_conv_id, "assistant", ask_phone)
            st.rerun()

        elif step == "phone":
            if not valid_phone(user_input):
                msg = _llm_say(
                    phase="collect_contact",
                    user_input=user_input,
                    policy_hint="Tell them the phone format was invalid; ask to re-enter phone. Mention allowed characters.",
                    tool_context={"validation_error": "invalid_phone"},
                    fallback_text="That doesn’t look like a valid phone number. Please re-enter your **phone** (digits, spaces, +, -, () allowed).",
                )
                st.session_state.chat_log.append({"role": "assistant", "content": msg})
                st.session_state.messages.append({"role": "assistant", "content": msg})
                append_conversation_message(st.session_state.current_conv_id, "assistant", msg)
                st.rerun()

            st.session_state.contact["phone"] = user_input.strip()
            st.session_state.contact_step = "email"
            ask_email = _llm_say(
                phase="collect_contact",
                user_input=st.session_state.contact["phone"],
                policy_hint="Acknowledge and ask for email address.",
                tool_context={},
                fallback_text="Got it. Finally, your **email address**?",
            )
            st.session_state.chat_log.append({"role": "assistant", "content": ask_email})
            st.session_state.messages.append({"role": "assistant", "content": ask_email})
            append_conversation_message(st.session_state.current_conv_id, "assistant", ask_email)
            st.rerun()

        elif step == "email":
            if not valid_email(user_input):
                msg = _llm_say(
                    phase="collect_contact",
                    user_input=user_input,
                    policy_hint="Kindly say the email doesn't look valid; ask for a correct address with example.",
                    tool_context={"validation_error": "invalid_email"},
                    fallback_text="That doesn’t look like a valid email. Please re-enter your **email** (e.g., name@example.com).",
                )
                st.session_state.chat_log.append({"role": "assistant", "content": msg})
                st.session_state.messages.append({"role": "assistant", "content": msg})
                append_conversation_message(st.session_state.current_conv_id, "assistant", msg)
                st.rerun()

            st.session_state.contact["email"] = user_input.strip()

            # Book!
            res = tool_book_appointment({
                "date": st.session_state.selected_date_iso,
                "start": st.session_state.selected_start_time,
                "services": st.session_state.selected_service_ids,
                "name": st.session_state.contact["name"],
                "phone": st.session_state.contact["phone"],
                "email": st.session_state.contact["email"],
            })

            if res.get("ok"):
                appt = res["appointment"]
                names = st.session_state.selected_service_names
                currency = appt.get("currency", "USD")
                confirm_md = (
                    "✅ **Your appointment is booked!**\n\n"
                    f"**Date:** {dt.datetime.strptime(st.session_state.selected_date_iso, '%Y-%m-%d').strftime('%B %d, %Y')}\n"
                    f"**Time:** {appt['start']}–{appt['end']}\n"
                    f"**Services:** {_nice_services(names)}\n"
                    f"**Duration:** {appt.get('duration_min', 0)} min\n"
                    f"**Total:** {appt.get('total_price', 0)} {currency}\n"
                    f"**Appointment #**: {appt.get('id','')}\n\n"
                )
                confirm = _llm_say(
                    phase="confirm",
                    user_input="",
                    policy_hint="Congratulate them briefly and include the confirmation markdown verbatim. Offer a friendly closing line.",
                    tool_context={"verbatim_md": confirm_md},
                    fallback_text=confirm_md,
                )

                st.session_state.chat_log.append({"role": "assistant", "content": confirm})
                st.session_state.messages.append({"role": "assistant", "content": confirm})
                append_conversation_message(st.session_state.current_conv_id, "assistant", confirm)

                # 🔒 Close the conversation after success
                end_marker = "_— End of chat. Please refresh the page to start a new conversation. —_"
                st.session_state.chat_log.append({"role": "assistant", "content": end_marker})
                st.session_state.messages.append({"role": "assistant", "content": end_marker})
                append_conversation_message(st.session_state.current_conv_id, "assistant", end_marker)

                st.session_state.conversation_closed = True

                # Optional: clear working vars
                st.session_state.selected_service_ids = []
                st.session_state.selected_service_names = []
                st.session_state.selected_date_iso = None
                st.session_state.selected_start_time = None
                st.session_state.last_slots = []
                st.session_state.contact_step = None
                st.session_state.contact = {"name": "", "phone": "", "email": ""}

            else:
                err = res.get("error", "Booking failed.")
                msg = _llm_say(
                    phase="error",
                    user_input="",
                    policy_hint="Apologize briefly and ask for another HH:MM or another MM/DD to proceed.",
                    tool_context={"error": err},
                    fallback_text=f"Sorry — {err}\n\nPlease provide another **start time** in HH:MM or another **date** in MM/DD.",
                )
                st.session_state.chat_log.append({"role": "assistant", "content": msg})
                st.session_state.messages.append({"role": "assistant", "content": msg})
                append_conversation_message(st.session_state.current_conv_id, "assistant", msg)
            st.rerun()

        else:
            # Safety: restart contact flow
            st.session_state.contact_step = "name"
            ask_name = _llm_say(
                phase="collect_contact",
                user_input=user_input,
                policy_hint="Ask for full name, friendly and brief.",
                tool_context={},
                fallback_text="Please share your **full name**.",
            )
            st.session_state.chat_log.append({"role": "assistant", "content": ask_name})
            st.session_state.messages.append({"role": "assistant", "content": ask_name})
            append_conversation_message(st.session_state.current_conv_id, "assistant", ask_name)
            st.rerun()

# ─────────────────────────────────────────────────────────────────────────────
# Top bar (Admin button in the right corner) + sidebar login (no modal)
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
      .topbar {display:flex; justify-content:space-between; align-items:center; margin-bottom:0.5rem;}
      .topbar .title {font-size:1.4rem; font-weight:600;}
    </style>
    """,
    unsafe_allow_html=True,
)

# state
st.session_state.setdefault("admin_authed", False)
st.session_state.setdefault("admin_mode", False)
st.session_state.setdefault("show_admin_side", False)

c_left, c_right = st.columns([5, 1], vertical_alignment="center")
with c_left:
    st.markdown('<div class="title">Edge & Fade Studio</div>', unsafe_allow_html=True)
with c_right:
    if st.button("Admin", use_container_width=True):
        if st.session_state.get("admin_authed", False):
            # go straight to admin view
            st.session_state.admin_mode = True
        else:
            # open sidebar login
            st.session_state.show_admin_side = True
        st.rerun()

# Sidebar login (only appears when requested and not authed)
if st.session_state.get("show_admin_side", False) and not st.session_state.get("admin_authed", False):
    with st.sidebar:
        st.header("Admin sign in")
        u = st.text_input("Username", key="admin_u")
        p = st.text_input("Password", type="password", key="admin_p")
        c1, c2 = st.columns(2)
        with c1:
            if st.button("Sign in", type="primary"):
                if u == ADMIN_USER and p == ADMIN_PASS:
                    st.session_state.admin_authed = True
                    st.session_state.admin_mode = True
                    st.session_state.show_admin_side = False
                    st.success("Signed in.")
                    st.rerun()
                else:
                    st.error("Invalid credentials.")
        with c2:
            if st.button("Cancel"):
                st.session_state.show_admin_side = False
                st.rerun()

# ─────────────────────────────────────────────────────────────────────────────
# Router: Only one surface visible at a time
# ─────────────────────────────────────────────────────────────────────────────
if st.session_state.get("admin_mode", False):
    # SHOW ONLY ADMIN SETTINGS
    render_admin_settings()
else:
    # SHOW ONLY CLIENT CHAT
    render_client_chat()