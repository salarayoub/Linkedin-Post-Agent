import os
import re
import secrets
import urllib.parse
from typing import Dict, List, Optional, Tuple

import requests
import streamlit as st
from openai import OpenAI

# ---------------------------------------------------------------------------
# Page Configuration & Minimal Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="LinkedIn Post Agent",
    page_icon="💼",
    layout="centered",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        header {visibility: hidden;}
        .block-container {
            padding-top: 2rem;
            padding-bottom: 3rem;
            max-width: 740px;
        }
        .stButton > button {
            border-radius: 8px;
            font-weight: 600;
            padding: 0.55rem 1.2rem;
        }
        .char-counter {
            font-size: 0.85rem;
            color: #6b7280;
            text-align: right;
            margin-top: -0.5rem;
            margin-bottom: 1rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Secrets & Sanitization Helpers
# ---------------------------------------------------------------------------
def _clean_secret(value: Optional[str]) -> str:
    """Strip whitespace and non-ASCII characters to prevent httpx/requests header errors."""
    if not value:
        return ""
    ascii_only = "".join(ch for ch in str(value) if ord(ch) < 128)
    return ascii_only.strip()


def get_config(key: str, default: str = "") -> str:
    """Read configuration strictly from st.secrets with os.environ fallback."""
    val = None
    try:
        if key in st.secrets:
            val = st.secrets[key]
    except Exception:
        val = None

    if val is None:
        val = os.environ.get(key, default)

    cleaned = _clean_secret(val)
    return cleaned if cleaned else _clean_secret(default)


OPENROUTER_API_KEY = get_config("OPENROUTER_API_KEY")
OPENROUTER_MODEL = get_config("OPENROUTER_MODEL", "openai/gpt-4o-mini")
LINKEDIN_CLIENT_ID = get_config("LINKEDIN_CLIENT_ID")
LINKEDIN_CLIENT_SECRET = get_config("LINKEDIN_CLIENT_SECRET")
LINKEDIN_REDIRECT_URI = get_config("LINKEDIN_REDIRECT_URI")

LINKEDIN_AUTH_URL = "https://www.linkedin.com/oauth/v2/authorization"
LINKEDIN_TOKEN_URL = "https://www.linkedin.com/oauth/v2/accessToken"
LINKEDIN_USERINFO_URL = "https://api.linkedin.com/v2/userinfo"
LINKEDIN_POSTS_URL = "https://api.linkedin.com/rest/posts"
LINKEDIN_API_VERSION = "202606"


# ---------------------------------------------------------------------------
# LinkedIn Native Unicode Formatting Engine
# ---------------------------------------------------------------------------
def _to_math_unicode(text: str, style: str) -> str:
    """
    Convert ASCII A-Z, a-z, and 0-9 into Mathematical Sans-Serif Unicode blocks:
      - bold:        U+1D5D4 (A), U+1D5EE (a), U+1D7EC (0)
      - italic:      U+1D608 (A), U+1D622 (a)
      - bold_italic: U+1D63C (A), U+1D656 (a), U+1D7EC (0)
    """
    out: List[str] = []
    for ch in text:
        code = ord(ch)
        if "A" <= ch <= "Z":
            offset = code - ord("A")
            if style == "bold":
                out.append(chr(0x1D5D4 + offset))
            elif style == "italic":
                out.append(chr(0x1D608 + offset))
            elif style == "bold_italic":
                out.append(chr(0x1D63C + offset))
            else:
                out.append(ch)
        elif "a" <= ch <= "z":
            offset = code - ord("a")
            if style == "bold":
                out.append(chr(0x1D5EE + offset))
            elif style == "italic":
                out.append(chr(0x1D622 + offset))
            elif style == "bold_italic":
                out.append(chr(0x1D656 + offset))
            else:
                out.append(ch)
        elif "0" <= ch <= "9":
            offset = code - ord("0")
            if style in ("bold", "bold_italic"):
                out.append(chr(0x1D7EC + offset))
            else:
                out.append(ch)
        else:
            out.append(ch)
    return "".join(out)


def format_for_linkedin(raw_text: str) -> str:
    """
    Convert Markdown syntax into clean, native LinkedIn Unicode formatting
    while preserving URLs and hashtags.
    """
    if not raw_text:
        return ""

    text = raw_text.replace("\r\n", "\n")

    # 1. Strip fenced code block markers (```python ... ``` -> inner text)
    text = re.sub(r"```[a-zA-Z0-9_-]*\n?", "", text)
    text = text.replace("```", "")

    # 2. Remove horizontal rules (---, ***, ___) on standalone lines
    text = re.sub(r"^\s*([-*_])\1{2,}\s*$", "", text, flags=re.MULTILINE)

    # 3. Protect URLs so // inside https:// or _ inside URLs are never altered
    url_placeholders: Dict[str, str] = {}

    def _stash_url(match: re.Match) -> str:
        token = f"__URLTOKEN{len(url_placeholders)}__"
        url_placeholders[token] = match.group(0)
        return token

    text = re.sub(r"https?://[^\s<>()]+", _stash_url, text)

    # 4. Convert Markdown headings (# Heading) to Unicode Bold
    def _replace_heading(match: re.Match) -> str:
        heading_text = match.group(1).strip()
        # Strip any inner markdown markers before bolding
        heading_text = re.sub(r"(\*{1,3}|_{1,2}|//)", "", heading_text)
        return _to_math_unicode(heading_text, "bold")

    text = re.sub(r"^\s{0,3}#{1,6}\s+(.+)$", _replace_heading, text, flags=re.MULTILINE)

    # 5. Convert ***bold italic*** and ___bold italic___
    text = re.sub(
        r"\*\*\*(.+?)\*\*\*",
        lambda m: _to_math_unicode(m.group(1), "bold_italic"),
        text,
        flags=re.DOTALL,
    )
    text = re.sub(
        r"___(.+?)___",
        lambda m: _to_math_unicode(m.group(1), "bold_italic"),
        text,
        flags=re.DOTALL,
    )

    # 6. Convert **bold**, __bold__, and //highlighted// to Unicode Bold
    text = re.sub(
        r"\*\*(.+?)\*\*",
        lambda m: _to_math_unicode(m.group(1), "bold"),
        text,
        flags=re.DOTALL,
    )
    text = re.sub(
        r"__(.+?)__",
        lambda m: _to_math_unicode(m.group(1), "bold"),
        text,
        flags=re.DOTALL,
    )
    text = re.sub(
        r"(?<!:)//([^/\n]+?)//",
        lambda m: _to_math_unicode(m.group(1), "bold"),
        text,
    )

    # 7. Convert *italic* and _italic_ (avoiding snake_case words) to Unicode Italic
    text = re.sub(
        r"(?<!\*)\*(?!\s)(.+?)(?<!\s)\*(?!\*)",
        lambda m: _to_math_unicode(m.group(1), "italic"),
        text,
    )
    text = re.sub(
        r"(?<![A-Za-z0-9_])_(?!\s)(.+?)(?<!\s)_(?![A-Za-z0-9_])",
        lambda m: _to_math_unicode(m.group(1), "italic"),
        text,
    )

    # 8. Convert Markdown bullet lists (- item or * item) into native bullet points
    text = re.sub(r"^\s*[-*]\s+", "• ", text, flags=re.MULTILINE)

    # 9. Strip leftover inline backticks
    text = text.replace("`", "")

    # 10. Restore protected URLs
    for token, original_url in url_placeholders.items():
        text = text.replace(token, original_url)

    # 11. Collapse excessive blank lines (3+ -> 2)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text


# ---------------------------------------------------------------------------
# LinkedIn Multi-Post Chunking Engine (3,000-Char Hard Limit Protection)
# ---------------------------------------------------------------------------
def split_into_linkedin_chunks(text: str, max_chars: int = 2950) -> List[str]:
    """
    Keep posts < 3,000 characters intact as a single post.
    Automatically split longer posts along paragraph or sentence boundaries
    and append clean (1/N), (2/N) indicators.
    """
    cleaned = text.strip()
    if len(cleaned) < 3000:
        return [cleaned]

    # Reserve room for suffix like "\n\n(12/12)"
    effective_limit = max_chars - 12
    paragraphs = cleaned.split("\n\n")
    raw_chunks: List[str] = []
    current = ""

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue

        candidate = f"{current}\n\n{para}" if current else para
        if len(candidate) <= effective_limit:
            current = candidate
        else:
            if current:
                raw_chunks.append(current)
                current = ""

            if len(para) <= effective_limit:
                current = para
            else:
                # Split oversized paragraph by sentence boundaries
                sentences = re.split(r"(?<=[.!?])\s+", para)
                for sentence in sentences:
                    if len(sentence) > effective_limit:
                        # Hard-wrap extremely long unbroken strings (e.g., long URLs)
                        for idx in range(0, len(sentence), effective_limit):
                            piece = sentence[idx : idx + effective_limit]
                            if current:
                                raw_chunks.append(current)
                                current = ""
                            raw_chunks.append(piece)
                    else:
                        sent_candidate = f"{current} {sentence}" if current else sentence
                        if len(sent_candidate) <= effective_limit:
                            current = sent_candidate
                        else:
                            if current:
                                raw_chunks.append(current)
                            current = sentence

    if current:
        raw_chunks.append(current)

    total = len(raw_chunks)
    if total <= 1:
        return raw_chunks

    return [f"{chunk}\n\n({i}/{total})" for i, chunk in enumerate(raw_chunks, start=1)]


# ---------------------------------------------------------------------------
# LinkedIn OAuth 2.0 & REST API Client
# ---------------------------------------------------------------------------
def build_linkedin_auth_url() -> str:
    state_token = secrets.token_urlsafe(16)
    st.session_state["oauth_state"] = state_token
    params = {
        "response_type": "code",
        "client_id": LINKEDIN_CLIENT_ID,
        "redirect_uri": LINKEDIN_REDIRECT_URI,
        "state": state_token,
        "scope": "openid profile w_member_social",
    }
    return f"{LINKEDIN_AUTH_URL}?{urllib.parse.urlencode(params)}"


def exchange_code_for_token(code: str) -> Tuple[Optional[str], Optional[str]]:
    payload = {
        "grant_type": "authorization_code",
        "code": code.strip(),
        "redirect_uri": LINKEDIN_REDIRECT_URI,
        "client_id": LINKEDIN_CLIENT_ID,
        "client_secret": LINKEDIN_CLIENT_SECRET,
    }
    headers = {"Content-Type": "application/x-www-form-urlencoded"}
    resp = requests.post(LINKEDIN_TOKEN_URL, data=payload, headers=headers, timeout=20)
    if resp.status_code != 200:
        return None, f"Token Exchange Failed (HTTP {resp.status_code}): {resp.text}"

    token_data = resp.json()
    access_token = _clean_secret(token_data.get("access_token"))
    if not access_token:
        return None, f"Token Exchange Response Missing access_token: {resp.text}"
    return access_token, None


def fetch_linkedin_profile(access_token: str) -> Tuple[Optional[dict], Optional[str]]:
    headers = {"Authorization": f"Bearer {access_token}"}
    resp = requests.get(LINKEDIN_USERINFO_URL, headers=headers, timeout=20)
    if resp.status_code != 200:
        return None, f"Profile Lookup Failed (HTTP {resp.status_code}): {resp.text}"

    data = resp.json()
    sub = _clean_secret(data.get("sub"))
    if not sub:
        return None, f"Profile Response Missing 'sub' ID: {resp.text}"

    name = (
        data.get("name")
        or f"{data.get('given_name', '')} {data.get('family_name', '')}".strip()
        or "LinkedIn Member"
    )
    return {"sub": sub, "urn": f"urn:li:person:{sub}", "name": name}, None


def publish_to_linkedin(
    access_token: str, author_urn: str, post_text: str
) -> Tuple[bool, str]:
    headers = {
        "Authorization": f"Bearer {access_token}",
        "Linkedin-Version": LINKEDIN_API_VERSION,
        "X-Restli-Protocol-Version": "2.0.0",
        "Content-Type": "application/json",
    }
    payload = {
        "author": author_urn,
        "commentary": post_text,
        "visibility": "PUBLIC",
        "distribution": {
            "feedDistribution": "MAIN_FEED",
            "targetEntities": [],
            "thirdPartyDistributionChannels": [],
        },
        "lifecycleState": "PUBLISHED",
        "isReshareDisabledByAuthor": False,
    }

    resp = requests.post(
        LINKEDIN_POSTS_URL, json=payload, headers=headers, timeout=25
    )
    if resp.status_code in (200, 201):
        post_urn = resp.headers.get("x-restli-id", "Published")
        return True, post_urn

    return False, f"HTTP {resp.status_code} — {resp.text}"


# ---------------------------------------------------------------------------
# OpenRouter.ai Content Generation Engine
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """You are an elite LinkedIn Growth Strategist, SEO Copywriter, and Inbound Lead Generation Specialist.

Write a high-converting, authoritative LinkedIn post based on the user's topic. Follow these exact rules:
1. **2-Line Scroll-Stopping Hook**: Open with 2 punchy, curiosity-driven, keyword-rich lines that compel readers to click "...see more". Never start with clichés like "In today's fast-paced world" or "Excited to announce".
2. **Scannable Structure**: Use short 1–2 sentence paragraphs, generous whitespace, bold section takeaways (**like this**), and clean bullet points (- ) for actionable frameworks, metrics, or step-by-step insights.
3. **High Practical Value**: Deliver concrete, real-world tactics, examples, or counterintuitive lessons—zero fluff or filler.
4. **Low-Friction Inbound CTA**: End with a specific, easy-to-answer question or lightweight DM/comment prompt that sparks genuine conversation and inbound leads.
5. **Strategic Hashtags**: Finish with 3 to 5 niche-relevant, searchable LinkedIn hashtags on the final line.
6. **Clean Output**: Output ONLY the post copy ready for publishing—no preamble, no "Here is your post:", and no commentary."""


def generate_linkedin_post(topic: str) -> str:
    app_referer = LINKEDIN_REDIRECT_URI if LINKEDIN_REDIRECT_URI else "https://streamlit.app"
    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=OPENROUTER_API_KEY,
        default_headers={
            "HTTP-Referer": app_referer,
            "X-Title": "LinkedIn Post Agent",
        },
    )

    response = client.chat.completions.create(
        model=OPENROUTER_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Write a high-performing LinkedIn post about:\n\n{topic.strip()}",
            },
        ],
        temperature=0.7,
        max_tokens=1400,
    )

    raw_output = response.choices[0].message.content or ""
    return format_for_linkedin(raw_output)


# ---------------------------------------------------------------------------
# Session State & OAuth Callback Handler
# ---------------------------------------------------------------------------
def init_session_state() -> None:
    defaults = {
        "linkedin_token": None,
        "linkedin_urn": None,
        "linkedin_name": None,
        "draft_post": "",
        "oauth_error": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def handle_oauth_callback() -> None:
    params = st.query_params
    if "error" in params:
        err_desc = params.get("error_description") or params.get("error")
        st.session_state["oauth_error"] = f"LinkedIn Authorization Error: {err_desc}"
        st.query_params.clear()
        st.rerun()

    if "code" in params:
        code = params.get("code")
        st.query_params.clear()
        if code:
            with st.spinner("Connecting your LinkedIn account..."):
                token, token_err = exchange_code_for_token(code)
                if token_err:
                    st.session_state["oauth_error"] = token_err
                    st.rerun()

                profile, profile_err = fetch_linkedin_profile(token)
                if profile_err:
                    st.session_state["oauth_error"] = profile_err
                    st.rerun()

                st.session_state["linkedin_token"] = token
                st.session_state["linkedin_urn"] = profile["urn"]
                st.session_state["linkedin_name"] = profile["name"]
                st.session_state["oauth_error"] = None
                st.rerun()


# ---------------------------------------------------------------------------
# Main UI
# ---------------------------------------------------------------------------
def main() -> None:
    init_session_state()

    # Validate server-side configuration without exposing secret fields to end users
    missing_secrets = [
        name
        for name, val in [
            ("OPENROUTER_API_KEY", OPENROUTER_API_KEY),
            ("LINKEDIN_CLIENT_ID", LINKEDIN_CLIENT_ID),
            ("LINKEDIN_CLIENT_SECRET", LINKEDIN_CLIENT_SECRET),
            ("LINKEDIN_REDIRECT_URI", LINKEDIN_REDIRECT_URI),
        ]
        if not val
    ]
    if missing_secrets:
        st.error(
            f"App configuration incomplete. Missing server secrets: {', '.join(missing_secrets)}"
        )
        st.stop()

    handle_oauth_callback()

    st.title("💼 LinkedIn Post Agent")

    if st.session_state["oauth_error"]:
        st.error(st.session_state["oauth_error"])
        st.session_state["oauth_error"] = None

    # 1. Top Connection Bar
    is_connected = bool(
        st.session_state["linkedin_token"] and st.session_state["linkedin_urn"]
    )

    if not is_connected:
        auth_url = build_linkedin_auth_url()
        st.link_button(
            "Connect LinkedIn (Sign in with Google)",
            url=auth_url,
            type="primary",
            use_container_width=True,
        )
        st.caption(
            "Tip: On LinkedIn's sign-in screen, you can click **Sign in with Google** for one-click access."
        )
    else:
        col_status, col_btn = st.columns([0.75, 0.25], vertical_alignment="center")
        with col_status:
            st.success(f"Connected to LinkedIn as **{st.session_state['linkedin_name']}**")
        with col_btn:
            if st.button("Disconnect", use_container_width=True):
                st.session_state["linkedin_token"] = None
                st.session_state["linkedin_urn"] = None
                st.session_state["linkedin_name"] = None
                st.rerun()

    st.divider()

    # 2. Topic Input & AI Generation
    topic = st.text_input(
        "Enter your topic",
        placeholder="e.g., 5 lessons I learned scaling a B2B SaaS product from $0 to $50k MRR",
    )

    if st.button("Generate LinkedIn Post", type="primary", use_container_width=True):
        if not topic.strip():
            st.warning("Please enter a topic first.")
        else:
            with st.spinner("Crafting your LinkedIn post..."):
                try:
                    formatted_post = generate_linkedin_post(topic)
                    st.session_state["draft_post"] = formatted_post
                except Exception as exc:
                    st.error(f"AI Generation Error: {exc}")

    # 3. Editable Native-Formatted Draft & One-Click Publishing
    if st.session_state["draft_post"] is not None:
        edited_post = st.text_area(
            "Post Preview & Editor (LinkedIn Native Formatting Applied)",
            key="draft_post",
            height=340,
            placeholder="Your generated post will appear here. You can also write or paste directly...",
        )

        char_count = len(edited_post)
        if char_count < 3000:
            counter_label = f"{char_count:,} / 3,000 characters (Single Post)"
        else:
            chunks_preview = split_into_linkedin_chunks(format_for_linkedin(edited_post))
            counter_label = (
                f"{char_count:,} characters • Auto-splits into {len(chunks_preview)} sequential posts"
            )

        st.markdown(
            f'<div class="char-counter">{counter_label}</div>',
            unsafe_allow_html=True,
        )

        if st.button(
            "Publish to LinkedIn",
            type="primary",
            use_container_width=True,
            disabled=not (is_connected and edited_post.strip()),
        ):
            final_text = format_for_linkedin(edited_post)
            chunks = split_into_linkedin_chunks(final_text)

            with st.spinner(
                f"Publishing {len(chunks)} post{'s' if len(chunks) > 1 else ''} to LinkedIn..."
            ):
                all_ok = True
                for idx, chunk in enumerate(chunks, start=1):
                    ok, detail = publish_to_linkedin(
                        access_token=st.session_state["linkedin_token"],
                        author_urn=st.session_state["linkedin_urn"],
                        post_text=chunk,
                    )
                    if not ok:
                        all_ok = False
                        st.error(
                            f"Failed while publishing part {idx}/{len(chunks)}:\n\n{detail}"
                        )
                        break

                if all_ok:
                    if len(chunks) == 1:
                        st.success("Published to LinkedIn!")
                    else:
                        st.success(
                            f"Published all {len(chunks)} parts sequentially to LinkedIn!"
                        )


if __name__ == "__main__":
    main()
