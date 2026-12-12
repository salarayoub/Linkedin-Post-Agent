import os
import re
import time
import urllib.parse
from typing import Dict, List, Optional, Tuple

import requests
import streamlit as st
from google import genai
from google.genai import types


# ==============================================================================
# 1. CONFIGURATION & SECURITY LAYER
# ==============================================================================

def get_clean_secret(key: str, default: str = "") -> str:
    """
    Safely retrieves a secret from st.secrets or environment variables,
    stripping whitespace and accidental non-ASCII characters to prevent HTTP header errors.
    """
    raw_val = ""
    try:
        if key in st.secrets:
            raw_val = str(st.secrets[key])
    except Exception:
        pass

    if not raw_val:
        raw_val = os.environ.get(key, default)

    # Strip non-ASCII characters (ord < 128) and outer whitespace
    cleaned = "".join(ch for ch in raw_val if ord(ch) < 128).strip()
    return cleaned


APP_CONFIG = {
    "GEMINI_API_KEY": get_clean_secret("GEMINI_API_KEY"),
    "GEMINI_MODEL": get_clean_secret("GEMINI_MODEL", "gemini-2.5-flash"),
    "LINKEDIN_CLIENT_ID": get_clean_secret("LINKEDIN_CLIENT_ID"),
    "LINKEDIN_CLIENT_SECRET": get_clean_secret("LINKEDIN_CLIENT_SECRET"),
    "LINKEDIN_REDIRECT_URI": get_clean_secret("LINKEDIN_REDIRECT_URI"),
    "LINKEDIN_API_VERSION": "202606",
    "MAX_POST_CHARS": 2950,  # Safe buffer under LinkedIn's strict 3,000-char limit
}


# ==============================================================================
# 2. LINKEDIN NATIVE UNICODE FORMATTING ENGINE
# ==============================================================================

class LinkedInFormatter:
    """
    Converts standard Markdown syntax into LinkedIn-compatible Unicode mathematical
    sans-serif characters and clean structural bullets.
    """

    @staticmethod
    def _to_unicode_style(text: str, style: str) -> str:
        """Maps ASCII letters/digits to Unicode Mathematical Sans-Serif variants."""
        offsets = {
            "bold": (0x1D5D4, 0x1D5EE, 0x1D7EC),         # Sans-Serif Bold
            "italic": (0x1D608, 0x1D622, None),          # Sans-Serif Italic
            "bold_italic": (0x1D63C, 0x1D656, None),     # Sans-Serif Bold Italic
        }
        upper_base, lower_base, digit_base = offsets[style]
        result = []

        for ch in text:
            code = ord(ch)
            if 65 <= code <= 90:  # A-Z
                result.append(chr(upper_base + (code - 65)))
            elif 97 <= code <= 122:  # a-z
                result.append(chr(lower_base + (code - 97)))
            elif digit_base is not None and 48 <= code <= 57:  # 0-9
                result.append(chr(digit_base + (code - 48)))
            else:
                result.append(ch)
        return "".join(result)

    @classmethod
    def format_post(cls, text: str) -> str:
        """Transforms Markdown formatting into clean LinkedIn-ready plain text."""
        if not text:
            return ""

        # 1. Strip code fences (```python ... ```) and horizontal rules (---, ***)
        text = re.sub(r"```[a-zA-Z0-9_-]*\n?", "", text)
        text = text.replace("```", "")
        text = re.sub(r"(?m)^[-*_]{3,}\s*$", "", text)

        # 2. Convert Markdown Headings (# Heading) -> Bold
        text = re.sub(
            r"(?m)^#{1,6}\s+(.+)$",
            lambda m: cls._to_unicode_style(m.group(1).strip(), "bold"),
            text,
        )

        # 3. Convert ***Bold Italic*** -> Unicode Bold Italic
        text = re.sub(
            r"\*\*\*(.+?)\*\*\*",
            lambda m: cls._to_unicode_style(m.group(1), "bold_italic"),
            text,
        )

        # 4. Convert **Bold** and __Bold__ -> Unicode Bold
        text = re.sub(
            r"\*\*(.+?)\*\*",
            lambda m: cls._to_unicode_style(m.group(1), "bold"),
            text,
        )
        text = re.sub(
            r"__(.+?)__",
            lambda m: cls._to_unicode_style(m.group(1), "bold"),
            text,
        )

        # 5. Convert //Highlighted// -> Unicode Bold (ignoring URLs like https://)
        text = re.sub(
            r"(?<!:)//(.+?)//",
            lambda m: cls._to_unicode_style(m.group(1), "bold"),
            text,
        )

        # 6. Convert *Italic* and _Italic_ -> Unicode Italic
        text = re.sub(
            r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)",
            lambda m: cls._to_unicode_style(m.group(1), "italic"),
            text,
        )
        text = re.sub(
            r"(?<!_)_(?!_)(.+?)(?<!_)_(?!_)",
            lambda m: cls._to_unicode_style(m.group(1), "italic"),
            text,
        )

        # 7. Convert Markdown list bullets (- item or * item) -> Clean bullet (• item)
        text = re.sub(r"(?m)^[\-\*]\s+", "• ", text)

        # 8. Normalize excessive blank lines (max 2 consecutive newlines)
        text = re.sub(r"\n{3,}", "\n\n", text)

        return text.strip()


# ==============================================================================
# 3. GOOGLE AI STUDIO (GEMINI) CONTENT SERVICE
# ==============================================================================

class GeminiPostGenerator:
    """Handles SEO-optimized LinkedIn post generation via Google AI Studio."""

    SYSTEM_INSTRUCTION = """
You are an elite LinkedIn Ghostwriter, SEO Strategist, and B2B Inbound Lead Generation Expert.
Your objective is to transform any user topic into a high-performing, viral-ready LinkedIn post.

Follow this exact structure and strategy:
1. THE HOOK (Lines 1-2): Write a scroll-stopping, curiosity-driven 2-line opening rich in primary industry keywords. Never start with "I'm excited to announce" or generic fluff.
2. THE VALUE BODY: Deliver 3-5 concrete, actionable insights, frameworks, or lessons. Use short 1-2 sentence paragraphs and generous white space for mobile readability. Use bold text (**key phrase**) sparingly to anchor skimmers.
3. THE CONVERSION CTA: End with a low-friction, engaging question that invites thoughtful comments or DM conversations.
4. SEO HASHTAGS: Add 3 to 5 high-signal, niche-relevant hashtags on the final line.

Strict Rules:
- Write in an authentic, authoritative, human voice (no corporate jargon or robotic transitions).
- Do not include meta-commentary like "Here is your post:"—output ONLY the post content.
"""

    def __init__(self, api_key: str, model_name: str):
        if not api_key:
            raise ValueError("Missing GEMINI_API_KEY in application secrets.")
        self.client = genai.Client(api_key=api_key)
        self.model_name = model_name

    def generate(self, topic: str) -> str:
        """Generates a LinkedIn post draft from a user topic."""
        response = self.client.models.generate_content(
            model=self.model_name,
            contents=f"Write a high-converting LinkedIn post about:\n\n{topic}",
            config=types.GenerateContentConfig(
                system_instruction=self.SYSTEM_INSTRUCTION,
                temperature=0.7,
            ),
        )
        if not response.text:
            raise RuntimeError("Google AI Studio returned an empty response.")
        return response.text.strip()


# ==============================================================================
# 4. LINKEDIN OAUTH 2.0 & REST PUBLISHING SERVICE
# ==============================================================================

class LinkedInService:
    """Encapsulates LinkedIn OAuth 2.0 authentication, chunking, and REST publishing."""

    AUTH_URL = "https://www.linkedin.com/oauth/v2/authorization"
    TOKEN_URL = "https://www.linkedin.com/oauth/v2/accessToken"
    USERINFO_URL = "https://api.linkedin.com/v2/userinfo"
    POSTS_URL = "https://api.linkedin.com/rest/posts"

    def __init__(self, client_id: str, client_secret: str, redirect_uri: str, api_version: str):
        self.client_id = client_id
        self.client_secret = client_secret
        self.redirect_uri = redirect_uri
        self.api_version = api_version

    def get_authorization_url(self, state: str = "linkedin_agent_auth") -> str:
        """Builds the LinkedIn OAuth 2.0 authorization URL."""
        params = {
            "response_type": "code",
            "client_id": self.client_id,
            "redirect_uri": self.redirect_uri,
            "state": state,
            "scope": "openid profile w_member_social",
        }
        return f"{self.AUTH_URL}?{urllib.parse.urlencode(params)}"

    def exchange_code_for_token(self, code: str) -> str:
        """Exchanges the OAuth authorization code for a Bearer access token."""
        payload = {
            "grant_type": "authorization_code",
            "code": code,
            "redirect_uri": self.redirect_uri,
            "client_id": self.client_id,
            "client_secret": self.client_secret,
        }
        resp = requests.post(
            self.TOKEN_URL,
            data=payload,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            timeout=20,
        )
        if resp.status_code != 200:
            raise RuntimeError(
                f"LinkedIn Token Exchange Failed (HTTP {resp.status_code}): {resp.text}"
            )
        return resp.json()["access_token"]

    def get_user_profile(self, access_token: str) -> Tuple[str, str]:
        """Fetches the authenticated member's person URN and display name."""
        resp = requests.get(
            self.USERINFO_URL,
            headers={"Authorization": f"Bearer {access_token}"},
            timeout=20,
        )
        if resp.status_code != 200:
            raise RuntimeError(
                f"LinkedIn UserInfo Fetch Failed (HTTP {resp.status_code}): {resp.text}"
            )
        data = resp.json()
        member_sub = data.get("sub", "")
        display_name = data.get("name") or f"{data.get('given_name', '')} {data.get('family_name', '')}".strip()
        if not member_sub:
            raise RuntimeError(f"Missing 'sub' identifier in LinkedIn profile response: {data}")
        return f"urn:li:person:{member_sub}", display_name or "LinkedIn Member"

    @staticmethod
    def split_into_chunks(text: str, max_chars: int = 2950) -> List[str]:
        """
        Splits long posts cleanly along paragraph or sentence boundaries so every
        published post respects LinkedIn's 3,000-character limit.
        """
        text = text.strip()
        if len(text) <= max_chars:
            return [text]

        # Reserve 15 characters for thread pagination suffix like "\n\n(1/3)"
        effective_limit = max_chars - 15
        paragraphs = text.split("\n\n")
        raw_chunks: List[str] = []
        current_chunk = ""

        for para in paragraphs:
            candidate = f"{current_chunk}\n\n{para}".strip() if current_chunk else para
            if len(candidate) <= effective_limit:
                current_chunk = candidate
            else:
                if current_chunk:
                    raw_chunks.append(current_chunk)
                    current_chunk = ""

                # If a single paragraph exceeds effective_limit, split by sentences/words
                if len(para) <= effective_limit:
                    current_chunk = para
                else:
                    sentences = re.split(r"(?<=[.!?])\s+", para)
                    for sentence in sentences:
                        if len(sentence) > effective_limit:
                            # Hard-wrap ultra-long unbroken strings
                            for i in range(0, len(sentence), effective_limit):
                                raw_chunks.append(sentence[i : i + effective_limit])
                        else:
                            sent_candidate = (
                                f"{current_chunk} {sentence}".strip()
                                if current_chunk
                                else sentence
                            )
                            if len(sent_candidate) <= effective_limit:
                                current_chunk = sent_candidate
                            else:
                                if current_chunk:
                                    raw_chunks.append(current_chunk)
                                current_chunk = sentence

        if current_chunk:
            raw_chunks.append(current_chunk)

        total = len(raw_chunks)
        if total == 1:
            return raw_chunks

        return [f"{chunk}\n\n({idx + 1}/{total})" for idx, chunk in enumerate(raw_chunks)]

    def publish_post(self, access_token: str, author_urn: str, text: str) -> List[Dict]:
        """Publishes one or more formatted post chunks to LinkedIn via REST API."""
        chunks = self.split_into_chunks(text, max_chars=APP_CONFIG["MAX_POST_CHARS"])
        headers = {
            "Authorization": f"Bearer {access_token}",
            "Linkedin-Version": self.api_version,
            "X-Restli-Protocol-Version": "2.0.0",
            "Content-Type": "application/json",
        }
        results = []

        for idx, chunk in enumerate(chunks):
            payload = {
                "author": author_urn,
                "commentary": chunk,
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
                self.POSTS_URL,
                json=payload,
                headers=headers,
                timeout=25,
            )
            if resp.status_code not in (200, 201):
                raise RuntimeError(
                    f"LinkedIn Publish Error on Part {idx + 1}/{len(chunks)} "
                    f"(HTTP {resp.status_code}): {resp.text}"
                )
            results.append(
                {
                    "part": idx + 1,
                    "status_code": resp.status_code,
                    "post_id": resp.headers.get("x-restli-id", "Published"),
                }
            )
            if idx < len(chunks) - 1:
                time.sleep(1.5)  # Brief pause to preserve feed chronology

        return results


# ==============================================================================
# 5. STREAMLIT USER INTERFACE & STATE ORCHESTRATION
# ==============================================================================

def init_session_state() -> None:
    """Initializes clean session defaults."""
    defaults = {
        "li_access_token": None,
        "li_author_urn": None,
        "li_user_name": None,
        "post_draft": "",
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def validate_server_config() -> List[str]:
    """Checks that required backend secrets are configured."""
    required = [
        "GEMINI_API_KEY",
        "LINKEDIN_CLIENT_ID",
        "LINKEDIN_CLIENT_SECRET",
        "LINKEDIN_REDIRECT_URI",
    ]
    return [key for key in required if not APP_CONFIG.get(key)]


def handle_oauth_callback(linkedin: LinkedInService) -> None:
    """Automatically exchanges ?code=... from LinkedIn OAuth redirect."""
    query_params = st.query_params
    if "error" in query_params:
        err_desc = query_params.get("error_description", query_params.get("error"))
        st.error(f"LinkedIn Authorization Cancelled or Failed: {err_desc}")
        st.query_params.clear()
        return

    if "code" in query_params and not st.session_state.li_access_token:
        auth_code = query_params["code"]
        with st.spinner("Completing LinkedIn connection..."):
            try:
                token = linkedin.exchange_code_for_token(auth_code)
                author_urn, display_name = linkedin.get_user_profile(token)
                st.session_state.li_access_token = token
                st.session_state.li_author_urn = author_urn
                st.session_state.li_user_name = display_name
                st.query_params.clear()
                st.rerun()
            except Exception as exc:
                st.query_params.clear()
                st.error(str(exc))


def main() -> None:
    st.set_page_config(
        page_title="LinkedIn Post Agent",
        page_icon="💼",
        layout="centered",
    )

    # Minimal custom CSS for a clean, distraction-free layout
    st.markdown(
        """
        <style>
        .block-container { padding-top: 2rem; padding-bottom: 2rem; max-width: 720px; }
        div[data-testid="stLinkButton"] a { width: 100%; text-align: center; font-weight: 600; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    init_session_state()

    st.title("💼 LinkedIn Post Agent")
    st.caption("Generate SEO-optimized, natively formatted LinkedIn posts and publish in one click.")

    # Verify backend secrets silently before rendering user controls
    missing_keys = validate_server_config()
    if missing_keys:
        st.error(
            f"Server configuration incomplete. Missing secrets: `{', '.join(missing_keys)}`. "
            "Please add them in your Streamlit Cloud Secrets."
        )
        st.stop()

    linkedin_service = LinkedInService(
        client_id=APP_CONFIG["LINKEDIN_CLIENT_ID"],
        client_secret=APP_CONFIG["LINKEDIN_CLIENT_SECRET"],
        redirect_uri=APP_CONFIG["LINKEDIN_REDIRECT_URI"],
        api_version=APP_CONFIG["LINKEDIN_API_VERSION"],
    )

    # Handle OAuth redirect if ?code= is present
    handle_oauth_callback(linkedin_service)

    # --------------------------------------------------------------------------
    # SECTION 1: TOP CONNECTION BAR
    # --------------------------------------------------------------------------
    if not st.session_state.li_access_token:
        auth_url = linkedin_service.get_authorization_url()
        st.link_button(
            "Connect LinkedIn (Sign in with Google)",
            url=auth_url,
            type="primary",
            use_container_width=True,
        )
        st.caption(
            "Tip: On LinkedIn's login screen, you can click **Sign in with Google** for instant 1-click access."
        )
    else:
        col_status, col_btn = st.columns([0.75, 0.25], vertical_alignment="center")
        with col_status:
            st.success(f"Connected to LinkedIn as **{st.session_state.li_user_name}**")
        with col_btn:
            if st.button("Disconnect", use_container_width=True):
                st.session_state.li_access_token = None
                st.session_state.li_author_urn = None
                st.session_state.li_user_name = None
                st.rerun()

    st.divider()

    # --------------------------------------------------------------------------
    # SECTION 2: TOPIC INPUT & GOOGLE AI STUDIO GENERATION
    # --------------------------------------------------------------------------
    topic = st.text_input(
        "Enter your topic",
        placeholder="e.g., 5 lessons I learned scaling a remote engineering team from 5 to 50",
    )

    if st.button("Generate LinkedIn Post", type="primary", use_container_width=True):
        if not topic.strip():
            st.warning("Please enter a topic first.")
        else:
            with st.spinner("Crafting your LinkedIn post with Gemini..."):
                try:
                    generator = GeminiPostGenerator(
                        api_key=APP_CONFIG["GEMINI_API_KEY"],
                        model_name=APP_CONFIG["GEMINI_MODEL"],
                    )
                    raw_post = generator.generate(topic.strip())
                    formatted_post = LinkedInFormatter.format_post(raw_post)
                    st.session_state.post_draft = formatted_post
                except Exception as exc:
                    st.error(f"AI Generation Error: {exc}")

    # --------------------------------------------------------------------------
    # SECTION 3: LIVE EDITOR, CHARACTER COUNTER & ONE-CLICK PUBLISHING
    # --------------------------------------------------------------------------
    if st.session_state.post_draft:
        st.subheader("Review & Edit Your Post")

        edited_post = st.text_area(
            "Post Content (Unicode formatting applied automatically)",
            value=st.session_state.post_draft,
            height=340,
            label_visibility="collapsed",
        )
        st.session_state.post_draft = edited_post

        # Calculate live character count and chunk split preview
        final_preview = LinkedInFormatter.format_post(edited_post)
        char_count = len(final_preview)
        chunks_preview = LinkedInService.split_into_chunks(
            final_preview, max_chars=APP_CONFIG["MAX_POST_CHARS"]
        )
        num_posts = len(chunks_preview)

        if num_posts == 1:
            st.caption(f"Character count: **{char_count:,} / 3,000** (Publishes as 1 single post)")
        else:
            st.caption(
                f"Character count: **{char_count:,}** — Exceeds 3,000 chars; "
                f"will automatically split cleanly into **{num_posts} sequential posts** `(1/{num_posts})` to `({num_posts}/{num_posts})`."
            )

        publish_disabled = not bool(st.session_state.li_access_token)
        if st.button(
            "Publish to LinkedIn",
            type="primary",
            use_container_width=True,
            disabled=publish_disabled,
        ):
            with st.spinner("Formatting and publishing to LinkedIn..."):
                try:
                    clean_ready_text = LinkedInFormatter.format_post(st.session_state.post_draft)
                    publish_results = linkedin_service.publish_post(
                        access_token=st.session_state.li_access_token,
                        author_urn=st.session_state.li_author_urn,
                        text=clean_ready_text,
                    )
                    if len(publish_results) == 1:
                        st.success(
                            f"Published to LinkedIn! (HTTP {publish_results[0]['status_code']} | "
                            f"ID: `{publish_results[0]['post_id']}`)"
                        )
                    else:
                        st.success(
                            f"Successfully published all {len(publish_results)} parts sequentially to LinkedIn!"
                        )
                except Exception as exc:
                    st.error(str(exc))

        if publish_disabled:
            st.info("Connect your LinkedIn account at the top of the page to publish this post.")


if __name__ == "__main__":
    main()
