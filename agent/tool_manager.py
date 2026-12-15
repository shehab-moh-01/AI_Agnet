import ast
import operator
import ipaddress
import os
import socket
import re
import ssl
import urllib.request
import urllib.parse

from html.parser import HTMLParser
from collections import OrderedDict
from pathlib import Path
from io import BytesIO

import certifi

from config.settings import PROJECT_DIR
from agent.skill_manager import (
    save_skill,
    update_skill,
    read_skill,
    list_skills
)


ROOT = Path(PROJECT_DIR).resolve()


WEB_TIMEOUT = 15
MAX_PAGE_SIZE = 1_000_000
MAX_HTTP_RESPONSE_SIZE = 5_000_000
MAX_RETURN_CHARS = 12_000
MAX_SEARCH_RESULTS = 10


PAGE_CACHE = OrderedDict()
PAGE_RAW = OrderedDict()
MAX_CACHED_PAGES = 5



SSL_CONTEXT = ssl.create_default_context(
    cafile=certifi.where()
)



OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def calculate(expression):

    def evaluate(node):

        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value

        if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:

            if isinstance(node.op, ast.Pow):
                if abs(evaluate(node.right)) > 10:
                    raise ValueError("Exponent too large")

            return OPERATORS[type(node.op)](
                evaluate(node.left),
                evaluate(node.right)
            )

        if isinstance(node, ast.UnaryOp) and type(node.op) in OPERATORS:
            return OPERATORS[type(node.op)](evaluate(node.operand))

        raise ValueError("Unsupported mathematical expression")

    return evaluate(ast.parse(expression, mode="eval").body)


def safe_path(path):

    target = (ROOT / path).resolve()

    if not target.is_relative_to(ROOT):
        raise PermissionError("Access outside project directory denied")

    return target


def list_workspace(path="."):

    target = safe_path(path)

    if not target.is_dir():
        raise ValueError("Not a directory")

    return [
        {
            "name": item.name,
            "type": "directory" if item.is_dir() else "file"
        }
        for item in target.iterdir()
    ]


def read_workspace_file(path):

    target = safe_path(path)

    if not target.is_file():
        raise ValueError("File not found")

    if target.stat().st_size > 100_000:
        raise ValueError("File too large")

    return target.read_text(encoding="utf-8")






def validate_url(url):

    if not isinstance(url, str) or not url.strip():
        raise ValueError("Invalid URL")

    try:
        parsed = urllib.parse.urlsplit(url.strip())
        port = parsed.port
    except ValueError as error:
        raise ValueError("Invalid URL") from error

    if parsed.scheme not in ("http", "https"):
        raise ValueError("Only HTTP and HTTPS URLs are supported")

    if not parsed.hostname:
        raise ValueError("Invalid URL hostname")

    if parsed.username is not None or parsed.password is not None:
        raise ValueError("Put URL credentials in the auth argument, not the URL")

    allow_private = _truthy(os.environ.get("AI_AGENT_ALLOW_PRIVATE_NETWORK"), False)
    host = parsed.hostname.rstrip(".").lower()

    if not allow_private:
        try:
            addresses = [ipaddress.ip_address(host)]
        except ValueError:
            if host in ("localhost", "localhost.localdomain"):
                raise ValueError("Private and local network targets are disabled")
            try:
                addresses = [
                    ipaddress.ip_address(info[4][0].split("%", 1)[0])
                    for info in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
                ]
            except OSError as error:
                raise ValueError(f"Unable to resolve URL host: {host}") from error

        if not addresses or any(not address.is_global for address in addresses):
            raise ValueError("Private and local network targets are disabled")

    return url.strip()






class SafeRedirectHandler(urllib.request.HTTPRedirectHandler):

    def redirect_request(self, req, fp, code, msg, headers, newurl):

        validate_url(newurl)

        return super().redirect_request(
            req,
            fp,
            code,
            msg,
            headers,
            newurl
        )






class PageTextParser(HTMLParser):

    def __init__(self):

        super().__init__()

        self.parts = []
        self.skip_depth = 0

        self.ignored_tags = {
            "script",
            "style",
            "noscript",
            "svg"
        }

    def handle_starttag(self, tag, attrs):

        if tag in self.ignored_tags:
            self.skip_depth += 1

        elif self.skip_depth == 0 and tag in {
            "p", "div", "br", "li", "tr",
            "h1", "h2", "h3", "h4", "h5",
            "section", "article"
        }:
            self.parts.append("\n")

    def handle_endtag(self, tag):

        if tag in self.ignored_tags and self.skip_depth > 0:
            self.skip_depth -= 1

        elif self.skip_depth == 0 and tag in {
            "p", "div", "li", "tr",
            "h1", "h2", "h3", "h4", "h5",
            "section", "article"
        }:
            self.parts.append("\n")

    def handle_data(self, data):

        if self.skip_depth == 0 and data.strip():

            text = data.strip()

            if text:
                self.parts.append(text)

    def get_text(self):

        text = " ".join(self.parts)

        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r" *\n *", "\n", text)
        text = re.sub(r"\n{3,}", "\n\n", text)

        return text.strip()


def extract_page_text(content, content_type):

    charset_match = re.search(
        r"charset=([a-zA-Z0-9_-]+)",
        content_type,
        re.IGNORECASE
    )

    encoding = (
        charset_match.group(1)
        if charset_match
        else "utf-8"
    )

    try:
        decoded = content.decode(
            encoding,
            errors="replace"
        )

    except LookupError:
        decoded = content.decode(
            "utf-8",
            errors="replace"
        )

    if (
        "html" in content_type.lower()
        or "<html" in decoded[:1000].lower()
    ):

        parser = PageTextParser()
        parser.feed(decoded)

        return parser.get_text()

    return decoded.strip()


def _decode(content, content_type):
    m = re.search(r"charset=([a-zA-Z0-9_-]+)", content_type or "", re.I)
    try:
        return content.decode(m.group(1) if m else "utf-8", errors="replace")
    except LookupError:
        return content.decode("utf-8", errors="replace")


def _resolve(url):
    """Find the cached page for a URL (tolerates trailing slash / last page)."""
    if not PAGE_CACHE:
        raise ValueError("No page fetched yet. Call fetch_url first.")
    for key in (url, (url or "").rstrip("/"), (url or "").rstrip("/") + "/"):
        if key in PAGE_CACHE:
            return key
    return next(reversed(PAGE_CACHE))






def fetch_url(url):

    validate_url(url)

    opener = urllib.request.build_opener(
        SafeRedirectHandler(),
        urllib.request.HTTPSHandler(
            context=SSL_CONTEXT
        )
    )

    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/124.0 Safari/537.36"
            ),
            "Accept": (
                "text/html,application/xhtml+xml,text/plain,"
                "application/json,application/xml;q=0.9,*/*;q=0.8"
            ),
            "Accept-Encoding": "gzip"
        }
    )

    with opener.open(
        request,
        timeout=WEB_TIMEOUT
    ) as response:

        final_url = response.geturl()

        validate_url(final_url)

        content_type = response.headers.get(
            "Content-Type",
            ""
        )

        supported_types = (
            "text/",
            "application/json",
            "application/xml",
            "application/xhtml+xml",
            "application/javascript",
            "application/x-javascript",
            "application/ecmascript",
            "application/typescript"
        )

        if not any(
            item in content_type.lower()
            for item in supported_types
        ):
            raise ValueError(
                "Unsupported webpage content type"
            )

        content = response.read(MAX_PAGE_SIZE + 1)

        if len(content) > MAX_PAGE_SIZE:
            raise ValueError("Webpage exceeds the 1 MB size limit")

        if response.headers.get("Content-Encoding", "").lower() == "gzip":
            import gzip
            with gzip.GzipFile(fileobj=BytesIO(content)) as compressed:
                content = compressed.read(MAX_PAGE_SIZE + 1)

        if len(content) > MAX_PAGE_SIZE:
            raise ValueError(
                "Webpage exceeds the 1 MB size limit"
            )

        page_text = extract_page_text(
            content,
            content_type
        )

        if not page_text:
            raise ValueError(
                "No readable text found on webpage"
            )


        raw_html = _decode(content, content_type)

        PAGE_CACHE[url] = page_text
        PAGE_CACHE[final_url] = page_text
        PAGE_RAW[url] = raw_html
        PAGE_RAW[final_url] = raw_html

        PAGE_CACHE.move_to_end(final_url)

        while len(PAGE_CACHE) > MAX_CACHED_PAGES:
            PAGE_CACHE.popitem(last=False)

        while len(PAGE_RAW) > MAX_CACHED_PAGES:
            PAGE_RAW.popitem(last=False)

        return (
            f"Successfully fetched: {final_url}\n"
            f"Characters extracted: {len(page_text)}\n\n"
            f"PAGE CONTENT:\n"
            f"{page_text[:MAX_RETURN_CHARS]}"
        )






def search_page(
    url,
    query,
    use_regex=False,
    max_results=5
):

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Search query cannot be empty")

    key = _resolve(url)

    try:
        max_results = max(1, min(int(max_results), 50))
    except Exception:
        max_results = 5

    pattern = re.compile(
        query if use_regex else re.escape(query),
        re.IGNORECASE
    )


    matches = []

    for number, line in enumerate(PAGE_CACHE[key].splitlines(), start=1):
        if pattern.search(line):
            matches.append(f"Text line {number}: {line.strip()[:300]}")
            if len(matches) >= max_results:
                break

    if len(matches) < max_results:
        raw = PAGE_RAW.get(key, "")
        for m in pattern.finditer(raw):
            a = max(0, m.start() - 80)
            b = min(len(raw), m.end() + 120)
            snippet = raw[a:b].replace("\n", " ").strip()
            matches.append(f"HTML: ...{snippet}...")
            if len(matches) >= max_results:
                break

    if not matches:
        return (
            f"No matches found for: {query} (searched text and raw HTML of {key})"
        )

    return (
        f"Found {len(matches)} matches for '{query}' in {key}:\n\n"
        + "\n".join(matches)
    )


def find_links(url, pattern=""):
    """List links/resources in the fetched page's HTML.
    pattern: '.js', '.css', '.png', or any text. Empty = all."""

    key = _resolve(url)
    raw = PAGE_RAW.get(key, "")

    found = []


    for m in re.finditer(
        r"""\b(?:src|href|data-src|data-href|action|poster|srcset)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'<>`=]+))""",
        raw, re.I
    ):
        value = m.group(1) or m.group(2) or m.group(3)
        if value:
            found.append(value.strip())

    for m in re.finditer(r"""https?://[^\s"'<>)\\]+""", raw):
        found.append(m.group(0))


    exts = "js|mjs|jsx|ts|css|json|map|png|jpg|jpeg|gif|svg|webp|ico|woff2?|ttf|html?|php|xml|txt|pdf"
    for m in re.finditer(
        r"""["'`]((?:https?:)?//[^"'`\s<>]+|[A-Za-z0-9_\-./%@~]*\.(?:""" + exts + r""")(?:\?[^"'`\s<>]*)?)["'`]""",
        raw, re.I
    ):
        found.append(m.group(1))


    for m in re.finditer(r"""["'`](/[A-Za-z0-9_\-./%@~?=&]{1,200})["'`]""", raw):
        found.append(m.group(1))

    base = key if key.startswith("http") else url
    unique = []

    for item in found:
        if item.startswith(("javascript:", "mailto:", "data:", "#")):
            continue
        full = urllib.parse.urljoin(base, item.strip())
        if not full.startswith(("http://", "https://")):
            continue
        if full not in unique:
            unique.append(full)

    pattern = (pattern or "").strip()

    if pattern:
        if pattern.startswith("."):
            rx = re.compile(re.escape(pattern) + r"(?:[?#]|$)", re.I)
            unique = [u for u in unique if rx.search(u)]
        else:
            unique = [u for u in unique if pattern.lower() in u.lower()]

    if not unique:
        return (
            f"No links matching '{pattern or 'any'}' found in the HTML of {key}. "
            f"The page has no such resources."
        )

    return (
        f"{len(unique)} links matching '{pattern or 'any'}' in {key}:\n"
        + "\n".join(unique[:200])
    )






import base64
import json
import time
import shlex
import uuid
import zlib
import gzip
import textwrap
import http.client

LAST_USER_TEXT = ""

HTTP_METHOD_RE = r"(?:GET|POST|PUT|PATCH|DELETE|HEAD|OPTIONS|TRACE)"
BODY_LIMIT = 12000
SENSITIVE_HEADERS = {"authorization", "proxy-authorization", "cookie", "set-cookie"}


def _truthy(value, default=False):
    if isinstance(value, bool):
        return value
    if value is None or value == "":
        return default
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in ("1", "true", "yes", "y", "on"):
            return True
        if normalized in ("0", "false", "no", "n", "off"):
            return False
    raise ValueError("Expected a boolean value")


def _as_headers(value):
    """dict | JSON text | 'Name: value' lines | list -> dict. None value = delete."""

    if value is None or value == "":
        return {}

    if isinstance(value, str):
        text = value.strip()

        if text.startswith("{"):
            try:
                return _as_headers(json.loads(text))
            except Exception:
                pass

        value = [ln for ln in re.split(r"\r?\n", text) if ln.strip()]

    if isinstance(value, dict):
        return {
            str(k).strip(): (None if v is None else str(v))
            for k, v in value.items()
        }

    out = {}

    for item in value:
        if isinstance(item, dict):
            out.update(_as_headers(item))
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            out[str(item[0]).strip()] = str(item[1])
        else:
            text = str(item)
            if ":" in text:
                key, val = text.split(":", 1)
                out[key.strip()] = val.strip()

    return out


def _display_header(name, value):
    return "[redacted]" if name.lower() in SENSITIVE_HEADERS else value


def _qv(v):
    if isinstance(v, bool):
        return "true" if v else "false"
    if v is None:
        return ""
    return v


def _to_query(params):
    """params / form fields -> 'a=1&b=2' (accepts dict, pairs, JSON text, raw string)."""

    if params is None or params == "" or params == {} or params == []:
        return ""

    if isinstance(params, str):
        text = params.strip()

        if text.startswith("{") or text.startswith("["):
            try:
                return _to_query(json.loads(text))
            except Exception:
                pass

        return text.lstrip("?")

    if isinstance(params, dict):
        pairs = []
        for key, val in params.items():
            if isinstance(val, (list, tuple)):
                pairs.extend((key, _qv(x)) for x in val)
            else:
                pairs.append((key, _qv(val)))
    else:
        pairs = [(a, _qv(b)) for a, b in params]

    return urllib.parse.urlencode(pairs)


def _cookie_header(cookies):

    if not cookies:
        return ""

    if isinstance(cookies, dict):
        return "; ".join(f"{k}={v}" for k, v in cookies.items())

    if isinstance(cookies, str):
        text = cookies.strip()

        if text.startswith("{"):
            try:
                return _cookie_header(json.loads(text))
            except Exception:
                pass

        return text

    return "; ".join(str(c) for c in cookies)


def _auth_header(auth):

    if not auth:
        return None

    user = password = ""

    if isinstance(auth, dict):
        token = auth.get("token") or auth.get("bearer")
        if token:
            return "Bearer " + str(token)
        user = auth.get("username") or auth.get("user") or ""
        password = auth.get("password") or auth.get("pass") or ""

    elif isinstance(auth, (list, tuple)) and len(auth) == 2:
        user, password = auth

    else:
        text = str(auth).strip()

        if re.match(r"(?i)^(bearer|basic|token|digest|apikey)\s+\S", text):
            return text

        if ":" in text:
            user, password = text.split(":", 1)
        else:
            return text

    return "Basic " + base64.b64encode(
        f"{user}:{password}".encode()
    ).decode()


def _multipart(fields):

    boundary = "----NeuronFormBoundary" + uuid.uuid4().hex[:16]
    out = b""

    for name, val in fields.items():

        filename = ctype = None
        content = val

        if isinstance(val, str) and val.startswith("@"):
            val = {"path": val[1:]}

        if isinstance(val, dict):
            filename = val.get("filename")
            ctype = val.get("content_type")

            if val.get("path"):
                path = safe_path(val["path"])
                if not path.is_file():
                    raise ValueError("Upload file not found in the workspace")
                if path.stat().st_size > MAX_HTTP_RESPONSE_SIZE:
                    raise ValueError("Upload file exceeds the 5 MB size limit")
                content = path.read_bytes()
                filename = filename or path.name
            else:
                content = val.get("content", "")

        if isinstance(content, str):
            content = content.encode("utf-8")
        elif not isinstance(content, bytes):
            content = json.dumps(content).encode("utf-8")

        disposition = f'form-data; name="{name}"'

        if filename:
            disposition += f'; filename="{filename}"'

        out += f"--{boundary}\r\nContent-Disposition: {disposition}\r\n".encode()

        if ctype:
            out += f"Content-Type: {ctype}\r\n".encode()

        out += b"\r\n" + content + b"\r\n"

    out += f"--{boundary}--\r\n".encode()

    return out, f"multipart/form-data; boundary={boundary}"


def _decode_body(raw, headers):

    encoding = (headers.get("content-encoding") or "").lower()
    note = ""

    try:
        if "gzip" in encoding:
            with gzip.GzipFile(fileobj=BytesIO(raw)) as compressed:
                raw = compressed.read(MAX_HTTP_RESPONSE_SIZE + 1)
            if len(raw) > MAX_HTTP_RESPONSE_SIZE:
                raw = raw[:MAX_HTTP_RESPONSE_SIZE]
                note = "(decompressed body truncated at 5 MB)"
        elif "deflate" in encoding:
            try:
                raw = zlib.decompressobj().decompress(
                    raw, MAX_HTTP_RESPONSE_SIZE + 1
                )
            except zlib.error:
                raw = zlib.decompressobj(-zlib.MAX_WBITS).decompress(
                    raw, MAX_HTTP_RESPONSE_SIZE + 1
                )
            if len(raw) > MAX_HTTP_RESPONSE_SIZE:
                raw = raw[:MAX_HTTP_RESPONSE_SIZE]
                note = "(decompressed body truncated at 5 MB)"
        elif encoding in ("br", "zstd"):
            note = f"(body is {encoding}-compressed, not decoded)"
    except Exception:
        note = "(could not decompress body)"

    return raw, note


def _show_body(raw, headers):
    """Readable body text for the user (pretty JSON, binary summary)."""

    if not raw:
        return "(empty body)"

    raw, note = _decode_body(raw, headers)

    ctype = (headers.get("content-type") or "").lower()

    texty = (
        ctype.startswith("text/")
        or any(x in ctype for x in (
            "json", "xml", "javascript", "html", "yaml", "csv",
            "x-www-form-urlencoded", "svg"
        ))
        or not ctype
    ) and b"\x00" not in raw[:2000]

    if note and not texty:
        return note

    if not texty:
        return f"[binary data, {len(raw)} bytes, {ctype or 'unknown type'}]"

    match = re.search(r"charset=([\w-]+)", ctype)

    try:
        text = raw.decode(match.group(1) if match else "utf-8", errors="replace")
    except LookupError:
        text = raw.decode("utf-8", errors="replace")

    stripped = text.strip()

    if "json" in ctype or stripped[:1] in ("{", "["):
        try:
            text = json.dumps(
                json.loads(stripped),
                indent=2,
                ensure_ascii=False
            )
        except Exception:
            pass

    if len(text) > BODY_LIMIT:
        text = text[:BODY_LIMIT] + f"\n... [truncated, {len(text) - BODY_LIMIT} more chars]"

    return (note + "\n" if note else "") + text


def http_request(
    method="GET",
    url="",
    headers=None,
    params=None,
    body=None,
    json_body=None,
    form=None,
    multipart=None,
    cookies=None,
    auth=None,
    follow_redirects=False,
    verify_ssl=True,
    timeout=30,
    **extra
):
    """Send any HTTP request and return a clear request/response report."""

    local = {
        "method": method, "url": url, "headers": headers,
        "params": params, "body": body, "json_body": json_body,
        "form": form, "multipart": multipart, "cookies": cookies,
        "auth": auth, "follow_redirects": follow_redirects,
        "verify_ssl": verify_ssl, "timeout": timeout,
    }

    alias = {
        "data": "body", "payload": "body", "json": "json_body",
        "header": "headers", "query": "params", "cookie": "cookies",
        "verify": "verify_ssl", "allow_redirects": "follow_redirects",
        "redirects": "follow_redirects", "files": "multipart",
        "http_method": "method", "uri": "url", "endpoint": "url",
    }

    for key, val in extra.items():
        target = alias.get(key)

        if target in ("verify_ssl", "follow_redirects"):
            local[target] = val
        elif target and local[target] in (None, "", {}, []):
            local[target] = val

    method = str(local["method"] or "GET").upper().strip()
    url = str(local["url"] or "").strip()
    follow = _truthy(local["follow_redirects"], False)
    verify = _truthy(local["verify_ssl"], True)

    try:
        timeout = 30.0 if local["timeout"] is None else float(local["timeout"])
    except (TypeError, ValueError) as error:
        raise ValueError("timeout must be a number") from error
    if not 0.1 <= timeout <= 120:
        raise ValueError("timeout must be between 0.1 and 120 seconds")

    if not url:
        raise ValueError("url is required")

    if "://" not in url:
        local_host = re.match(
            r"(localhost|127\.|0\.0\.0\.0|\[::1\]|192\.168\.|10\.)", url
        )
        url = ("http://" if local_host else "https://") + url.lstrip("/")

    validate_url(url)

    if method not in {"GET", "HEAD", "OPTIONS", "POST", "PUT", "PATCH", "DELETE"}:
        raise ValueError("Unsupported HTTP method")

    url = url.split("#", 1)[0]

    query = _to_query(local["params"])

    if query:
        url += ("&" if "?" in url else "?") + query

    hdrs = {
        k: v for k, v in _as_headers(local["headers"]).items()
        if v is not None and not k.startswith(":")
    }

    def has(name):
        return any(k.lower() == name for k in hdrs)

    def set_default(name, value):
        if not has(name.lower()):
            hdrs[name] = value


    data = None
    body_val = local["body"]

    if local["multipart"]:
        data, ctype = _multipart(
            local["multipart"] if isinstance(local["multipart"], dict)
            else json.loads(local["multipart"])
        )
        for k in [k for k in hdrs if k.lower() == "content-type"]:
            del hdrs[k]
        hdrs["Content-Type"] = ctype

    elif local["json_body"] is not None:
        jb = local["json_body"]
        data = (jb if isinstance(jb, str) else json.dumps(jb, ensure_ascii=False)).encode("utf-8")
        set_default("Content-Type", "application/json")

    elif local["form"]:
        data = _to_query(local["form"]).encode("utf-8")
        set_default("Content-Type", "application/x-www-form-urlencoded")

    elif body_val is not None and body_val != "":
        if isinstance(body_val, bytes):
            data = body_val
        elif isinstance(body_val, (dict, list)):
            data = json.dumps(body_val, ensure_ascii=False).encode("utf-8")
            set_default("Content-Type", "application/json")
        else:
            data = str(body_val).encode("utf-8")

    if data is not None and len(data) > MAX_HTTP_RESPONSE_SIZE:
        raise ValueError("Request body exceeds the 5 MB size limit")


    cookie = _cookie_header(local["cookies"])

    if cookie:
        existing = next((k for k in hdrs if k.lower() == "cookie"), None)
        if existing:
            hdrs[existing] += "; " + cookie
        else:
            hdrs["Cookie"] = cookie

    auth_value = _auth_header(local["auth"])

    if auth_value and not has("authorization"):
        hdrs["Authorization"] = auth_value

    parsed0 = urllib.parse.urlsplit(url)

    set_default("User-Agent", "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36")
    set_default("Accept", "*/*")

    context = SSL_CONTEXT if verify else ssl._create_unverified_context()


    def host_of(u):
        p = urllib.parse.urlsplit(u)
        return p.netloc.rsplit("@", 1)[-1]

    display_url = urllib.parse.urlunsplit((
        parsed0.scheme,
        parsed0.netloc,
        parsed0.path,
        parsed0.query,
        "",
    ))
    report = [">>> REQUEST", f"{method} {display_url}"]

    if not has("host"):
        report.append(f"Host: {host_of(url)}")

    for k, v in hdrs.items():
        report.append(f"{k}: {_display_header(k, v)}")

    if data:
        try:
            shown = data.decode("utf-8")
            if len(shown) > 3000:
                shown = shown[:3000] + "..."
        except UnicodeDecodeError:
            shown = f"[binary {len(data)} bytes]"
        report += ["", f"BODY ({len(data)} bytes):", shown]


    started = time.time()
    chain = []
    cur_url, cur_method, cur_data, cur_hdrs = url, method, data, dict(hdrs)

    try:
        for _hop in range(11):

            p = urllib.parse.urlsplit(cur_url)
            path = (p.path or "/") + ("?" + p.query if p.query else "")

            if p.scheme == "https":
                conn = http.client.HTTPSConnection(
                    p.hostname, p.port, timeout=timeout, context=context
                )
            else:
                conn = http.client.HTTPConnection(
                    p.hostname, p.port, timeout=timeout
                )

            try:
                conn.request(cur_method, path, body=cur_data, headers=cur_hdrs)
                resp = conn.getresponse()
                raw = resp.read(MAX_HTTP_RESPONSE_SIZE + 1) if cur_method != "HEAD" else b""
                response_truncated = len(raw) > MAX_HTTP_RESPONSE_SIZE
                raw = raw[:MAX_HTTP_RESPONSE_SIZE]
                status, reason = resp.status, resp.reason
                resp_headers = resp.getheaders()
            finally:
                conn.close()

            lower = {}
            for k, v in resp_headers:
                lower.setdefault(k.lower(), v)

            location = lower.get("location")

            if follow and status in (301, 302, 303, 307, 308) and location:
                next_url = urllib.parse.urljoin(cur_url, location)
                validate_url(next_url)
                chain.append(f"{status} {cur_url} -> {next_url}")
                old_origin = urllib.parse.urlsplit(cur_url)
                new_origin = urllib.parse.urlsplit(next_url)
                if (
                    old_origin.scheme,
                    old_origin.hostname,
                    old_origin.port,
                ) != (
                    new_origin.scheme,
                    new_origin.hostname,
                    new_origin.port,
                ):
                    cur_hdrs = {
                        k: v for k, v in cur_hdrs.items()
                        if k.lower() not in (
                            "authorization", "cookie", "host", "proxy-authorization"
                        )
                    }
                cur_url = next_url

                if status == 303 or (status in (301, 302) and cur_method not in ("GET", "HEAD")):
                    cur_method, cur_data = "GET", None
                    cur_hdrs = {
                        k: v for k, v in cur_hdrs.items()
                        if k.lower() not in ("content-type", "content-length")
                    }
                continue

            break

    except Exception as error:
        raise RuntimeError(
            "\n".join(report)
            + f"\n\nRequest failed ({type(error).__name__}): {error}"
        )

    elapsed = time.time() - started


    try:
        ctype_full = lower.get("content-type", "")
        decoded, _ = _decode_body(raw, lower)
        if decoded and b"\x00" not in decoded[:2000]:
            text = extract_page_text(decoded, ctype_full)
            PAGE_CACHE[cur_url] = text or ""
            PAGE_RAW[cur_url] = _decode(decoded, ctype_full)
            while len(PAGE_CACHE) > MAX_CACHED_PAGES:
                PAGE_CACHE.popitem(last=False)
            while len(PAGE_RAW) > MAX_CACHED_PAGES:
                PAGE_RAW.popitem(last=False)
    except Exception:
        pass

    report += ["", "<<< RESPONSE"]

    if chain:
        report.append("REDIRECTS: " + " | ".join(chain))

    report.append(
        f"HTTP {status} {reason}  |  {elapsed:.2f}s  |  {len(raw)} bytes"
        + (f"  |  {lower.get('content-type')}" if lower.get("content-type") else "")
    )
    if response_truncated:
        report.append(f"Response body truncated at {MAX_HTTP_RESPONSE_SIZE} bytes.")

    for k, v in resp_headers:
        report.append(f"{k}: {_display_header(k, v)}")

    report += ["", "BODY:", _show_body(raw, lower)]

    return "\n".join(report)






def _ansi_c(match):
    inner = match.group(1)

    def rep(m):
        g = m.group(1)
        if g[0] in "xu":
            return chr(int(g[1:], 16))
        return {"n": "\n", "r": "\r", "t": "\t", "'": "'", '"': '"', "\\": "\\"}[g]

    return shlex.quote(
        re.sub(r"\\(x[0-9a-fA-F]{2}|u[0-9a-fA-F]{4}|[nrt'\"\\])", rep, inner)
    )


_CURL_VALUE = {
    "-X": "method", "--request": "method",
    "-H": "header", "--header": "header",
    "-d": "data", "--data": "data", "--data-raw": "data",
    "--data-binary": "data", "--data-ascii": "data",
    "--data-urlencode": "urlencode", "--json": "json",
    "-F": "form", "--form": "form", "--form-string": "form",
    "-u": "user", "--user": "user",
    "-b": "cookie", "--cookie": "cookie",
    "-A": "ua", "--user-agent": "ua",
    "-e": "referer", "--referer": "referer",
    "--url": "url", "-m": "timeout", "--max-time": "timeout",
    "-o": "skip", "--output": "skip", "-x": "skip", "--proxy": "skip",
    "--connect-timeout": "skip", "--cert": "skip", "--key": "skip",
    "--cacert": "skip", "-w": "skip", "--write-out": "skip",
    "-T": "skip", "--retry": "skip", "-K": "skip", "--resolve": "skip",
    "--interface": "skip", "-c": "skip", "-D": "skip", "--dump-header": "skip",
    "--proxy-user": "skip", "-E": "skip", "--oauth2-bearer": "bearer",
}

_CURL_BOOL = {
    "-L": "follow", "--location": "follow", "--location-trusted": "follow",
    "-k": "insecure", "--insecure": "insecure",
    "-I": "head", "--head": "head", "-G": "get", "--get": "get",
}


def _parse_curl(text):

    start = re.search(r"(?<![\w-])curl\s", text)
    s = text[start.start():]

    s = re.sub(r"\\\r?\n", " ", s)
    s = re.sub(r"\^\r?\n", " ", s)
    s = re.sub(r"`\r?\n", " ", s)
    s = s.replace("\r", "")
    s = re.sub(r"\$'((?:[^'\\]|\\.)*)'", _ansi_c, s, flags=re.S)

    tokens = shlex.split(s, posix=True)

    method = url = user = cookie = ua = referer = bearer = None
    headers, datas, jsons, forms, positional = {}, [], [], {}, []
    flags = {}
    timeout = None

    def apply(kind, val):
        nonlocal method, url, user, cookie, ua, referer, timeout, bearer

        if kind == "method":
            method = val.upper()
        elif kind == "header":
            if ":" in val:
                k, v = val.split(":", 1)
                headers[k.strip()] = v.strip()
        elif kind == "data":
            if val.startswith("@"):
                path = safe_path(val[1:])
                if not path.is_file():
                    raise ValueError("Upload file not found in the workspace")
                if path.stat().st_size > MAX_HTTP_RESPONSE_SIZE:
                    raise ValueError("Upload file exceeds the 5 MB size limit")
                val = path.read_text(encoding="utf-8")
            datas.append(val)
        elif kind == "urlencode":
            if "=" in val:
                k, v = val.split("=", 1)
                datas.append((k + "=" if k else "") + urllib.parse.quote(v, safe=""))
            else:
                datas.append(urllib.parse.quote(val, safe=""))
        elif kind == "json":
            jsons.append(val)
        elif kind == "form":
            if "=" in val:
                k, v = val.split("=", 1)
                if v.startswith("@"):
                    parts = v[1:].split(";")
                    item = {"path": parts[0]}
                    for extra in parts[1:]:
                        if extra.startswith("type="):
                            item["content_type"] = extra[5:]
                        elif extra.startswith("filename="):
                            item["filename"] = extra[9:]
                    forms[k] = item
                else:
                    forms[k] = v
        elif kind == "user":
            user = val
        elif kind == "cookie":
            cookie = val
        elif kind == "ua":
            ua = val
        elif kind == "referer":
            referer = val
        elif kind == "url":
            url = val
        elif kind == "timeout":
            try:
                timeout = float(val)
            except ValueError:
                pass
        elif kind == "bearer":
            bearer = val

    i = 1

    while i < len(tokens):
        tok = tokens[i]
        i += 1

        if tok.startswith("--"):
            name, eq, val = tok.partition("=")

            if name in _CURL_VALUE:
                if not eq:
                    val = tokens[i] if i < len(tokens) else ""
                    i += 1
                apply(_CURL_VALUE[name], val)
            elif name in _CURL_BOOL:
                flags[_CURL_BOOL[name]] = True

        elif tok.startswith("-") and len(tok) > 1:
            j = 1
            while j < len(tok):
                ch = "-" + tok[j]
                if ch in _CURL_VALUE:
                    val = tok[j + 1:]
                    if not val:
                        val = tokens[i] if i < len(tokens) else ""
                        i += 1
                    apply(_CURL_VALUE[ch], val)
                    break
                if ch in _CURL_BOOL:
                    flags[_CURL_BOOL[ch]] = True
                j += 1
        else:
            positional.append(tok)

    if not url:
        url = next(
            (p for p in positional if re.match(r"^(https?://|[\w.-]+\.[a-z]{2,}|localhost|\d+\.\d+\.\d+\.\d+)", p, re.I)),
            None
        )

    if not url:
        raise ValueError("no URL found in curl command")

    if "://" not in url:
        url = "http://" + url

    req = {"url": url}

    if flags.get("get") and datas:
        req["params"] = "&".join(datas)
        datas = []

    body = None

    if jsons:
        body = "".join(jsons)
        headers.setdefault("Content-Type", "application/json")
        headers.setdefault("Accept", "application/json")
    elif datas:
        body = "&".join(datas)
        if not any(k.lower() == "content-type" for k in headers):
            headers["Content-Type"] = "application/x-www-form-urlencoded"

    req["method"] = method or (
        "HEAD" if flags.get("head")
        else "POST" if (body is not None or forms)
        else "GET"
    )

    if forms:
        req["multipart"] = forms
    elif body is not None:
        req["body"] = body

    if ua:
        headers["User-Agent"] = ua
    if referer:
        headers["Referer"] = referer
    if bearer:
        headers["Authorization"] = "Bearer " + bearer
    if headers:
        req["headers"] = headers
    if user:
        req["auth"] = user
    if cookie and "=" in cookie:
        req["cookies"] = cookie
    if flags.get("follow"):
        req["follow_redirects"] = True
    if flags.get("insecure"):
        req["verify_ssl"] = False
    if timeout:
        req["timeout"] = timeout

    return req


def _parse_raw_http(text):

    match = re.search(
        r"(?m)^\s*(" + HTTP_METHOD_RE + r")\s+(\S+)\s+HTTP/[\d.]+\s*$", text
    )

    block = text[match.start():].replace("\r\n", "\n").lstrip("\n")
    head, _, body = block.partition("\n\n")
    lines = head.split("\n")

    first = re.match(r"\s*(\w+)\s+(\S+)", lines[0])
    method, target = first.group(1).upper(), first.group(2)

    headers = {}

    for line in lines[1:]:
        if ":" in line and not line.startswith(":"):
            k, v = line.split(":", 1)
            headers[k.strip()] = v.strip()

    lowered = {k.lower(): v for k, v in headers.items()}

    if re.match(r"https?://", target, re.I):
        url = target
    else:
        host = lowered.get("host", "")

        if not host:
            raise ValueError("raw HTTP request has no Host header")

        scheme = "https"

        for ref in (lowered.get("origin"), lowered.get("referer")):
            if ref and ref.lower().startswith("http://"):
                scheme = "http"
                break
            if ref and ref.lower().startswith("https://"):
                break
        else:
            if re.search(r":(80|8000|8080|3000|5000)$", host) or re.match(
                r"(localhost|127\.|192\.168\.|10\.)", host
            ):
                scheme = "http"

        url = f"{scheme}://{host}{target}"

    for key in [k for k in headers if k.lower() in ("host", "content-length")]:
        del headers[key]

    req = {"method": method, "url": url}

    if headers:
        req["headers"] = headers

    body = body.rstrip("\n")

    if body.strip():
        req["body"] = body

    return req




def _lit(node, env):
    try:
        return ast.literal_eval(node)
    except Exception:
        pass

    if isinstance(node, ast.Name):
        if node.id in env:
            return env[node.id]
        raise ValueError(f"unresolved variable '{node.id}'")

    if isinstance(node, ast.JoinedStr):
        out = ""
        for part in node.values:
            if isinstance(part, ast.Constant):
                out += str(part.value)
            else:
                out += str(_lit(part.value, env))
        return out

    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        a, b = _lit(node.left, env), _lit(node.right, env)
        if isinstance(a, str) or isinstance(b, str):
            return str(a) + str(b)
        return a + b

    if isinstance(node, ast.Dict):
        return {
            _lit(k, env): _lit(v, env)
            for k, v in zip(node.keys, node.values) if k is not None
        }

    if isinstance(node, (ast.List, ast.Tuple)):
        return [_lit(e, env) for e in node.elts]

    if isinstance(node, ast.Call):
        fname = (
            node.func.attr if isinstance(node.func, ast.Attribute)
            else getattr(node.func, "id", "")
        )
        if fname == "dumps" and node.args:
            return json.dumps(_lit(node.args[0], env))
        if fname == "HTTPBasicAuth":
            return [_lit(a, env) for a in node.args]
        if fname == "str" and node.args:
            return str(_lit(node.args[0], env))
        if fname == "dict":
            return {kw.arg: _lit(kw.value, env) for kw in node.keywords}

    raise ValueError("unsupported expression in code")


def _extract_python(text):

    blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", text, re.S)

    for cand in blocks + [text]:
        try:
            code = textwrap.dedent(cand)
            ast.parse(code)
            return code
        except SyntaxError:
            continue

    lines = text.splitlines()

    if len(lines) > 300:
        raise ValueError("code too long")

    for i in range(len(lines)):
        for j in range(len(lines), i, -1):
            chunk = textwrap.dedent("\n".join(lines[i:j]))
            if not re.search(r"\.(get|post|put|patch|delete|head|options|request)\s*\(", chunk):
                continue
            try:
                ast.parse(chunk)
                return chunk
            except SyntaxError:
                continue

    raise ValueError("no valid Python code found")


def _parse_python(text):

    tree = ast.parse(_extract_python(text))
    env = {}

    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
        ):
            try:
                env[node.targets[0].id] = _lit(node.value, env)
            except Exception:
                pass

    methods = ("get", "post", "put", "patch", "delete", "head", "options", "request")

    for node in ast.walk(tree):

        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in methods
        ):
            continue

        args = list(node.args)
        kws = {kw.arg: kw.value for kw in node.keywords if kw.arg}

        try:
            if node.func.attr == "request":
                method = str(_lit(args[0] if args else kws["method"], env)).upper()
                url_node = args[1] if len(args) > 1 else kws["url"]
            else:
                method = node.func.attr.upper()
                url_node = args[0] if args else kws["url"]

            url = _lit(url_node, env)
        except Exception:
            continue

        if not isinstance(url, str) or "://" not in url:
            continue

        req = {"method": method, "url": url}

        if "headers" in kws:
            req["headers"] = _lit(kws["headers"], env)
        if "params" in kws:
            req["params"] = _lit(kws["params"], env)
        if "json" in kws:
            req["json_body"] = _lit(kws["json"], env)
        if "data" in kws:
            val = _lit(kws["data"], env)
            if isinstance(val, dict):
                req["form"] = val
            else:
                req["body"] = val
        if "content" in kws:
            req["body"] = _lit(kws["content"], env)
        if "cookies" in kws:
            req["cookies"] = _lit(kws["cookies"], env)
        if "auth" in kws:
            req["auth"] = _lit(kws["auth"], env)
        if "timeout" in kws:
            try:
                req["timeout"] = float(_lit(kws["timeout"], env))
            except Exception:
                pass
        if "verify" in kws:
            req["verify_ssl"] = bool(_lit(kws["verify"], env))
        if "files" in kws:
            files = {}
            for k, v in _lit(kws["files"], env).items():
                if isinstance(v, (list, tuple)) and len(v) >= 2:
                    files[k] = {
                        "filename": v[0], "content": v[1],
                        **({"content_type": v[2]} if len(v) > 2 else {})
                    }
                else:
                    files[k] = v
            req["multipart"] = files

        if "allow_redirects" in kws:
            req["follow_redirects"] = bool(_lit(kws["allow_redirects"], env))
        elif method != "HEAD":
            req["follow_redirects"] = True

        return req

    raise ValueError("no requests/httpx call with a full URL found")




def _balanced(s, start):
    pairs = {"(": ")", "[": "]", "{": "}"}
    stack, quote, i = [], None, start

    while i < len(s):
        c = s[i]
        if quote:
            if c == "\\":
                i += 2
                continue
            if c == quote:
                quote = None
        elif c in "\"'`":
            quote = c
        elif c in pairs:
            stack.append(pairs[c])
        elif stack and c == stack[-1]:
            stack.pop()
            if not stack:
                return i
        i += 1

    raise ValueError("unbalanced brackets in code")


def _split_top(s):
    parts, buf, depth, quote, i = [], "", 0, None, 0

    while i < len(s):
        c = s[i]
        if quote:
            buf += c
            if c == "\\" and i + 1 < len(s):
                buf += s[i + 1]
                i += 2
                continue
            if c == quote:
                quote = None
        elif c in "\"'`":
            quote = c
            buf += c
        elif c in "([{":
            depth += 1
            buf += c
        elif c in ")]}":
            depth -= 1
            buf += c
        elif c == "," and depth == 0:
            parts.append(buf.strip())
            buf = ""
        else:
            buf += c
        i += 1

    if buf.strip():
        parts.append(buf.strip())

    return parts


def _js_normalize(s, jsvars, jsobjs, depth=0):
    """JavaScript object/array/string literal -> JSON text."""

    out, i, n, last = [], 0, len(s), ""

    while i < n:
        c = s[i]

        if c in "\"'`":
            q = c
            i += 1
            buf = []
            while i < n and s[i] != q:
                if s[i] == "\\" and i + 1 < n:
                    buf.append({"n": "\n", "t": "\t", "r": "\r"}.get(s[i + 1], s[i + 1]))
                    i += 2
                    continue
                buf.append(s[i])
                i += 1
            i += 1
            text = "".join(buf)
            if q == "`":
                text = re.sub(
                    r"\$\{\s*(\w+)\s*\}",
                    lambda m: str(jsvars.get(m.group(1), m.group(0))),
                    text
                )
            out.append(json.dumps(text, ensure_ascii=False))
            last = '"'

        elif s.startswith("//", i):
            while i < n and s[i] != "\n":
                i += 1

        elif s.startswith("/*", i):
            end = s.find("*/", i + 2)
            i = n if end == -1 else end + 2

        elif c.isalpha() or c in "_$":
            j = i
            while j < n and (s[j].isalnum() or s[j] in "_$"):
                j += 1
            word = s[i:j]
            k = j
            while k < n and s[k] in " \t\r\n":
                k += 1

            if k < n and s[k] == ":" and last in ("{", ",", ""):
                out.append(json.dumps(word))
            elif word in ("true", "false", "null"):
                out.append(word)
            elif word == "undefined":
                out.append("null")
            elif word in jsvars:
                out.append(json.dumps(jsvars[word]))
            elif word in jsobjs and depth < 5:
                out.append(_js_normalize(jsobjs[word], jsvars, jsobjs, depth + 1))
            else:
                raise ValueError(f"unresolved variable '{word}'")

            last = "x"
            i = j

        else:
            out.append(c)
            if not c.isspace():
                last = c
            i += 1

    return re.sub(r",(\s*[}\]])", r"\1", "".join(out))


def _js_wrap(expr):
    """JSON.stringify(x) -> {"__json__": x};  new URLSearchParams(x) -> {"__form__": x}"""

    s = expr

    for pattern, tag in (
        (r"JSON\.stringify\s*\(", "__json__"),
        (r"new\s+URLSearchParams\s*\(", "__form__"),
    ):
        while True:
            m = re.search(pattern, s)
            if not m:
                break
            a = m.end() - 1
            b = _balanced(s, a)
            args = _split_top(s[a + 1:b])
            first = args[0] if args else "null"
            s = s[:m.start()] + '{"' + tag + '": ' + first + "}" + s[b + 1:]

    return s


def _js_vars(text):

    jsvars, jsobjs = {}, {}

    for m in re.finditer(
        r"""(?:const|let|var)\s+(\w+)\s*=\s*("(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*'|`(?:[^`\\]|\\.)*`)\s*;?""",
        text
    ):
        try:
            jsvars[m.group(1)] = json.loads(
                _js_normalize(m.group(2), jsvars, jsobjs)
            )
        except Exception:
            pass

    for m in re.finditer(r"(?:const|let|var)\s+(\w+)\s*=\s*([\[{])", text):
        try:
            a = m.end() - 1
            b = _balanced(text, a)
            jsobjs[m.group(1)] = _js_wrap(text[a:b + 1])
        except Exception:
            pass

    return jsvars, jsobjs


def _js_value(expr, jsvars, jsobjs):
    return json.loads(_js_normalize(_js_wrap(expr), jsvars, jsobjs))


def _js_body(val, req):
    if isinstance(val, dict) and "__json__" in val:
        req["json_body"] = val["__json__"]
    elif isinstance(val, dict) and "__form__" in val:
        req["form"] = val["__form__"]
    elif isinstance(val, (dict, list)):
        req["json_body"] = val
    elif val is not None:
        req["body"] = val


def _parse_js_fetch(text):

    jsvars, jsobjs = _js_vars(text)
    m = re.search(r"\bfetch\s*\(", text)
    a = m.end() - 1
    b = _balanced(text, a)
    args = _split_top(text[a + 1:b])

    url = _js_value(args[0], jsvars, jsobjs)
    opts = _js_value(args[1], jsvars, jsobjs) if len(args) > 1 else {}

    if not isinstance(url, str):
        raise ValueError("fetch URL is not a string")

    req = {"method": str(opts.get("method", "GET")).upper(), "url": url, "follow_redirects": True}

    if opts.get("headers"):
        req["headers"] = opts["headers"]

    _js_body(opts.get("body"), req)

    return req


def _parse_js_axios(text):

    jsvars, jsobjs = _js_vars(text)
    m = re.search(r"\baxios(?:\.(get|post|put|patch|delete|head|options|request))?\s*\(", text)
    a = m.end() - 1
    b = _balanced(text, a)
    args = _split_top(text[a + 1:b])
    kind = m.group(1)

    config, data, url = {}, None, None

    if kind in (None, "request"):
        config = _js_value(args[0], jsvars, jsobjs)
        url = config.get("url")
        method = str(config.get("method", "GET")).upper()
        data = config.get("data")
    else:
        method = kind.upper()
        url = _js_value(args[0], jsvars, jsobjs)
        if kind in ("post", "put", "patch"):
            if len(args) > 1:
                data = _js_value(args[1], jsvars, jsobjs)
            if len(args) > 2:
                config = _js_value(args[2], jsvars, jsobjs)
        elif len(args) > 1:
            config = _js_value(args[1], jsvars, jsobjs)

    if config.get("baseURL") and url and "://" not in url:
        url = config["baseURL"].rstrip("/") + "/" + url.lstrip("/")

    if data is None:
        data = config.get("data")

    req = {"method": method, "url": url, "follow_redirects": True}

    if config.get("headers"):
        req["headers"] = config["headers"]
    if config.get("params"):
        req["params"] = config["params"]
    if config.get("auth"):
        req["auth"] = config["auth"]
    if config.get("timeout"):
        req["timeout"] = float(config["timeout"]) / 1000.0

    _js_body(data, req)

    return req


_PARSERS = [
    ("curl", lambda t: re.search(r"(?<![\w-])curl\s", t), _parse_curl),
    ("raw HTTP", lambda t: re.search(
        r"(?m)^\s*" + HTTP_METHOD_RE + r"\s+\S+\s+HTTP/[\d.]+\s*$", t
    ), _parse_raw_http),
    ("Python", lambda t: re.search(
        r"\b\w+\.(get|post|put|patch|delete|head|options|request)\s*\(", t
    ) and re.search(r"(requests|httpx|session|client)", t, re.I), _parse_python),
    ("axios", lambda t: re.search(r"\baxios\b", t), _parse_js_axios),
    ("fetch", lambda t: re.search(r"\bfetch\s*\(", t), _parse_js_fetch),
]


def _parse_any(text):

    text = str(text or "")
    blocks = re.findall(r"```[\w+#-]*[ \t]*\n(.*?)```", text, re.S)
    errors = []

    for candidate in blocks + [text]:
        for name, test, parser in _PARSERS:
            if test(candidate):
                try:
                    return parser(candidate)
                except Exception as error:
                    errors.append(f"{name}: {error}")

    if errors:
        raise ValueError(
            "Could not parse request (" + "; ".join(errors)
            + "). Translate it into http_request arguments yourself."
        )

    raise ValueError(
        "Unrecognized request format. Translate it into http_request arguments yourself."
    )


def parse_request(request_text=""):
    """Convert a pasted request (curl / raw HTTP / Python / fetch / axios) into
    http_request fields, without sending it."""

    text = request_text if len(str(request_text).strip()) > 10 else LAST_USER_TEXT

    return json.dumps(_parse_any(text), indent=2, ensure_ascii=False)


def _deep_replace(value, old, new):
    if isinstance(value, str):
        return value.replace(old, new)
    if isinstance(value, dict):
        return {
            _deep_replace(k, old, new): _deep_replace(v, old, new)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [_deep_replace(v, old, new) for v in value]
    return value


def send_raw_request(request_text="", overrides=None, replace=None):
    """Parse a pasted request in any supported shape, optionally edit it, send it.

    overrides: http_request fields to change, e.g.
        {"method": "PUT", "headers": {"X-Test": "1", "Cookie": null}, "json_body": {...}}
        (header value null = remove that header)
    replace: text swaps over url/headers/body, e.g. {"id=5": "id=9"}
    """

    text = request_text if len(str(request_text).strip()) > 10 else LAST_USER_TEXT
    req = _parse_any(text)

    if isinstance(overrides, str) and overrides.strip():
        try:
            overrides = json.loads(overrides)
        except Exception:
            raise ValueError("overrides must be a JSON object")

    alias = {
        "data": "body", "json": "json_body", "header": "headers",
        "query": "params", "cookie": "cookies", "verify": "verify_ssl",
        "allow_redirects": "follow_redirects", "files": "multipart",
    }

    for key, val in (overrides or {}).items():
        key = alias.get(key, key)

        if key == "headers":
            merged = _as_headers(req.get("headers"))
            for hk, hv in _as_headers(val).items():
                for existing in [k for k in merged if k.lower() == hk.lower()]:
                    del merged[existing]
                if hv is not None:
                    merged[hk] = hv
            req["headers"] = merged
            continue

        if key in ("body", "json_body", "form", "multipart"):
            for other in ("body", "json_body", "form", "multipart"):
                req.pop(other, None)

        req[key] = val

    if isinstance(replace, str) and replace.strip():
        try:
            replace = json.loads(replace)
        except Exception:
            replace = None

    pairs = []

    if isinstance(replace, dict):
        pairs = list(replace.items())
    elif isinstance(replace, list):
        pairs = [
            (r.get("find"), r.get("replace", ""))
            for r in replace if isinstance(r, dict) and r.get("find")
        ]

    for old, new in pairs:
        for key in list(req):
            if key in ("follow_redirects", "verify_ssl", "timeout", "method"):
                continue
            val = req[key]
            if key in ("json_body", "form", "multipart", "params") and not isinstance(val, str):
                try:
                    dumped = json.dumps(val).replace(
                        json.dumps(str(old))[1:-1], json.dumps(str(new))[1:-1]
                    )
                    req[key] = json.loads(dumped)
                    continue
                except Exception:
                    pass
            req[key] = _deep_replace(val, str(old), str(new))

    return http_request(**req)






def get_datetime(timezone=""):
    from datetime import datetime
    from zoneinfo import ZoneInfo

    fmt = "%A, %d %B %Y, %I:%M %p %Z"

    if timezone:
        return datetime.now(ZoneInfo(timezone)).strftime(fmt)

    return datetime.now().astimezone().strftime(fmt)






def create_skill(name, description, instructions):
    return save_skill(name, description, instructions)


def update_existing_skill(name, description, instructions):
    return update_skill(name, description, instructions)


def read_existing_skill(name):
    return read_skill(name)


def get_skills():
    return str(list_skills())






TOOL_SCHEMAS = [

    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Calculate a mathematical expression.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string"}
                },
                "required": ["expression"]
            }
        }
    },

    {
        "type": "function",
        "function": {
            "name": "list_workspace",
            "description": "List files and folders in the project workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"}
                }
            }
        }
    },

    {
        "type": "function",
        "function": {
            "name": "read_workspace_file",
            "description": "Read a text file inside the project workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"}
                },
                "required": ["path"]
            }
        }
    },

    {
        "type": "function",
        "function": {
            "name": "create_skill",
            "description": "Create and permanently save a new reusable skill. Do not overwrite existing skills.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "description": {"type": "string"},
                    "instructions": {"type": "string"}
                },
                "required": [
                    "name",
                    "description",
                    "instructions"
                ]
            }
        }
    },

    {
        "type": "function",
        "function": {
            "name": "update_skill",
            "description": "Improve or update an existing installed skill.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "description": {"type": "string"},
                    "instructions": {"type": "string"}
                },
                "required": [
                    "name",
                    "description",
                    "instructions"
                ]
            }
        }
    },

    {
        "type": "function",
        "function": {
            "name": "read_skill",
            "description": "Read the complete instructions of an installed skill.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"}
                },
                "required": ["name"]
            }
        }
    },

    {
        "type": "function",
        "function": {
            "name": "get_skills",
            "description": "List all installed skills.",
            "parameters": {
                "type": "object",
                "properties": {}
            }
        }
    },

    {
        "type": "function",
        "function": {
            "name": "http_request",
            "description": "Send ANY HTTP request (GET, POST, PUT, PATCH, DELETE, HEAD, OPTIONS...) with custom headers, query params, body, JSON, form data, multipart, cookies, auth. Returns a clear report of the request sent and the full response (status, headers, body). Use this whenever the user wants to send/replay/test a request or call an API.",
            "parameters": {
                "type": "object",
                "properties": {
                    "method": {"type": "string"},
                    "url": {"type": "string"},
                    "headers": {"type": "object", "description": "header name -> value"},
                    "params": {"type": "object", "description": "query string params"},
                    "body": {"type": "string", "description": "raw request body text"},
                    "json_body": {"description": "JSON body (object/array); sets Content-Type: application/json"},
                    "form": {"type": "object", "description": "application/x-www-form-urlencoded fields"},
                    "multipart": {"type": "object", "description": "multipart/form-data fields; value text, or {filename, content, content_type} or {path}"},
                    "cookies": {"type": "object"},
                    "auth": {"type": "string", "description": "'user:pass' for Basic, or a full Authorization value like 'Bearer xxx'"},
                    "follow_redirects": {"type": "boolean"},
                    "verify_ssl": {"type": "boolean"},
                    "timeout": {"type": "number"}
                },
                "required": ["url"]
            }
        }
    },

    {
        "type": "function",
        "function": {
            "name": "send_raw_request",
            "description": "Take the request the user pasted (curl, raw HTTP, Python requests/httpx, JavaScript fetch/axios) and send it. It reads the user's message itself, so request_text can be left empty. To edit before sending use overrides (fields to change; header value null removes a header) and/or replace (text swaps like {\"id=5\": \"id=9\"}).",
            "parameters": {
                "type": "object",
                "properties": {
                    "request_text": {"type": "string"},
                    "overrides": {"type": "object"},
                    "replace": {"type": "object"}
                }
            }
        }
    },

    {
        "type": "function",
        "function": {
            "name": "parse_request",
            "description": "Convert a pasted request (curl, raw HTTP, Python requests, JS fetch/axios) into normalized fields (method, url, headers, body...) WITHOUT sending it. Use to explain, convert to another language, or inspect a request.",
            "parameters": {
                "type": "object",
                "properties": {
                    "request_text": {"type": "string"}
                }
            }
        }
    },

    {
        "type": "function",
        "function": {
            "name": "get_datetime",
            "description": "Get the current real date and time. Optional IANA timezone like Africa/Cairo.",
            "parameters": {
                "type": "object",
                "properties": {
                    "timezone": {"type": "string"}
                }
            }
        }
    },

    {
        "type": "function",
        "function": {
            "name": "fetch_url",
            "description": "Fetch an HTTP/HTTPS page or file (HTML, JS, CSS, JSON, text) and extract its text. Works for full URLs and for paths found in a page once joined to the domain. The page is cached for subsequent searches.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string"}
                },
                "required": ["url"]
            }
        }
    },

    {
        "type": "function",
        "function": {
            "name": "find_links",
            "description": "List links and resources (.js, .css, images, any URL) found in a previously fetched page's HTML. pattern examples: '.js', '.css', 'api'. Use this to get script/JS/CSS/image/links of a page. Call fetch_url first.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string"},
                    "pattern": {"type": "string"}
                },
                "required": ["url"]
            }
        }
    },

    {
        "type": "function",
        "function": {
            "name": "search_page",
            "description": "Search a previously fetched webpage (readable text AND raw HTML) for keywords or regex. Call fetch_url first.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string"},
                    "query": {"type": "string"},
                    "use_regex": {"type": "boolean"},
                    "max_results": {"type": "integer"}
                },
                "required": [
                    "url",
                    "query"
                ]
            }
        }
    }

]


AVAILABLE_TOOLS = {
    "calculate": calculate,
    "list_workspace": list_workspace,
    "read_workspace_file": read_workspace_file,
    "create_skill": create_skill,
    "update_skill": update_existing_skill,
    "read_skill": read_existing_skill,
    "get_skills": get_skills,
    "fetch_url": fetch_url,
    "get_datetime": get_datetime,
    "http_request": http_request,
    "send_raw_request": send_raw_request,
    "parse_request": parse_request,
    "search_page": search_page,
    "find_links": find_links
}


def execute_tool(name, arguments):

    if name not in AVAILABLE_TOOLS:
        return "Error: Unknown tool"

    try:

        result = AVAILABLE_TOOLS[name](**arguments)

        return str(result)

    except Exception as error:

        return f"Tool error: {error}"