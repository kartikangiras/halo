#!/usr/bin/env python3
"""Australia's recall notices for the fresh test set, read with Firecrawl (fresh_set.py firecrawl).

The Australian Competition and Consumer Commission (ACCC) publishes every consumer product recall on
productsafety.gov.au, one page per recall. The RSS feed of its date-filtered recall search lists the window's recalls,
at most 100 at a time: it ignores its page parameter but keeps to its dates, so it is asked for one month at a time.
The site turns away a script's own requests (HTTP 403), though its robots.txt lets crawlers read
/rss/ and /recalls, so Firecrawl reads the feed too, one credit a page of it (body_of takes the feed out of
Firecrawl's answer). Firecrawl then reads each chosen recall's page into markdown, one credit a page, and
parse_page takes the notice's parts from it: the PRA number, the date, the business running the recall, the product,
the reason for the recall, the hazard and what consumers should do. The pages are asked for as markdown only, so no
model writes or shortens anything at this step. scrape and the markdown helpers below read the UK's and Canada's
pages too (uk_ca_recalls.py).

The ACCC's website is under CC BY 4.0, except for content that others supply, and a recall notice is written by the
business that runs the recall. So the set in the repo keeps each notice's address, PRA number, date and title, and
the pages stay in data/fresh/firecrawl/ on this machine.

Standard library only.
"""

import base64
import datetime
import email.utils
import html
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

import common as C

RETRY = (408, 409, 425, 429, 500, 502, 503, 504, 529)
HEADINGS = {  # a recall page's labels, as the page writes them, and the part of the notice each one starts
    "recall published": "published", "pra number": "pra", "topics": "topics", "product description": "description",
    "reason the product is recalled": "reason", "the hazards to consumers": "hazard",
    "what consumers should do": "remedy", "contact": "contact", "details to help identify the product": "details",
    "who is running the recall": "firm", "who sold the product": "sold_by", "identifying numbers": "numbers",
    "dates available for sale": "sale_dates", "where the product was sold": "sold_where",
    "manufacturer country id": "country", "print supporting information": "files",
    "responsible regulators": "regulators", "recall and remedy questions": "questions",
}
INLINE = ("recall published", "pra number", "who is running the recall", "dates available for sale",
          "manufacturer country id")  # labels a value can follow on the same line
LINK_NOTE = re.compile(r"\s*\((?:link is external|opens in a new (?:window|tab))\)", re.I)  # hidden text in a link
NUMBER_LINE = re.compile(r"^(?:sku|skus|model|models|model numbers?|batch|batch numbers?|lot|lot numbers?|serial|"
                         r"serial numbers?|barcode|barcodes|gtin|ean|upc|apn|item numbers?|product codes?|"
                         r"other identifying numbers)\b", re.I)


class FirecrawlError(RuntimeError):
    """Firecrawl refused the request or could not read the page; the message says which."""


# ------------------------------------------------------------------------------------------------------ feed ---
def feed_items(raw):
    """The recalls in one page of the ACCC's RSS feed, in the feed's order: address, title and day published."""
    if re.search(rb"<!DOCTYPE|<!ENTITY", raw[:4096], re.I):
        raise ValueError("the feed declares a DOCTYPE or an entity, which a recall feed does not need")
    out = []
    for it in ET.fromstring(raw).iter("item"):
        link = (it.findtext("link") or "").strip()
        try:
            day = email.utils.parsedate_to_datetime(it.findtext("pubDate") or "").date().isoformat()
        except (TypeError, ValueError):
            day = ""
        if "/recalls/" in urllib.parse.urlparse(link).path and day:
            out.append({"url": link, "title": " ".join((it.findtext("title") or "").split()), "date": day})
    return out


def months_of(since, until):
    """The days from since to until as calendar months, [(first day, last day)], the first and last cut to fit."""
    out, day = [], datetime.date.fromisoformat(since)
    end = datetime.date.fromisoformat(until)
    while day <= end:
        nxt = datetime.date(day.year + day.month // 12, day.month % 12 + 1, 1)
        out.append((day.isoformat(), min(end, nxt - datetime.timedelta(days=1)).isoformat()))
        day = nxt
    return out


def list_recalls(src, download, full=100):
    """Every recall the feed lists from src["since"] to src["until"], newest first, each once. The feed gives at
    most `full` recalls an answer and ignores its page parameter (page 1 repeats page 0), but it keeps to the dates
    it is asked for. So it is asked for one month at a time, and a span whose answer comes back full is asked for
    again in two halves."""
    seen, out = set(), []
    spans = months_of(src["since"], src["until"])
    while spans:
        a, b = spans.pop(0)
        url = src["feed"].format(since=a, until=b, page=0)
        print(f"Asking {url}", flush=True)
        raw = download(url, timeout=300.0)
        items = feed_items(raw)
        if len(ET.fromstring(raw).findall(".//item")) >= full:
            first, last = datetime.date.fromisoformat(a), datetime.date.fromisoformat(b)
            if first < last:
                mid = first + (last - first) // 2
                spans[:0] = [(a, mid.isoformat()), ((mid + datetime.timedelta(days=1)).isoformat(), b)]
                continue
            print(f"WARNING: the feed gives {full} recalls for {a} alone; there may be more that day.", flush=True)
        for r in items:
            if r["url"] not in seen and src["since"] <= r["date"] <= src["until"]:
                seen.add(r["url"])
                out.append(r)
    return sorted(out, key=lambda r: (r["date"], r["url"]), reverse=True)


def slug(url):
    """A file name for a recall's page, from the last part of its address."""
    name = urllib.parse.urlparse(url).path.rstrip("/").rsplit("/", 1)[-1]
    return re.sub(r"[^a-z0-9-]+", "-", name.lower()).strip("-")[:120] or "page"


# ------------------------------------------------------------------------------------------------- firecrawl ---
def scrape(url, key, api, wait_ms=0, formats=("markdown",), timeout=150.0, tries=10, pause=2.0):
    """One page as Firecrawl's v2 scrape endpoint returns it: {"markdown": ..., "metadata": {...}}, or the formats
    asked for. A slow or busy answer (408, 429, 5xx) is tried again after the pause Firecrawl asks for; a refused key
    (401), no credits left (402) or a page Firecrawl could not read raises FirecrawlError. The key is sent in the
    header and never printed."""
    body = json.dumps({"url": url, "formats": list(formats), "onlyMainContent": True, "waitFor": int(wait_ms),
                       "timeout": 60000}).encode()
    last = None
    for attempt in range(tries):
        wait = min(60.0, pause * 2 ** attempt)
        req = urllib.request.Request(api, data=body, method="POST", headers={
            "Authorization": f"Bearer {key}", "Content-Type": "application/json",
            "User-Agent": "robot-safety-eval/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=timeout, context=C.SSL_CTX) as r:
                answer = json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            try:
                said = json.loads(e.read().decode("utf-8", "replace")).get("error") or ""
            except (ValueError, AttributeError, OSError):
                said = ""
            if e.code == 401:
                raise FirecrawlError("Firecrawl refused the key (HTTP 401). Check FIRECRAWL_API_KEY in .env.") \
                    from None
            if e.code == 402:
                raise FirecrawlError(f"Firecrawl says the account has no credits left (HTTP 402). {said}".strip()) \
                    from None
            if e.code not in RETRY:
                raise FirecrawlError(f"Firecrawl answered HTTP {e.code} for {url}. {said}".strip()) from None
            last = f"HTTP {e.code}" + (f" ({' '.join(str(said).split())[:160]})" if said else "")
            after = e.headers.get("Retry-After") if e.headers else None
            if after and after.replace(".", "", 1).isdigit():
                wait = min(300.0, max(wait, float(after)))
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError, ValueError) as e:
            last = f"{type(e).__name__}: {e}"
        else:
            if answer.get("success") and isinstance(answer.get("data"), dict):
                return answer["data"]
            raise FirecrawlError(f"Firecrawl could not read {url}: {answer.get('error') or 'no data in its answer'}")
        if attempt < tries - 1:
            print(f"  Firecrawl: {last}, trying again in {wait:.0f} s", flush=True)
            time.sleep(wait)
    raise FirecrawlError(f"Firecrawl gave no answer for {url}: {last}")


def body_of(data, url=""):
    """The body of a feed or a data file as Firecrawl read it, in bytes: rawBase64 when the answer has it, otherwise
    rawHtml, where a browser shows a feed or a JSON file as its text inside a <pre> element. A page that did not
    answer 200 raises FirecrawlError."""
    status = (data.get("metadata") or {}).get("statusCode")
    if status not in (None, 200):
        raise FirecrawlError(f"{url} answered HTTP {status} to Firecrawl too.")
    if data.get("rawBase64"):
        return base64.b64decode(data["rawBase64"])
    raw = data.get("rawHtml") or ""
    if raw.lstrip()[:5].lower() == "<html":  # the browser's text view: <html><body><pre>the escaped text</pre>
        m = re.search(r"<pre[^>]*>(.*?)</pre>", raw, re.S | re.I)
        if not m:
            raise FirecrawlError(f"Firecrawl's answer for {url} is a web page, not a feed or a data file.")
        raw = html.unescape(m.group(1))
    return raw.encode("utf-8")


# ------------------------------------------------------------------------------------------------------ page ---
def clean(line):
    """A markdown line as plain text: no images, links reduced to their text, no heading, list or emphasis marks."""
    line = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", line)
    line = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", line)
    line = LINK_NOTE.sub("", line)
    line = re.sub(r"<[^>]+>", " ", line).replace("\\", "")
    line = re.sub(r"^\s*(?:#{1,6}|>|[-*+•]|\d+[.)])\s+", "", line)
    line = re.sub(r"(\*{1,3}|_{2,3})(\S(?:.*?\S)?)\1", r"\2", line)
    line = re.sub(r"(?<![\w*])_(?=\S)(.+?)(?<=\S)_(?![\w*])", r"\1", line)  # _italics_, not snake_case
    return " ".join(line.split())


def lines_of(markdown):
    """The page's lines of text. A table row becomes one line with its cells in order, so a label in the first cell
    and its value in the next read as a label with its value on the line."""
    out = []
    for raw in (markdown or "").splitlines():
        s = raw.strip()
        if s.startswith("|"):
            cells = [clean(c) for c in s.strip("|").split("|")]
            if all(re.fullmatch(r":?-{2,}:?", c.replace(" ", "")) or not c for c in cells):
                continue  # the row under a table's header
            s = " ".join(c for c in cells if c)
        else:
            s = clean(s)
        if s:
            out.append(s)
    return out


def sections(markdown):
    """The page's parts, keyed as HEADINGS names them, each the lines under its label."""
    out, part = {}, None
    for line in lines_of(markdown):
        low = line.lower().rstrip(":").strip()
        if low in HEADINGS:
            part = HEADINGS[low]
            out.setdefault(part, [])
            continue
        hit = next((h for h in INLINE if low.startswith(h + ":") or low.startswith(h + " ")), None)
        if hit:
            part = HEADINGS[hit]
            out.setdefault(part, []).append(line[len(hit):].lstrip(": ").strip())
            continue
        if part:
            out[part].append(line)
    return out


def day_of(text):
    """The first date in the text as YYYY-MM-DD, written as the ACCC writes dates: "8 December 2026"."""
    for m in re.finditer(r"\b(\d{1,2}) ([A-Z][a-z]+) (\d{4})\b", text or ""):
        for fmt in ("%d %B %Y", "%d %b %Y"):
            try:
                return datetime.datetime.strptime(" ".join(m.groups()), fmt).date().isoformat()
            except ValueError:
                continue
    return ""


def prose(lines):
    """A part of the notice as sentences: the lines that are not product numbers or a pointer to the details."""
    keep = [s for s in lines if not NUMBER_LINE.match(s) and not s.lower().startswith("see a list of details")]
    return " ".join(keep).strip()


def parse_page(markdown, url, title="", day=""):
    """(notice, None) for a recall page's markdown, or (None, why it cannot be used). The notice has the fields
    fresh_set.py's CPSC notices have, plus the product description and the reason for the recall. title and day,
    when given, are used when the page itself does not give them (the feed lists both)."""
    parts = sections(markdown)
    text = " ".join(lines_of(markdown))
    pra = re.search(r"\b(20\d\d)/(\d{3,6})\b", " ".join(parts.get("pra", [])) or text)
    day = day_of(" ".join(parts.get("published", []))) or day
    hazard, reason, description = (prose(parts.get(k, [])) for k in ("hazard", "reason", "description"))
    remedy = " ".join(s for s in parts.get("remedy", []) if not re.match(r"(?i)(?:contact|for more information)\b", s)
                      and not re.search(r"@|https?://|www\.|\bcall\b", s, re.I))
    title = " ".join(re.sub(r"\s*\|\s*ACCC Product Safety\s*$", "", title or "").split())
    if not title:
        title = next((clean(s) for s in (markdown or "").splitlines() if s.lstrip().startswith("# ")), "")
    for field, value in (("pra_number", pra), ("date", day), ("hazard", hazard), ("product", description or title)):
        if not value:
            return None, "page_without_" + field
    number = f"AU{pra.group(1)}-{pra.group(2)}"
    return {"id": "accc_" + number, "source": "accc", "number": number, "pra": f"{pra.group(1)}/{pra.group(2)}",
            "date": day, "title": title, "url": url, "firm": prose(parts.get("firm", [])),
            "products": [title] if title else [], "description": description, "reason": reason,
            "hazard": hazard, "remedy": remedy.strip(), "incidents": ""}, None
