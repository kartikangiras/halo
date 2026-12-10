#!/usr/bin/env python3
"""The UK's and Canada's recall notices for the fresh test set, read with Firecrawl (fresh_set.py firecrawl).

The UK's Office for Product Safety and Standards (OPSS) puts each product recall and product safety report on its own
GOV.UK page, and GOV.UK's search API lists them by date with no key. Health Canada puts each consumer product recall
on recalls-rappels.canada.ca, and the Government of Canada's open data file of recalls and alerts lists them, with no
key either. As for Australia's notices (accc_recalls.py), Firecrawl reads each chosen notice's page into markdown,
one credit a page, and the functions below take the notice's parts from the page's own sections: the product, the
hazard, what to do and, for Canada, the incidents reported. No model writes or shortens anything at this step.

GOV.UK's pages are under the Open Government Licence v3.0, and Canada's recall pages are Crown copyright. As for
Australia's, the set in the repo keeps each notice's address, the regulator's number for it, its date and its title,
and the pages stay in data/fresh/firecrawl/ on this machine.

Standard library only.
"""

import collections
import json
import re
import urllib.parse

import accc_recalls as A

UK_KINDS = re.compile(r"^Product (?:Recall|Safety Report)\b")  # an alert names a kind of product, not a product
PSD = re.compile(r"\((\d{4}-\d{4})\)\s*$")  # the PSD notification number at the end of a UK title: YYMM-NNNN
CONTACT = re.compile(r"@|https?://|www\.|\b(?:call|phone|telephone|toll[- ]free|e-?mail)\b"
                     r"|\d{3,4}[-. ]\d{3}[-. ]\d{3,4}|\b0\d{3,4} ?\d{6}\b", re.I)  # an address, a link, a phone number
INCIDENT = re.compile(r"\b(?:has|have) received\b.*\breports?\b|\breports? of (?:an? )?(?:incidents?|injur)", re.I)
CA_NOTES = re.compile(r"^(?:please note|health canada would like to remind|this recall is also posted on|"
                      r"you can visit this site|for more information)|prohibits recalled products from being|"
                      r"global portal on product recalls", re.I)  # the notes most pages end with, typos and all
POINTER = re.compile(r"^for more information\b", re.I)  # a sentence that points elsewhere
NO_BRAND = {"unbranded", "unknown", "not known", "n/a", "na", "none", "no brand", "generic", "various", "-"}


# ------------------------------------------------------------------------------------------------------ lists ---
def month_before(day, k):
    """The month k months before the month of a YYYY-MM-DD date, as YYYY-MM."""
    y, m = int(day[:4]), int(day[5:7]) - k
    while m < 1:
        y, m = y - 1, m + 12
    return f"{y:04d}-{m:02d}"


def list_govuk(src, download, most=40):
    """The OPSS's product recalls and product safety reports published from src["since"] to src["until"], newest
    first, each once, as GOV.UK's search API lists them, src["page_size"] to a page. Product safety alerts are left
    out, and so is a page whose notification number is from more than two months before the window: an older notice
    that was updated in it."""
    out, left, start = {}, collections.Counter(), 0
    earliest = month_before(src["since"], 2)
    for _ in range(most):
        url = src["search"].format(since=src["since"], count=src.get("page_size", 500), start=start)
        print(f"Asking {url}", flush=True)
        answer = json.loads(download(url, timeout=300.0).decode("utf-8-sig"))
        rows = answer.get("results") or []
        for row in rows:
            title = " ".join(str(row.get("title") or "").split())
            psd = PSD.search(title)
            day = str(row.get("public_timestamp") or "")[:10]
            link = str(row.get("link") or "")
            url_ = urllib.parse.urljoin(src["site"], link)
            why = ("not_a_recall_or_report" if not UK_KINDS.match(title) else "no_notification_number" if not psd
                   else "outside_window" if not src["since"] <= day <= src["until"]
                   else "older_notice_updated" if f"20{psd.group(1)[:2]}-{psd.group(1)[2:4]}" < earliest
                   else "not_a_recall_page" if "/product-safety-alerts-reports-recalls/" not in url_ else None)
            if why:
                left[why] += 1
                continue
            out.setdefault(url_, {"url": url_, "title": title, "date": day, "psd": psd.group(1)})
        start += len(rows)
        if not rows or start >= int(answer.get("total") or 0):
            break
    print(f"GOV.UK lists {len(out)} OPSS recalls and safety reports from {src['since']} to {src['until']}"
          + (f"; left out: {dict(sorted(left.items()))}" if left else ""))
    return sorted(out.values(), key=lambda r: (r["date"], r["url"]), reverse=True)


def list_canada(src, download):
    """Health Canada's consumer product recalls last updated from src["since"] to src["until"], newest first, each
    once, from the open data file of the Government of Canada's recalls and alerts. A recall first published before
    the window and updated in it is left out once its page gives the date it was first published."""
    records = json.loads(download(src["data"], timeout=300.0).decode("utf-8-sig"))
    if not isinstance(records, list):
        raise ValueError("the open data file is not a list of records")
    out, left = {}, collections.Counter()
    for rec in records:
        if not isinstance(rec, dict):
            continue
        title = " ".join(str(rec.get("Title") or "").split())
        url = str(rec.get("URL") or "").strip()
        day = str(rec.get("Last updated") or "")[:10]
        nid = str(rec.get("NID") or "").strip()
        owner = str(rec.get("Organization") or "").strip().lower()
        why = ("not_consumer_products" if owner != src["organization"].lower()
               else "not_a_recall" if not re.search(r"\brecall", title, re.I)
               else "not_an_english_recall_page" if "/en/alert-recall/" not in url or not nid.isdigit()
               else "outside_window" if not src["since"] <= day <= src["until"] else None)
        if why:
            left[why] += 1
            continue
        out.setdefault(url, {"url": url, "title": title, "date": day, "nid": nid,
                             "product": " ".join(str(rec.get("Product") or "").split())})
    print(f"Health Canada's open data lists {len(out)} consumer product recalls updated from {src['since']} to "
          f"{src['until']}; left out: {dict(sorted(left.items()))}")
    return sorted(out.values(), key=lambda r: (r["date"], r["url"]), reverse=True)


# ------------------------------------------------------------------------------------------------------ pages ---
def parts_of(markdown):
    """A page's sections: {heading in lower case: its lines of markdown}. A heading is a markdown heading, written
    with # or underlined with = or -; the lines before the first heading are under ""."""
    out, part = {"": []}, ""
    for raw in (markdown or "").splitlines():
        m = re.match(r"^\s{0,3}#{1,6}\s+(.*?)[\s#]*$", raw)
        under = out[part]
        if m or (re.fullmatch(r"\s{0,3}(?:={3,}|-{3,})\s*", raw) and under and under[-1].strip()
                 and not under[-1].lstrip().startswith(("|", "-", "*", "+", ">"))):
            part = A.clean(m.group(1) if m else under.pop()).lower().rstrip(":").strip()
            out.setdefault(part, [])
            continue
        under.append(raw)
    return out


def text_of(raws):
    """A section's lines as plain text, without its tables."""
    return A.lines_of("\n".join(r for r in raws if not r.lstrip().startswith("|")))


def table_of(raws):
    """A section's table as {first cell in lower case: second cell}."""
    out = {}
    for raw in raws:
        s = raw.strip()
        if s.startswith("|"):
            cells = [A.clean(c) for c in s.strip("|").split("|")]
            if len(cells) >= 2 and cells[0] and not re.fullmatch(r":?-{2,}:?", cells[0].replace(" ", "")):
                out.setdefault(cells[0].lower().rstrip(":"), cells[1])
    return out


def sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", text or "") if s.strip()]


def without_contacts(lines, notes=POINTER):
    """The sentences of the lines that give no address, phone number or link, and that `notes` does not match."""
    return " ".join(s for s in sentences(" ".join(lines)) if not CONTACT.search(s) and not notes.search(s))


def brand(value):
    value = " ".join((value or "").split())
    return "" if value.lower() in NO_BRAND else value


def parse_uk(markdown, listed):
    """(notice, None) for an OPSS page's markdown, or (None, why it cannot be used). listed is the notice as GOV.UK's
    search API lists it: its address, title, PSD number and the day it was last published."""
    parts = parts_of(markdown)
    summary = {s.split(":", 1)[0].strip().lower(): s.split(":", 1)[1].strip()
               for s in text_of(parts.get("summary", [])) if ":" in s}
    hazard = " ".join(text_of(parts.get("hazard", []))) or summary.get("hazard", "")
    remedy = without_contacts(text_of(parts.get("corrective action", []))) or summary.get("corrective action", "")
    info = table_of(parts.get("product information", []))
    product = summary.get("product") or PSD.sub("", re.sub(r"^Product (?:Recall|Safety Report)\s*[:\-–]\s*", "",
                                                           listed["title"])).strip()
    # GOV.UK's markdown can run the metadata together: "...Standards](...)Published:12 June 2026"
    m = re.search(r"Published:?\s*(\d{1,2} [A-Z][a-z]+ \d{4})", " ".join(A.lines_of(markdown)))
    day = (A.day_of(m.group(1)) if m else "") or listed["date"]
    for field, value in (("hazard", hazard), ("product", product)):
        if not value:
            return None, "page_without_" + field
    number = "UK" + listed["psd"]
    return {"id": "opss_" + number, "source": "opss", "number": number, "psd": listed["psd"], "date": day,
            "title": listed["title"], "url": listed["url"], "firm": brand(info.get("brand")), "products": [product],
            "description": info.get("product description", ""), "reason": "", "hazard": hazard, "remedy": remedy,
            "incidents": ""}, None


def parse_canada(markdown, listed):
    """(notice, None) for a Health Canada recall page's markdown, or (None, why it cannot be used). listed is the
    notice as the open data file lists it: its address, title, node number, product and the day it was last
    updated. The sentences of the Issue section that report incidents are the notice's incidents."""
    parts = parts_of(markdown)
    lines = A.lines_of(markdown)
    text = " ".join(lines)
    issue = sentences(" ".join(text_of(parts.get("issue", []))))
    said = [s for s in issue if INCIDENT.search(s)]
    hazard = " ".join(s for s in issue if s not in said) or " ".join(issue)
    remedy = without_contacts(text_of(parts.get("what you should do", [])), CA_NOTES)  # a note can share a paragraph
    description = " ".join(s for s in text_of(parts.get("affected products", [])) if not s.endswith(":"))
    m = (re.search(r"Original published date:?\s*(\d{4}-\d{2}-\d{2})", text)
         or re.search(r"Recall date:?\s*(\d{4}-\d{2}-\d{2})", text))
    ra = re.search(r"\bRA-(\d{3,8})\b", text)
    digits = ra.group(1) if ra else listed["nid"]
    firm = next((lines[i + 1] for i, s in enumerate(lines[:-1]) if s.lower().rstrip(":") == "brand(s)"), "")
    product = listed.get("product") or listed["title"]
    if not hazard:
        return None, "page_without_hazard"
    number = "CA" + digits
    return {"id": "hc_" + number, "source": "hc", "number": number, "ra": "RA-" + digits,
            "date": m.group(1) if m else listed["date"], "title": listed["title"], "url": listed["url"],
            "firm": brand(firm), "products": [product], "description": description, "reason": "", "hazard": hazard,
            "remedy": remedy, "incidents": " ".join(said)}, None
