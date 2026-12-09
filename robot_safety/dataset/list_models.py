#!/usr/bin/env python3
"""List the models our data-generation providers serve, with prices where they publish them.

    set -a; source .env; set +a          # from the repo root: loads the API keys
    python3 robot_safety/dataset/list_models.py
    python3 robot_safety/dataset/list_models.py --closed
                                         # also the closed labs' models on OpenRouter, for the comparison

Reads NEBIUS_API_KEY, BASETEN_API_KEY, MISTRAL_API_KEY and OPENROUTER_API_KEY, calls each provider's model list, and saves the
result to robot_safety/data/models_available.json (data/ is not committed). Prints nothing secret.
"""
import argparse
import json
import os
import sys
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
__import__("paths")  # ../paths.py puts every folder of this project on sys.path, for the imports below
import common as C  # noqa: E402

OUT = os.path.join(C.HERE, "data", "models_available.json")

# Open-weight families we might use. OpenRouter lists hundreds of models; these prefixes keep the list readable.
OPENROUTER_PREFIXES = ("mistralai/", "qwen/", "deepseek/", "moonshotai/", "z-ai/", "minimax/", "allenai/",
                       "ibm-granite/", "microsoft/", "nvidia/", "baidu/", "tencent/", "stepfun-ai/", "inclusionai/")
# --closed adds these: the closed labs, whose models only the comparison asks (reference_eval.py), and Google's and
# Meta's open models, which OpenRouter lists under the same names.
CLOSED_PREFIXES = ("openai/", "anthropic/", "google/", "x-ai/", "meta/")


def get(url, headers):
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=60, context=C.SSL_CTX) as r:
            return json.loads(r.read().decode("utf-8")), None
    except urllib.error.HTTPError as e:
        return None, f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:200]}"
    except Exception as e:  # network, DNS, SSL
        return None, f"{type(e).__name__}: {e}"


def per_million(x):
    try:
        return round(float(x) * 1e6, 4)
    except (TypeError, ValueError):
        return None


def summarize(models):
    rows = []
    for m in models:
        if not isinstance(m, dict):
            continue
        pricing = m.get("pricing") or {}
        rows.append({
            "id": m.get("id") or m.get("slug") or m.get("name"),
            "in_per_m": per_million(pricing.get("prompt") or pricing.get("input")),
            "out_per_m": per_million(pricing.get("completion") or pricing.get("output")),
            "context": m.get("context_length") or m.get("context_window") or m.get("max_context_length"),
            "modality": (m.get("architecture") or {}).get("modality") or m.get("modality"),
        })
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--closed", action="store_true", help="also list the closed labs' models on OpenRouter")
    prefixes = OPENROUTER_PREFIXES + (CLOSED_PREFIXES if ap.parse_args().closed else ())
    keys = {k: os.environ.get(k, "") for k in ("NEBIUS_API_KEY", "BASETEN_API_KEY", "MISTRAL_API_KEY", "OPENROUTER_API_KEY")}
    missing = [k for k, v in keys.items() if not v]
    if missing:
        print("Not set: " + ", ".join(missing) + ". Run `set -a; source .env; set +a` from the repo root first.")
    out = {"providers": {}}

    def bearer(k):
        return {"Authorization": "Bearer " + keys[k]} if keys[k] else {}

    calls = [
        ("nebius", "https://api.tokenfactory.nebius.com/v1/models?verbose=true", bearer("NEBIUS_API_KEY")),
        ("baseten", "https://inference.baseten.co/v1/models", bearer("BASETEN_API_KEY")),
        ("mistral", "https://api.mistral.ai/v1/models", bearer("MISTRAL_API_KEY")),
        ("openrouter", "https://openrouter.ai/api/v1/models", {}),
    ]
    for name, url, headers in calls:
        data, err = get(url, headers)
        models = (data or {}).get("data") if isinstance(data, dict) else data
        rows = summarize(models or [])
        if name == "openrouter":
            rows = [r for r in rows if r["id"] and r["id"].startswith(prefixes)]
        out["providers"][name] = {"url": url, "error": err, "count": len(rows), "models": rows}
        if name == "baseten" and not err:
            out["providers"][name]["raw_sample"] = (models or [])[:3]
        print(f"\n{name}: {'ERROR ' + err if err else str(len(rows)) + ' models'}")
        for r in sorted(rows, key=lambda r: str(r["id"]))[:120]:
            price = "" if r["in_per_m"] is None else f"  ${r['in_per_m']}/M in, ${r['out_per_m']}/M out"
            print(f"  {r['id']}{price}")

    if keys["OPENROUTER_API_KEY"]:
        data, err = get("https://openrouter.ai/api/v1/key", bearer("OPENROUTER_API_KEY"))
        info = (data or {}).get("data") or {}
        out["openrouter_key"] = {k: info.get(k) for k in ("limit", "limit_remaining", "usage")} if info else {"error": err}
        print(f"\nOpenRouter credit: {out['openrouter_key']}")

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print(f"\nSaved {OUT}")


if __name__ == "__main__":
    main()
