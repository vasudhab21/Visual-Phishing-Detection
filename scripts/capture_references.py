#!/usr/bin/env python3
"""
Build a legitimate-brand reference corpus by capturing real pages.

Why this exists
---------------
Three separate limitations in this project share one root cause: there is no
corpus of *legitimate* pages.

  1. Reference profiles are phishing pages, so the system matches "pages that
     imitate brand X" rather than brand X's own identity.
  2. There is no true-negative class, so the flag rate is not a false-positive
     rate and no ROC curve can be drawn.
  3. The reference list is 24 brands, because only 24 survive the corpus's
     deduplication bar -- which makes every unlisted brand a forced mislabel.

One capture run fixes all three. The output is a reference corpus of real brand
pages, a benign evaluation set, and an unseen-brand pool for open-set
calibration, drawn from the same crawl.

Output layout
-------------
Deliberately identical to the Phishpedia corpus layout, so `data.index_dataset`
reads it with no changes:

    <out>/<Brand>+<YYYY-MM-DD-HH`MM`SS>/
        info.txt          dict literal: url, brand, host, tld, sector, family_id
        shot.png          screenshot
        html.txt          serialised DOM after load
        coordinates.txt   DOM element boxes, document order
        yolo_coords.txt   logo boxes with confidence
        css_filename.txt  stylesheet source URLs
        0.txt, 1.txt ...  stylesheet text

Logo boxes come from the DOM, not from pixels
---------------------------------------------
`heuristic_detector` reaches IoU >= 0.5 on 12% of pages because finding a logo
in a bitmap is genuinely hard. In a live browser it is nearly free: the logo is
almost always an <img>, <svg> or background image inside the masthead, inside a
link pointing at the site root, and carrying "logo" in a class, id or alt
attribute. Those signals are read straight off the DOM here, so the reference
side gets clean boxes without a trained detector.

The query side still needs a real detector -- see `--emit-detector-eval`, which
writes the boxes in a form you can score a detector against.

Usage
-----
    pip install playwright && playwright install chromium

    # start from the built-in list of common phishing targets
    python scripts/capture_references.py --out data/references --limit 300

    # or supply your own brands
    python scripts/capture_references.py --brands brands.csv --out data/references

    # benign set for false-positive measurement (no brand labels needed)
    python scripts/capture_references.py --tranco tranco.csv --skip 500 \
        --limit 2000 --out data/benign --shots-per-site 1

`brands.csv` is `brand,domain` per line, `#` for comments. A plain list of
domains also works; the brand is then derived from the registrable name.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import random
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from urllib.parse import urljoin, urlparse

# --------------------------------------------------------------------------- #
# Seed brand list
# --------------------------------------------------------------------------- #
# The brands attackers actually imitate. Sourced from the overlap of the
# Phishpedia target list and the recurring entries in OpenPhish/PhishTank
# reporting. This is a starting point, not a canonical list -- pass --brands to
# override, and prefer a current feed if you have one, since targeting shifts.

SEED_BRANDS = [
    ("Microsoft", "microsoft.com"), ("Outlook", "outlook.com"),
    ("Office365", "office.com"), ("Apple", "apple.com"),
    ("Google", "google.com"), ("Gmail", "gmail.com"),
    ("Amazon.com Inc.", "amazon.com"), ("Facebook", "facebook.com"),
    ("Instagram", "instagram.com"), ("WhatsApp", "whatsapp.com"),
    ("LinkedIn", "linkedin.com"), ("X", "x.com"),
    ("Netflix", "netflix.com"), ("PayPal", "paypal.com"),
    ("Bank of America", "bankofamerica.com"), ("Chase", "chase.com"),
    ("Wells Fargo", "wellsfargo.com"), ("Citibank", "citi.com"),
    ("HSBC", "hsbc.com"), ("Barclays", "barclays.co.uk"),
    ("Lloyds Bank", "lloydsbank.com"), ("Santander", "santander.com"),
    ("American Express", "americanexpress.com"), ("Visa", "visa.com"),
    ("Mastercard", "mastercard.com"), ("Coinbase", "coinbase.com"),
    ("Binance", "binance.com"), ("Blockchain.com", "blockchain.com"),
    ("Adobe Inc.", "adobe.com"), ("Dropbox", "dropbox.com"),
    ("DocuSign", "docusign.com"), ("WeTransfer", "wetransfer.com"),
    ("Box", "box.com"), ("Zoom", "zoom.us"),
    ("Slack", "slack.com"), ("GitHub", "github.com"),
    ("Steam", "steampowered.com"), ("Roblox", "roblox.com"),
    ("Epic Games", "epicgames.com"), ("Spotify", "spotify.com"),
    ("eBay", "ebay.com"), ("Alibaba", "alibaba.com"),
    ("AliExpress", "aliexpress.com"), ("Rakuten", "rakuten.co.jp"),
    ("Shopify", "shopify.com"), ("Etsy", "etsy.com"),
    ("Walmart", "walmart.com"), ("Target", "target.com"),
    ("Costco", "costco.com"), ("Best Buy", "bestbuy.com"),
    ("DHL", "dhl.com"), ("FedEx", "fedex.com"),
    ("UPS", "ups.com"), ("USPS", "usps.com"),
    ("Royal Mail", "royalmail.com"), ("La Poste", "laposte.fr"),
    ("AT&T", "att.com"), ("Verizon", "verizon.com"),
    ("T-Mobile", "t-mobile.com"), ("Vodafone", "vodafone.com"),
    ("Orange", "orange.fr"), ("Telstra", "telstra.com.au"),
    ("IRS", "irs.gov"), ("HMRC", "gov.uk"),
    ("Social Security Administration", "ssa.gov"),
    ("Yahoo", "yahoo.com"), ("AOL", "aol.com"),
    ("Proton", "proton.me"), ("Zoho", "zoho.com"),
    ("Booking.com", "booking.com"), ("Airbnb", "airbnb.com"),
    ("Expedia", "expedia.com"), ("Uber", "uber.com"),
    ("Deliveroo", "deliveroo.co.uk"), ("DoorDash", "doordash.com"),
    ("Twitch", "twitch.tv"), ("Discord", "discord.com"),
    ("Reddit", "reddit.com"), ("Pinterest", "pinterest.com"),
    ("Snapchat", "snapchat.com"), ("TikTok", "tiktok.com"),
    ("Telegram", "telegram.org"), ("Signal", "signal.org"),
    ("Western Union", "westernunion.com"), ("Wise", "wise.com"),
    ("Revolut", "revolut.com"), ("Monzo", "monzo.com"),
    ("N26", "n26.com"), ("Itau", "itau.com.br"),
    ("Bradesco", "bradesco.com.br"), ("Banco do Brasil", "bb.com.br"),
    ("Caixa", "caixa.gov.br"), ("Nubank", "nubank.com.br"),
    ("ICICI Bank", "icicibank.com"), ("HDFC Bank", "hdfcbank.com"),
    ("State Bank of India", "onlinesbi.sbi"), ("Axis Bank", "axisbank.com"),
    ("Paytm", "paytm.com"), ("PhonePe", "phonepe.com"),
    ("Flipkart", "flipkart.com"), ("Swiggy", "swiggy.com"),
]

# Paths worth trying when no sign-in link is discoverable in the markup.
MAX_GUESSES = 99   # set by --max-guesses
LOGIN_GUESSES = ("/login", "/signin", "/sign-in", "/account/login",
                 "/auth/login", "/users/sign_in", "/session/new")

# Link text and href fragments that indicate a credential page. Phishing
# imitates sign-in pages far more often than homepages, so these are what the
# reference set most needs to contain.
LOGIN_HINTS = ("sign in", "signin", "log in", "login", "sign-in", "log-in",
               "my account", "account", "sign into", "anmelden", "connexion",
               "iniciar sesion", "entrar", "accedi", "inloggen", "logga in")

VIEWPORTS = [(1920, 1080), (1440, 900), (1280, 800), (1024, 768)]

UA = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36")


# --------------------------------------------------------------------------- #
# In-page extraction
# --------------------------------------------------------------------------- #
# Runs inside the browser. Returns DOM element boxes and ranked logo candidates
# in one round trip, in viewport pixel coordinates so they align with the
# screenshot without rescaling.

EXTRACT_JS = r"""
() => {
  const vw = window.innerWidth, vh = window.innerHeight;
  const vis = (r) => r.width > 1 && r.height > 1 &&
                     r.left < vw && r.top < vh && r.right > 0 && r.bottom > 0;
  const clip = (r) => [Math.max(0, r.left), Math.max(0, r.top),
                       Math.min(vw, r.right), Math.min(vh, r.bottom)];

  // ---- structural boxes, document order -------------------------------
  // Document order matters: sorting by area and truncating deletes the deep
  // descendants, which is precisely the hierarchy Branch C needs.
  const boxes = [];
  const walker = document.querySelectorAll(
    'div,section,header,nav,main,footer,form,input,button,a,img,svg,' +
    'h1,h2,h3,p,ul,li,table,label,span');
  for (const el of walker) {
    const r = el.getBoundingClientRect();
    if (!vis(r)) continue;
    const st = getComputedStyle(el);
    if (st.visibility === 'hidden' || st.display === 'none' ||
        parseFloat(st.opacity) < 0.05) continue;
    const [x1, y1, x2, y2] = clip(r);
    if (x2 - x1 < 2 || y2 - y1 < 2) continue;
    boxes.push({ b: [x1, y1, x2, y2], t: el.tagName.toLowerCase(),
                 fs: parseFloat(st.fontSize) || 0 });
    if (boxes.length >= 400) break;
  }

  // ---- input boxes, typed separately ----------------------------------
  const inputs = [];
  for (const el of document.querySelectorAll(
        'input[type=text],input[type=email],input[type=password],' +
        'input[type=tel],input:not([type]),textarea')) {
    const r = el.getBoundingClientRect();
    if (!vis(r)) continue;
    const [x1, y1, x2, y2] = clip(r);
    if (x2 - x1 < 8 || y2 - y1 < 6) continue;
    inputs.push({ b: [x1, y1, x2, y2],
                  pw: el.type === 'password' });
  }

  // ---- logo candidates -------------------------------------------------
  // Scored rather than picked, so the caller keeps a ranked list. The signals
  // are the ones a human uses: it is an image, it sits in the masthead, it
  // links to the site root, and it says "logo" somewhere in its markup.
  const host = location.hostname.replace(/^www\./, '');
  const core = host.split('.')[0].toLowerCase();
  const cands = [];

  const consider = (el, base) => {
    const r = el.getBoundingClientRect();
    if (!vis(r)) return;
    const [x1, y1, x2, y2] = clip(r);
    const w = x2 - x1, h = y2 - y1;
    if (w < 12 || h < 8) return;
    if (w > vw * 0.75) return;                 // a full-width banner is not a mark
    if (y1 > vh * 0.55) return;                // logos live near the top
    const area = (w * h) / (vw * vh);
    if (area > 0.12) return;

    let s = base;
    const attrs = [el.className, el.id, el.getAttribute('alt'),
                   el.getAttribute('aria-label'), el.getAttribute('title'),
                   el.getAttribute('src')]
                  .filter(Boolean).join(' ').toLowerCase();
    if (/logo|brand|wordmark|masthead/.test(attrs)) s += 0.40;
    if (core.length > 2 && attrs.includes(core)) s += 0.25;

    // inside the masthead
    if (el.closest('header,[role="banner"],[class*="header" i],[id*="header" i],nav'))
      s += 0.25;
    // links to the site root -- near-universal for a logo
    const a = el.closest('a');
    if (a) {
      try {
        const u = new URL(a.href, location.href);
        if (u.hostname === location.hostname &&
            (u.pathname === '/' || u.pathname === '')) s += 0.30;
      } catch (e) {}
    }
    // top-left placement
    if (y1 < vh * 0.18) s += 0.15;
    if (x1 < vw * 0.35) s += 0.10;

    cands.push({ b: [x1, y1, x2, y2], s: s });
  };

  for (const el of document.querySelectorAll('img')) consider(el, 0.35);
  for (const el of document.querySelectorAll('svg')) consider(el, 0.30);
  for (const el of document.querySelectorAll(
        '[class*="logo" i],[id*="logo" i],[class*="brand" i]')) consider(el, 0.30);
  // CSS background images in the masthead
  for (const el of document.querySelectorAll('header *,nav *,[role="banner"] *')) {
    const bg = getComputedStyle(el).backgroundImage;
    if (bg && bg !== 'none' && /url\(/.test(bg)) consider(el, 0.25);
  }

  cands.sort((a, b) => b.s - a.s);

  // greedy non-maximum suppression
  const keep = [];
  for (const c of cands) {
    let dup = false;
    for (const k of keep) {
      const ix = Math.max(0, Math.min(c.b[2], k.b[2]) - Math.max(c.b[0], k.b[0]));
      const iy = Math.max(0, Math.min(c.b[3], k.b[3]) - Math.max(c.b[1], k.b[1]));
      const inter = ix * iy;
      if (inter <= 0) continue;
      const ua = (c.b[2]-c.b[0])*(c.b[3]-c.b[1]);
      const ub = (k.b[2]-k.b[0])*(k.b[3]-k.b[1]);
      if (inter / (ua + ub - inter) > 0.3) { dup = true; break; }
    }
    if (!dup) keep.push(c);
    if (keep.length >= 5) break;
  }

  // ---- stylesheet text --------------------------------------------------
  const sheets = [];
  for (const sh of document.styleSheets) {
    try {
      const rules = sh.cssRules;
      if (!rules) continue;
      let txt = '';
      for (const r of rules) { txt += r.cssText + '\n'; if (txt.length > 400000) break; }
      if (txt) sheets.push({ href: sh.href || 'inline', text: txt });
    } catch (e) { /* cross-origin stylesheet, not readable */ }
    if (sheets.length >= 8) break;
  }

  // ---- login links, for the crawler to follow ---------------------------
  const links = [];
  for (const a of document.querySelectorAll('a[href]')) {
    const t = ((a.innerText || '') + ' ' + (a.getAttribute('aria-label') || ''))
              .trim().toLowerCase().slice(0, 60);
    links.push({ href: a.href, text: t });
    if (links.length >= 300) break;
  }

  return { boxes, inputs, logos: keep, sheets, links,
           title: document.title || '', vw, vh };
}
"""


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def brand_from_domain(domain: str) -> str:
    """Registrable name, title-cased. Only used when no brand was supplied."""
    host = domain.replace("https://", "").replace("http://", "")
    host = host.split("/")[0].replace("www.", "")
    return host.split(".")[0].replace("-", " ").title()


def load_brand_list(path: Path) -> list:
    """Read `brand,domain` rows; a bare domain column is also accepted."""
    rows = []
    with open(path, newline="", encoding="utf-8") as fh:
        for raw in csv.reader(fh):
            if not raw or not raw[0].strip() or raw[0].lstrip().startswith("#"):
                continue
            cells = [c.strip() for c in raw if c.strip()]
            if len(cells) >= 2 and "." in cells[1]:
                rows.append((cells[0], cells[1]))
            elif len(cells) >= 2 and "." in cells[0]:
                # Tranco ships `rank,domain`
                rows.append((brand_from_domain(cells[1]), cells[1]))
            else:
                d = cells[-1]
                rows.append((brand_from_domain(d), d))
    return rows


def stamp() -> str:
    """Phishpedia's directory timestamp format, backticks and all."""
    return datetime.now().strftime("%Y-%m-%d-%H`%M`%S")


def safe_name(brand: str) -> str:
    return re.sub(r"[^\w\-. ]", "_", brand).strip() or "Unknown"


def is_login_link(href: str, text: str, origin: str) -> bool:
    try:
        u = urlparse(href)
    except ValueError:
        return False
    if u.scheme not in ("http", "https"):
        return False
    blob = f"{text} {u.path}".lower()
    if not any(h in blob for h in LOGIN_HINTS):
        return False
    # Allow a different host: sign-in is frequently on login.<brand>.com or a
    # dedicated identity domain, and those pages are the ones phishing copies.
    return True


# --------------------------------------------------------------------------- #
# Capture
# --------------------------------------------------------------------------- #

async def capture_page(page, url: str, brand: str, out_root: Path,
                       viewports: list, sector: str = "",
                       page_kind: str = "home") -> int:
    """
    Load `url` once and write one sample directory per viewport width.

    Returns the number of directories written. Re-laying out at a new width is
    much cheaper than a fresh navigation, and it is also a genuine source of
    reference variety: the same brand really does render differently at
    different widths, which is the variation the reference set should span.
    """
    written = 0
    try:
        await page.goto(url, wait_until="domcontentloaded", timeout=30000)
    except Exception as exc:
        print(f"    ! goto failed: {str(exc)[:90]}")
        return 0

    # Let late layout settle, then give lazy images a chance.
    try:
        await page.wait_for_load_state("networkidle", timeout=8000)
    except Exception:
        pass
    await page.wait_for_timeout(900)

    try:
        html = await page.content()
    except Exception:
        html = ""

    for (vw, vh) in viewports:
        try:
            await page.set_viewport_size({"width": vw, "height": vh})
            await page.wait_for_timeout(450)
            data = await page.evaluate(EXTRACT_JS)
            # Script-rendered pages (and bot checks that clear themselves) fill in
            # late: give them up to ~8 s before judging the page empty.
            for _ in range(8):
                if len(data.get("boxes", [])) >= 8:
                    break
                await page.wait_for_timeout(1000)
                data = await page.evaluate(EXTRACT_JS)
        except Exception as exc:
            print(f"    ! extract failed at {vw}x{vh}: {str(exc)[:70]}")
            continue

        # A page with no structure is a bot wall or an error page.
        if len(data.get("boxes", [])) < 8:
            print(f"    ! {vw}x{vh}: only {len(data.get('boxes', []))} boxes, skipped")
            continue

        d = out_root / f"{safe_name(brand)}+{stamp()}_{page_kind}_{vw}"
        d.mkdir(parents=True, exist_ok=True)

        try:
            await page.screenshot(path=str(d / "shot.png"), full_page=False)
        except Exception as exc:
            print(f"    ! screenshot failed: {str(exc)[:70]}")
            continue

        host = urlparse(url).hostname or ""
        tld = host.rsplit(".", 1)[-1] if "." in host else ""
        info = {
            "url": url, "brand": brand, "host": host, "tld": tld,
            "ip": None, "sector": sector, "asn": None, "country_code": None,
            # family_id groups near-siblings. Every capture of one brand's one
            # page IS a near-sibling, so they share an id and the family-aware
            # splitter will not scatter them across reference and query.
            "family_id": f"capture::{brand}::{page_kind}",
            "phishing_kit": None, "emails": None,
            "legitimate": True, "page_kind": page_kind,
            "viewport": [vw, vh], "title": data.get("title", ""),
        }
        (d / "info.txt").write_text(repr(info), encoding="utf-8")
        (d / "html.txt").write_text(html, encoding="utf-8")

        # DOM boxes, document order preserved.
        (d / "coordinates.txt").write_text(
            "\n".join(f"({b['b'][0]:.1f}, {b['b'][1]:.1f}, "
                      f"{b['b'][2]:.1f}, {b['b'][3]:.1f})"
                      for b in data["boxes"]), encoding="utf-8")

        # Logo boxes in yolo_coords.txt format: box \t confidence.
        logos = data.get("logos", [])
        (d / "yolo_coords.txt").write_text(
            "\n".join(f"({l['b'][0]:.1f}, {l['b'][1]:.1f}, "
                      f"{l['b'][2]:.1f}, {l['b'][3]:.1f})\t{min(l['s'],0.99):.3f}"
                      for l in logos), encoding="utf-8")

        # Input boxes, kept apart so a credential-page classifier can use them.
        inputs = data.get("inputs", [])
        (d / "input_coords.txt").write_text(
            "\n".join(
                f"({i['b'][0]:.1f}, {i['b'][1]:.1f}, "
                f"{i['b'][2]:.1f}, {i['b'][3]:.1f})"
                f"\t{'password' if i['pw'] else 'text'}"
                for i in inputs), encoding="utf-8")

        # Stylesheets, in the numbered-file convention data.py expects.
        sheets = data.get("sheets", [])
        hrefs = []
        for i, sh in enumerate(sheets):
            (d / f"{i}.txt").write_text(sh["text"], encoding="utf-8")
            hrefs.append(sh["href"])
        if hrefs:
            (d / "css_filename.txt").write_text("\n".join(hrefs), encoding="utf-8")

        written += 1

    return written


async def find_login_url(page, origin: str) -> str | None:
    """Look for a sign-in link in the loaded page; fall back to common paths."""
    try:
        data = await page.evaluate(EXTRACT_JS)
    except Exception:
        return None
    for link in data.get("links", []):
        if is_login_link(link.get("href", ""), link.get("text", ""), origin):
            return link["href"]
    return None


async def do_brand(ctx, brand: str, domain: str, out_root: Path,
                   viewports: list, shots_per_site: int,
                   want_login: bool) -> int:
    """Capture one brand: sign-in page first, homepage as the fallback."""
    url = domain if domain.startswith("http") else f"https://{domain}"
    origin = urlparse(url).hostname or ""
    page = await ctx.new_page()
    total = 0
    try:
        # Bare domains that do not resolve or refuse the connection often work on www.
        if not origin.startswith("www."):
            try:
                await page.goto(url, wait_until="domcontentloaded", timeout=20000)
            except Exception as exc:
                alt = url.replace("://", "://www.", 1)
                print(f"    ! {str(exc).splitlines()[0][:70]}; retrying {alt}")
                url, origin = alt, "www." + origin
        vps = viewports[:max(1, shots_per_site)]

        if want_login:
            try:
                await page.goto(url, wait_until="domcontentloaded", timeout=30000)
                await page.wait_for_timeout(700)
                login = await find_login_url(page, origin)
            except Exception:
                login = None

            if not login:
                # Guess. Cheap, and it works on a surprising number of sites.
                for guess in LOGIN_GUESSES[:MAX_GUESSES]:
                    cand = urljoin(url, guess)
                    try:
                        resp = await page.goto(cand, wait_until="domcontentloaded",
                                               timeout=15000)
                        if resp and resp.status < 400:
                            has_pw = await page.evaluate(
                                "() => !!document.querySelector('input[type=password]')")
                            if has_pw:
                                login = cand
                                break
                    except Exception:
                        continue

            if login:
                print(f"    login: {login[:80]}")
                total += await capture_page(page, login, brand, out_root, vps,
                                            page_kind="login")

        # Homepage too: a reference set spanning both renders the brand better.
        total += await capture_page(page, url, brand, out_root, vps,
                                    page_kind="home")
    finally:
        await page.close()
    return total


async def run(args):
    try:
        from playwright.async_api import async_playwright
    except ImportError:
        sys.exit("playwright is not installed.\n"
                 "  pip install playwright && playwright install chromium")

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    if args.brands:
        brands = load_brand_list(Path(args.brands))
    elif args.tranco:
        brands = load_brand_list(Path(args.tranco))
    else:
        brands = list(SEED_BRANDS)

    if args.skip:
        brands = brands[args.skip:]
    if args.limit:
        brands = brands[:args.limit]

    # Resume: a brand with any existing directory is considered done.
    done = {d.name.split("+")[0] for d in out_root.iterdir() if d.is_dir()}
    pending = [(b, d) for (b, d) in brands if safe_name(b) not in done]
    print(f"{len(brands)} brands requested | {len(brands)-len(pending)} already "
          f"captured | {len(pending)} to go")
    if not pending:
        return

    viewports = VIEWPORTS if args.shots_per_site > 1 else VIEWPORTS[:1]
    ok = fail = shots = 0
    t0 = time.perf_counter()

    async with async_playwright() as pw:
        browser = await pw.chromium.launch(
            headless=not args.headed,
            # "chrome" = the Google Chrome installed on this machine. Bot-protection
            # services (Akamai, etc.) reject the bundled headless shell far more often.
            channel=args.channel or None,
            args=["--disable-blink-features=AutomationControlled",
                  "--disable-dev-shm-usage"])
        ctx = await browser.new_context(
            user_agent=UA, viewport={"width": 1920, "height": 1080},
            locale="en-US", ignore_https_errors=True)
        # Trim the obvious automation tell. Sites that fingerprint harder than
        # this will still refuse, which is expected and fine.
        await ctx.add_init_script(
            "Object.defineProperty(navigator,'webdriver',{get:()=>undefined})")

        for i, (brand, domain) in enumerate(pending, 1):
            print(f"[{i}/{len(pending)}] {brand}  ({domain})")
            try:
                n = await asyncio.wait_for(
                    do_brand(ctx, brand, domain, out_root, viewports,
                             args.shots_per_site, not args.no_login),
                    timeout=args.per_brand_timeout)
            except asyncio.TimeoutError:
                print("    ! brand timed out")
                n = 0
            except Exception as exc:
                print(f"    ! {type(exc).__name__}: {str(exc)[:90]}")
                n = 0

            if n:
                ok += 1
                shots += n
                print(f"    wrote {n} captures")
            else:
                fail += 1

            await asyncio.sleep(args.delay + random.random() * 0.6)

        await ctx.close()
        await browser.close()

    el = time.perf_counter() - t0
    print(f"\n{ok} brands captured, {fail} failed, {shots} sample dirs, "
          f"{el/60:.1f} min")
    print(f"output: {out_root}")

    manifest = {
        "captured_at": datetime.now().isoformat(timespec="seconds"),
        "brands_ok": ok, "brands_failed": fail, "sample_dirs": shots,
        "viewports": viewports, "login_pages": not args.no_login,
        "note": "legitimate pages captured live; logo boxes are DOM-derived, "
                "not detector output",
    }
    (out_root / "capture_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8")

    print("\nNext:")
    print("  1. Review the screenshots and delete bot walls / blank pages.")
    print(f"  2. python -c \"import sys; sys.path.insert(0,'.'); "
          f"from visionphish.data import index_dataset, save_index; "
          f"save_index(index_dataset('{out_root}'), "
          f"'artifacts/index_refs.json')\"")


def main():
    ap = argparse.ArgumentParser(
        description="Capture a legitimate-brand reference corpus.")
    ap.add_argument("--out", default="data/references",
                    help="output root (default: data/references)")
    ap.add_argument("--brands", help="CSV of brand,domain (default: built-in list)")
    ap.add_argument("--tranco", help="Tranco-style rank,domain CSV")
    ap.add_argument("--limit", type=int, default=0, help="cap brands captured")
    ap.add_argument("--skip", type=int, default=0,
                    help="skip the first N rows; use to carve a disjoint "
                         "unseen-brand pool out of one list")
    ap.add_argument("--shots-per-site", type=int, default=4,
                    help="viewport widths per page, 1-4 (default 4). With login "
                         "and home pages that gives up to 8 captures per brand")
    ap.add_argument("--max-guesses", type=int, default=99,
                    help="URL guesses (/login, /signin, ...) to try when no sign-in link is found")
    ap.add_argument("--no-login", action="store_true",
                    help="homepage only; use for a benign set where sign-in "
                         "pages are not wanted")
    ap.add_argument("--delay", type=float, default=1.0,
                    help="seconds between brands (default 1.0)")
    ap.add_argument("--per-brand-timeout", type=float, default=120.0)
    ap.add_argument("--headed", action="store_true",
                    help="show the browser; useful when debugging bot walls")
    ap.add_argument("--channel", default="",
                    help="browser to drive: '' = bundled Chromium, 'chrome' = installed "
                         "Google Chrome (gets past more bot protection)")
    args = ap.parse_args()
    global MAX_GUESSES
    MAX_GUESSES = args.max_guesses

    if args.shots_per_site < 1 or args.shots_per_site > 4:
        sys.exit("--shots-per-site must be between 1 and 4")

    asyncio.run(run(args))


if __name__ == "__main__":
    main()
