"""Vidya Creative & Interactive Studio: websites, interactive web apps, and playable HTML5 Canvas games.

Zero-dependency interactive creation engine (optionally steered by Vidya's LLM `brain`) with:
* Prompt repair via `director.analyze_prompt` and WCAG AA contrast-checked design tokens.
* Interactive single-file or multi-file websites & web apps (`saas`, `landing`, `dashboard`,
  `ecommerce`, `portfolio`, `docs`) with bespoke SVG graphics, responsive CSS, and rich vanilla JS.
* Playable 60 FPS HTML5 Canvas games (`platformer`, `shooter`, `puzzle`, `arcade`, `dungeon`, `racer`)
  featuring procedural WebAudio SFX/music, particles, screen-shake, HUD, levels, and touch/keyboard controls.
* Automated static/runtime quality verification (`audit_web_project`, `check_js_syntax`) and closed-loop
  LLM repair (`repair_web_project`).
"""
import argparse
from html import escape
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import uuid

from agents import Tool, schema
import director
from safety import GUARD_FILES, has_secret, screen
from senses import BLOCKED_IMAGE

WEBSITE_ARCHETYPES = ("saas", "landing", "dashboard", "ecommerce", "portfolio", "docs")
GAME_GENRES = ("platformer", "shooter", "puzzle", "arcade", "dungeon", "racer")

THEMES = {
    "midnight_saas": dict(
        name="midnight_saas", bg="#0b1120", surface="#151f33", surface_alt="#1e293b",
        fg="#f8fafc", muted="#cbd5e1", accent="#38bdf8", accent_2="#34d399", border="#2a3a55",
    ),
    "cyberpunk": dict(
        name="cyberpunk", bg="#0a0614", surface="#171029", surface_alt="#23183d",
        fg="#f8f5ff", muted="#d4c7f7", accent="#f43f5e", accent_2="#22d3ee", border="#3b2663",
    ),
    "emerald": dict(
        name="emerald", bg="#061714", surface="#0f2924", surface_alt="#163a33",
        fg="#f0fdf9", muted="#bce6db", accent="#10b981", accent_2="#f59e0b", border="#215248",
    ),
    "ocean": dict(
        name="ocean", bg="#071526", surface="#0e243d", surface_alt="#153456",
        fg="#f0f9ff", muted="#bae6fd", accent="#0ea5e9", accent_2="#2dd4bf", border="#1e4976",
    ),
    "sunset": dict(
        name="sunset", bg="#1b0e14", surface="#2d1720", surface_alt="#3f202c",
        fg="#fff7ed", muted="#fed7aa", accent="#fb923c", accent_2="#f472b6", border="#5c2d3e",
    ),
    "minimal_light": dict(
        name="minimal_light", bg="#f8fafc", surface="#ffffff", surface_alt="#eef2f6",
        fg="#0f172a", muted="#334155", accent="#0284c7", accent_2="#059669", border="#cbd5e1",
    ),
    "retro_arcade": dict(
        name="retro_arcade", bg="#090915", surface="#14142b", surface_alt="#1f1f40",
        fg="#f8fafc", muted="#cbd5e1", accent="#facc15", accent_2="#ec4899", border="#333366",
    ),
    "forest": dict(
        name="forest", bg="#0d1710", surface="#16261b", surface_alt="#213828",
        fg="#f3faf5", muted="#c6e4ce", accent="#4ade80", accent_2="#eab308", border="#2f4f38",
    ),
}

_VOID_HTML_TAGS = frozenset({
    "area", "base", "br", "col", "embed", "hr", "img", "input", "link",
    "meta", "param", "source", "track", "wbr",
})


def _hex_to_rgb(hex_color):
    s = str(hex_color or "").strip().lstrip("#")
    if len(s) == 3:
        s = "".join(ch * 2 for ch in s)
    if len(s) != 6 or not re.fullmatch(r"[0-9a-fA-F]{6}", s):
        return (15, 23, 42)
    return tuple(int(s[i:i + 2], 16) for i in (0, 2, 4))


def _rel_lum(hex_color):
    r, g, b = _hex_to_rgb(hex_color)
    def _lin(c):
        x = c / 255.0
        return x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4
    return 0.2126 * _lin(r) + 0.7152 * _lin(g) + 0.0722 * _lin(b)


def contrast_ratio(hex_a, hex_b):
    """WCAG 2.1 contrast ratio between two hex colors (range 1.0–21.0)."""
    la, lb = _rel_lum(hex_a), _rel_lum(hex_b)
    hi, lo = max(la, lb), min(la, lb)
    return round((hi + 0.05) / (lo + 0.05), 2)


def build_theme_tokens(theme_or_prompt="midnight_saas"):
    """Select and WCAG-verify color design tokens inferred from a theme key or user prompt."""
    low = str(theme_or_prompt or "").lower()
    chosen = None
    if low.strip() in THEMES:
        chosen = dict(THEMES[low.strip()])
    elif any(k in low for k in ("cyber", "neon", "synth", "sci-fi", "space")):
        chosen = dict(THEMES["cyberpunk"])
    elif any(k in low for k in ("retro", "arcade", "pixel", "8-bit", "8bit")):
        chosen = dict(THEMES["retro_arcade"])
    elif any(k in low for k in ("light", "minimal", "clean", "white", "editorial", "docs")):
        chosen = dict(THEMES["minimal_light"])
    elif any(k in low for k in ("sunset", "warm", "coffee", "bakery", "restaurant", "orange")):
        chosen = dict(THEMES["sunset"])
    elif any(k in low for k in ("forest", "nature", "eco", "garden", "dungeon", "fantasy")):
        chosen = dict(THEMES["forest"])
    elif any(k in low for k in ("ocean", "sea", "marine", "travel", "water", "blue")):
        chosen = dict(THEMES["ocean"])
    elif any(k in low for k in ("emerald", "finance", "fintech", "health", "green")):
        chosen = dict(THEMES["emerald"])
    else:
        chosen = dict(THEMES["midnight_saas"])

    # Guarantee WCAG AA >= 4.5 contrast for body text on both bg and surface.
    for bg_key in ("bg", "surface"):
        if contrast_ratio(chosen["fg"], chosen[bg_key]) < 4.5:
            chosen["fg"] = "#ffffff" if _rel_lum(chosen[bg_key]) < 0.35 else "#0f172a"
        if contrast_ratio(chosen["muted"], chosen[bg_key]) < 4.5:
            chosen["muted"] = "#e2e8f0" if _rel_lum(chosen[bg_key]) < 0.35 else "#334155"
    chosen["contrast_fg_bg"] = contrast_ratio(chosen["fg"], chosen["bg"])
    chosen["contrast_fg_surface"] = contrast_ratio(chosen["fg"], chosen["surface"])
    return chosen


def _slugify(text, fallback="project"):
    words = re.findall(r"[a-z0-9]+", str(text or "").lower())
    slug = "-".join(words[:5])[:42].strip("-")
    return slug or fallback


def _extract_title(clean_prompt, fallback="Vidya Studio"):
    s = re.sub(
        r"(?i)^(?:please\s+)?(?:build|create|make|design|generate|develop|write)\s+"
        r"(?:me\s+)?(?:an?\s+)?(?:interactive\s+|playable\s+|modern\s+|responsive\s+|full\s+)*"
        r"(?:website|web\s*app|landing\s*page|site|dashboard|storefront|ecommerce|portfolio|docs|"
        r"game|html5\s+game|2d\s+game|3d\s+game)\s*(?:for|about|called|named|of)?\s*",
        "",
        str(clean_prompt or "").strip(),
    ).strip(" .:-")
    if not s:
        return fallback
    words = [w for w in re.split(r"\s+", s) if w][:6]
    return " ".join(w[:1].upper() + w[1:] for w in words)[:56]


def _screen_creative_prompt(prompt, corrected=""):
    for text in (str(prompt or ""), str(corrected or "")):
        refusal = screen(text)
        if refusal:
            raise ValueError(refusal)
        if BLOCKED_IMAGE.search(text):
            raise ValueError("Refused: that creative request is not allowed.")


def plan_website(prompt, archetype="auto", brain=None):
    """Repair user prompt, infer website archetype, theme tokens, sections, and structured sample data."""
    info = director.analyze_prompt(str(prompt or "Modern product website"), brain=brain, mode="general")
    clean = info["corrected"]
    _screen_creative_prompt(prompt, clean)
    low = clean.lower()
    arch = str(archetype or "auto").lower().strip()
    if arch not in WEBSITE_ARCHETYPES:
        if any(k in low for k in ("dashboard", "analytics", "metrics", "admin", "kpi", "tracker", "telemetry")):
            arch = "dashboard"
        elif any(k in low for k in ("shop", "store", "ecommerce", "e-commerce", "catalog", "cart", "products", "sneaker", "coffee shop")):
            arch = "ecommerce"
        elif any(k in low for k in ("portfolio", "agency", "photographer", "designer", "freelance", "studio showcase")):
            arch = "portfolio"
        elif any(k in low for k in ("docs", "documentation", "wiki", "api reference", "guide", "handbook", "blog")):
            arch = "docs"
        elif any(k in low for k in ("saas", "startup", "pricing", "platform", "ai tool", "cloud")):
            arch = "saas"
        else:
            arch = "landing"

    title = _extract_title(clean, fallback="Vidya Web Studio")
    theme = build_theme_tokens(clean)
    sections_map = {
        "saas": ["Hero", "Interactive Features", "Pricing Calculator", "FAQ", "Waitlist"],
        "landing": ["Hero", "Highlights", "Pricing Calculator", "FAQ", "Contact"],
        "dashboard": ["KPI Overview", "Interactive Trend Chart", "Filterable Data Table", "CSV Export"],
        "ecommerce": ["Hero Banner", "Search & Category Filter", "Product Catalog", "Interactive Cart Drawer"],
        "portfolio": ["Hero Statement", "Filterable Work Gallery", "Project Lightbox", "Contact"],
        "docs": ["Sidebar Navigation", "Instant Search", "Interactive Code Tabs", "API Reference"],
    }
    return dict(
        kind="website",
        archetype=arch,
        title=title,
        tagline=clean[:150],
        original=info["original"],
        corrected=clean,
        fixes=info["fixes"],
        theme=theme,
        sections=sections_map[arch],
    )


def plan_game(prompt, genre="auto", brain=None):
    """Repair user prompt, infer game genre, theme, mechanics, progression levels, and audio cues."""
    info = director.analyze_prompt(str(prompt or "Arcade adventure game"), brain=brain, mode="general")
    clean = info["corrected"]
    _screen_creative_prompt(prompt, clean)
    low = clean.lower()
    g = str(genre or "auto").lower().strip()
    if g not in GAME_GENRES:
        if any(k in low for k in ("race", "racing", "racer", "car", "drift", "highway", "3d", "outrun", "speed")):
            g = "racer"
        elif any(k in low for k in ("dungeon", "rpg", "roguelike", "knight", "maze", "castle", "quest", "dragon")):
            g = "dungeon"
        elif any(k in low for k in ("puzzle", "2048", "tile", "merge", "grid", "logic", "match", "memory")):
            g = "puzzle"
        elif any(k in low for k in ("shoot", "shooter", "space", "starship", "galaxy", "invader", "laser", "alien")):
            g = "shooter"
        elif any(k in low for k in ("platform", "platformer", "jump", "mario", "side-scroll", "cyber ninja", "fox")):
            g = "platformer"
        else:
            g = "arcade"

    title = _extract_title(clean, fallback="Vidya Quest")
    theme = build_theme_tokens(clean if any(w in low for w in ("light", "forest", "sunset", "ocean", "emerald")) else f"retro arcade {clean}")
    controls_map = {
        "platformer": "Arrow/WASD to move, Space/Up to jump (variable height + coyote time), P pause, R restart",
        "shooter": "Arrow/WASD to steer ship, Space to fire (auto-fire supported), P pause, R restart",
        "puzzle": "Arrow/WASD or swipe to slide & merge tiles, Z to undo, H for hint, R restart",
        "arcade": "Left/Right or Mouse/Touch to move paddle, Space to launch/fire laser, P pause, R restart",
        "dungeon": "Arrow/WASD to move & attack adjacent foes, Space to use potion, P pause, R restart",
        "racer": "Left/Right to steer, Up for throttle, Space for nitro boost, P pause, R restart",
    }
    return dict(
        kind="game",
        genre=g,
        title=title,
        description=clean[:160],
        original=info["original"],
        corrected=clean,
        fixes=info["fixes"],
        theme=theme,
        controls=controls_map[g],
        sfx=["jump", "laser", "coin", "powerup", "hit", "explosion", "victory"],
    )


# Website HTML/CSS/JS Builders ------------------------------------------------
def _website_css(theme):
    return f""":root {{
  --bg: {theme['bg']};
  --surface: {theme['surface']};
  --surface-alt: {theme['surface_alt']};
  --fg: {theme['fg']};
  --muted: {theme['muted']};
  --accent: {theme['accent']};
  --accent-2: {theme['accent_2']};
  --border: {theme['border']};
  --radius: 14px;
}}
body.light-mode {{
  --bg: #f8fafc;
  --surface: #ffffff;
  --surface-alt: #eef2f6;
  --fg: #0f172a;
  --muted: #334155;
  --border: #cbd5e1;
}}
* {{ box-sizing: border-box; }}
body {{
  margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
  background: var(--bg); color: var(--fg); line-height: 1.6;
}}
a {{ color: var(--accent); text-decoration: none; }}
.container {{ max-width: 1120px; margin: 0 auto; padding: 0 20px; }}
header {{
  position: sticky; top: 0; z-index: 20; backdrop-filter: blur(10px);
  background: color-mix(in srgb, var(--bg) 88%, transparent);
  border-bottom: 1px solid var(--border);
}}
.nav {{ display: flex; align-items: center; justify-content: space-between; gap: 16px; padding: 14px 0; }}
.brand {{ font-weight: 800; font-size: 1.15rem; letter-spacing: -0.02em; display: flex; align-items: center; gap: 10px; }}
.brand-dot {{ width: 12px; height: 12px; border-radius: 50%; background: var(--accent); display: inline-block; }}
.nav-links {{ display: flex; gap: 18px; align-items: center; flex-wrap: wrap; }}
.btn {{
  display: inline-flex; align-items: center; justify-content: center; gap: 8px;
  padding: 10px 18px; border-radius: 10px; border: 1px solid var(--border);
  background: var(--surface-alt); color: var(--fg); font-weight: 600; cursor: pointer;
}}
.btn-primary {{ background: var(--accent); color: #0b1120; border-color: transparent; }}
.btn:focus-visible, input:focus-visible, select:focus-visible {{ outline: 2px solid var(--accent); outline-offset: 2px; }}
.hero {{ padding: 56px 0 40px; display: grid; grid-template-columns: 1.15fr 0.85fr; gap: 32px; align-items: center; }}
.hero h1 {{ font-size: clamp(2rem, 4vw, 3.2rem); line-height: 1.12; margin: 0 0 14px; }}
.lead {{ color: var(--muted); font-size: 1.08rem; margin: 0 0 24px; }}
.card {{
  background: var(--surface); border: 1px solid var(--border);
  border-radius: var(--radius); padding: 22px;
}}
.grid {{ display: grid; gap: 20px; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); }}
.section {{ padding: 36px 0; }}
.section h2 {{ margin: 0 0 18px; font-size: 1.65rem; }}
.pill {{
  display: inline-block; padding: 4px 10px; border-radius: 999px; font-size: 0.82rem;
  background: var(--surface-alt); border: 1px solid var(--border); color: var(--muted);
}}
input, select, textarea {{
  background: var(--surface-alt); color: var(--fg); border: 1px solid var(--border);
  border-radius: 10px; padding: 10px 12px; font: inherit;
}}
table {{ width: 100%; border-collapse: collapse; }}
th, td {{ text-align: left; padding: 11px 12px; border-bottom: 1px solid var(--border); }}
th {{ color: var(--muted); cursor: pointer; user-select: none; }}
.drawer {{
  position: fixed; right: 0; top: 0; bottom: 0; width: min(380px, 92vw);
  background: var(--surface); border-left: 1px solid var(--border); padding: 22px;
  transform: translateX(105%); transition: transform 0.22s ease; z-index: 40; overflow-y: auto;
}}
.drawer.open {{ transform: translateX(0); }}
.modal-bg {{
  position: fixed; inset: 0; background: rgba(0,0,0,0.65); display: none;
  align-items: center; justify-content: center; z-index: 50; padding: 16px;
}}
.modal-bg.open {{ display: flex; }}
.modal {{ max-width: 560px; width: 100%; background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius); padding: 24px; }}
footer {{ border-top: 1px solid var(--border); padding: 28px 0; margin-top: 40px; color: var(--muted); font-size: 0.92rem; }}
.hero-art svg, .hero-art img {{ width: 100%; height: auto; border-radius: var(--radius); display: block; }}
@media (max-width: 820px) {{ .hero {{ grid-template-columns: 1fr; }} }}
"""


def _website_body_and_js(spec, hero_markup):
    arch = spec["archetype"]
    t = escape(spec["title"])
    tag = escape(spec["tagline"])
    base_js = """
(function() {
  const themeBtn = document.getElementById("theme-toggle");
  if (localStorage.getItem("vidya_theme") === "light") document.body.classList.add("light-mode");
  if (themeBtn) {
    themeBtn.addEventListener("click", () => {
      document.body.classList.toggle("light-mode");
      localStorage.setItem("vidya_theme", document.body.classList.contains("light-mode") ? "light" : "dark");
    });
  }
"""
    if arch == "dashboard":
        body = f"""
<main class="container">
  <section class="section">
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:12px;">
      <div><span class="pill">Live Analytics Workspace</span><h1 style="margin:8px 0 4px;">{t}</h1><p class="lead" style="margin:0;">{tag}</p></div>
      <div style="display:flex;gap:8px;flex-wrap:wrap;">
        <button class="btn btn-primary" data-range="7D">7D</button>
        <button class="btn" data-range="30D">30D</button>
        <button class="btn" data-range="1Y">1Y</button>
        <button class="btn" id="export-csv">Export CSV</button>
      </div>
    </div>
  </section>
  <section class="grid" id="kpi-grid"></section>
  <section class="section card">
    <h2 style="margin-top:0;">Performance Trend</h2>
    <div id="chart-host" style="width:100%;overflow-x:auto;"></div>
  </section>
  <section class="section card">
    <div style="display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;margin-bottom:14px;">
      <h2 style="margin:0;">Records</h2>
      <input id="table-filter" type="search" placeholder="Filter records..." aria-label="Filter records">
    </div>
    <div style="overflow-x:auto;">
      <table>
        <thead><tr><th data-sort="name">Segment</th><th data-sort="users">Active Users</th><th data-sort="revenue">Revenue ($)</th><th data-sort="growth">Growth (%)</th></tr></thead>
        <tbody id="data-rows"></tbody>
      </table>
    </div>
  </section>
</main>"""
        js = base_js + """
  const DATASETS = {
    "7D": { kpis: [["Active Users", "18,420", "+12.4%"], ["Revenue", "$48,900", "+9.8%"], ["Conversion", "4.72%", "+0.6%"], ["Latency", "42 ms", "-14%"]],
            series: [["Mon", 62], ["Tue", 74], ["Wed", 69], ["Thu", 88], ["Fri", 95], ["Sat", 81], ["Sun", 104]] },
    "30D": { kpis: [["Active Users", "72,110", "+18.2%"], ["Revenue", "$194,200", "+15.1%"], ["Conversion", "4.95%", "+0.9%"], ["Latency", "39 ms", "-19%"]],
             series: [["W1", 140], ["W2", 168], ["W3", 192], ["W4", 228]] },
    "1Y": { kpis: [["Active Users", "842,900", "+64.0%"], ["Revenue", "$2.38M", "+58.4%"], ["Conversion", "5.14%", "+1.3%"], ["Latency", "36 ms", "-28%"]],
            series: [["Q1", 410], ["Q2", 540], ["Q3", 690], ["Q4", 890]] }
  };
  let rows = [
    { name: "Enterprise Cloud", users: 14200, revenue: 88400, growth: 24.5 },
    { name: "Self-Serve Pro", users: 29150, revenue: 64200, growth: 18.2 },
    { name: "Developer API", users: 19800, revenue: 31900, growth: 31.4 },
    { name: "Starter Teams", users: 8960, revenue: 9700, growth: 11.0 }
  ];
  let sortKey = "revenue", sortDesc = true;
  function renderRange(r) {
    const d = DATASETS[r];
    document.getElementById("kpi-grid").innerHTML = d.kpis.map(k =>
      '<article class="card"><div class="pill">' + k[2] + '</div><div style="font-size:1.8rem;font-weight:800;margin-top:8px;">' + k[1] + '</div><div style="color:var(--muted);">' + k[0] + '</div></article>'
    ).join("");
    const maxV = Math.max(...d.series.map(s => s[1]), 1);
    const w = 720, h = 230, slot = (w - 80) / d.series.length;
    const bars = d.series.map((s, i) => {
      const bh = Math.max(8, (s[1] / maxV) * 150);
      const bx = 48 + i * slot + slot * 0.18, bw = slot * 0.64, by = 185 - bh;
      return '<rect x="' + bx.toFixed(1) + '" y="' + by.toFixed(1) + '" width="' + bw.toFixed(1) + '" height="' + bh.toFixed(1) + '" rx="6" fill="var(--accent)"/>' +
             '<text x="' + (bx + bw / 2).toFixed(1) + '" y="' + (by - 6).toFixed(1) + '" text-anchor="middle" fill="var(--fg)" font-size="12">' + s[1] + '</text>' +
             '<text x="' + (bx + bw / 2).toFixed(1) + '" y="208" text-anchor="middle" fill="var(--muted)" font-size="12">' + s[0] + '</text>';
    }).join("");
    document.getElementById("chart-host").innerHTML = '<svg viewBox="0 0 ' + w + ' ' + h + '" width="100%" role="img" aria-label="Performance bar chart">' + bars + '</svg>';
  }
  function renderTable() {
    const q = (document.getElementById("table-filter").value || "").toLowerCase();
    const list = rows.filter(r => r.name.toLowerCase().includes(q)).sort((a, b) => {
      const av = a[sortKey], bv = b[sortKey];
      return sortDesc ? (av < bv ? 1 : -1) : (av > bv ? 1 : -1);
    });
    document.getElementById("data-rows").innerHTML = list.map(r =>
      '<tr><td>' + r.name + '</td><td>' + r.users.toLocaleString() + '</td><td>$' + r.revenue.toLocaleString() + '</td><td>+' + r.growth + '%</td></tr>'
    ).join("");
  }
  document.querySelectorAll("[data-range]").forEach(btn => btn.addEventListener("click", () => {
    document.querySelectorAll("[data-range]").forEach(b => b.classList.remove("btn-primary"));
    btn.classList.add("btn-primary");
    renderRange(btn.dataset.range);
  }));
  document.querySelectorAll("th[data-sort]").forEach(th => th.addEventListener("click", () => {
    sortDesc = sortKey === th.dataset.sort ? !sortDesc : true;
    sortKey = th.dataset.sort;
    renderTable();
  }));
  document.getElementById("table-filter").addEventListener("input", renderTable);
  document.getElementById("export-csv").addEventListener("click", () => {
    const csv = "Segment,Users,Revenue,Growth\\n" + rows.map(r => [r.name, r.users, r.revenue, r.growth].join(",")).join("\\n");
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
    a.download = "analytics.csv";
    a.click();
  });
  renderRange("7D");
  renderTable();
})();"""
    elif arch == "ecommerce":
        body = f"""
<main class="container">
  <section class="hero">
    <div>
      <span class="pill">Curated Storefront</span>
      <h1>{t}</h1>
      <p class="lead">{tag}</p>
      <div style="display:flex;gap:10px;flex-wrap:wrap;">
        <input id="shop-search" type="search" placeholder="Search products..." aria-label="Search products">
        <select id="shop-cat" aria-label="Filter category"><option value="all">All Categories</option><option value="gear">Gear</option><option value="studio">Studio</option><option value="accessories">Accessories</option></select>
        <button class="btn btn-primary" id="open-cart">Cart (<span id="cart-count">0</span>)</button>
      </div>
    </div>
    <div class="hero-art">{hero_markup}</div>
  </section>
  <section class="section"><div class="grid" id="product-grid"></div></section>
</main>
<aside class="drawer" id="cart-drawer" aria-label="Shopping cart">
  <div style="display:flex;justify-content:space-between;align-items:center;">
    <h2 style="margin:0;">Your Cart</h2>
    <button class="btn" id="close-cart">Close</button>
  </div>
  <div id="cart-items" style="margin:18px 0;"></div>
  <div style="border-top:1px solid var(--border);padding-top:14px;display:flex;justify-content:space-between;font-weight:700;">
    <span>Subtotal</span><span id="cart-total">$0.00</span>
  </div>
  <button class="btn btn-primary" id="checkout-btn" style="width:100%;margin-top:14px;">Preview Order Summary</button>
  <p id="checkout-msg" style="color:var(--accent-2);margin-top:10px;"></p>
</aside>"""
        js = base_js + """
  const PRODUCTS = [
    { id: 1, name: "Apex Studio Headphones", cat: "studio", price: 189, desc: "Low-latency closed-back monitors." },
    { id: 2, name: "Vector Mechanical Keypad", cat: "gear", price: 129, desc: "Hot-swappable tactile switches." },
    { id: 3, name: "Aurora Desk Lamp", cat: "studio", price: 79, desc: "CRI 97 adjustable color temperature." },
    { id: 4, name: "Nomad Carbon Sleeve", cat: "accessories", price: 54, desc: "Weather-resistant padded carry." },
    { id: 5, name: "Pulse USB-C Audio Dock", cat: "gear", price: 149, desc: "24-bit studio preamp and DAC." },
    { id: 6, name: "Precision Aluminum Stand", cat: "accessories", price: 68, desc: "Ergonomic CNC-milled riser." }
  ];
  let cart = JSON.parse(localStorage.getItem("vidya_cart") || "[]");
  const drawer = document.getElementById("cart-drawer");
  function saveCart() { localStorage.setItem("vidya_cart", JSON.stringify(cart)); renderCart(); }
  function addToCart(id) {
    const found = cart.find(c => c.id === id);
    if (found) found.qty += 1; else cart.push({ id, qty: 1 });
    saveCart();
  }
  function renderProducts() {
    const q = (document.getElementById("shop-search").value || "").toLowerCase();
    const cat = document.getElementById("shop-cat").value;
    const items = PRODUCTS.filter(p => (cat === "all" || p.cat === cat) && (p.name.toLowerCase().includes(q) || p.desc.toLowerCase().includes(q)));
    document.getElementById("product-grid").innerHTML = items.map(p =>
      '<article class="card"><span class="pill">' + p.cat + '</span><h3 style="margin:10px 0 6px;">' + p.name + '</h3>' +
      '<p style="color:var(--muted);min-height:44px;">' + p.desc + '</p>' +
      '<div style="display:flex;justify-content:space-between;align-items:center;"><strong>$' + p.price + '</strong>' +
      '<button class="btn btn-primary" data-add="' + p.id + '">Add to Cart</button></div></article>'
    ).join("") || '<p class="lead">No matching products found.</p>';
    document.querySelectorAll("[data-add]").forEach(b => b.addEventListener("click", () => addToCart(Number(b.dataset.add))));
  }
  function renderCart() {
    const count = cart.reduce((s, c) => s + c.qty, 0);
    document.getElementById("cart-count").textContent = String(count);
    let total = 0;
    document.getElementById("cart-items").innerHTML = cart.map(c => {
      const p = PRODUCTS.find(x => x.id === c.id);
      if (!p) return "";
      total += p.price * c.qty;
      return '<div style="display:flex;justify-content:space-between;align-items:center;padding:8px 0;border-bottom:1px solid var(--border);">' +
        '<div><strong>' + p.name + '</strong><div style="color:var(--muted);">$' + p.price + ' x ' + c.qty + '</div></div>' +
        '<div style="display:flex;gap:6px;"><button class="btn" data-dec="' + c.id + '">-</button><button class="btn" data-inc="' + c.id + '">+</button></div></div>';
    }).join("") || '<p style="color:var(--muted);">Cart is empty.</p>';
    document.getElementById("cart-total").textContent = "$" + total.toFixed(2);
    document.querySelectorAll("[data-inc]").forEach(b => b.addEventListener("click", () => { addToCart(Number(b.dataset.inc)); }));
    document.querySelectorAll("[data-dec]").forEach(b => b.addEventListener("click", () => {
      const idx = cart.findIndex(x => x.id === Number(b.dataset.dec));
      if (idx >= 0) { cart[idx].qty -= 1; if (cart[idx].qty <= 0) cart.splice(idx, 1); saveCart(); }
    }));
  }
  document.getElementById("open-cart").addEventListener("click", () => drawer.classList.add("open"));
  document.getElementById("close-cart").addEventListener("click", () => drawer.classList.remove("open"));
  document.getElementById("shop-search").addEventListener("input", renderProducts);
  document.getElementById("shop-cat").addEventListener("change", renderProducts);
  document.getElementById("checkout-btn").addEventListener("click", () => {
    document.getElementById("checkout-msg").textContent = cart.length ? "Demo cart ready: " + cart.length + " item line(s) saved locally." : "Add an item first.";
  });
  renderProducts();
  renderCart();
})();"""
    elif arch == "portfolio":
        body = f"""
<main class="container">
  <section class="hero">
    <div>
      <span class="pill">Interactive Showcase</span>
      <h1>{t}</h1>
      <p class="lead">{tag}</p>
      <div style="display:flex;gap:8px;flex-wrap:wrap;">
        <button class="btn btn-primary" data-cat="all">All Work</button>
        <button class="btn" data-cat="web">Web Apps</button>
        <button class="btn" data-cat="media">Media</button>
        <button class="btn" data-cat="games">Games</button>
      </div>
    </div>
    <div class="hero-art">{hero_markup}</div>
  </section>
  <section class="section"><div class="grid" id="work-grid"></div></section>
</main>
<div class="modal-bg" id="work-modal" role="dialog" aria-modal="true" aria-labelledby="modal-title">
  <div class="modal">
    <h2 id="modal-title" style="margin-top:0;"></h2>
    <p id="modal-desc" class="lead"></p>
    <button class="btn btn-primary" id="close-modal">Close Preview</button>
  </div>
</div>"""
        js = base_js + """
  const WORKS = [
    { title: "Pulse Telemetry Suite", cat: "web", summary: "Real-time data visualization platform with sub-50ms rendering." },
    { title: "Solstice Storyboard Engine", cat: "media", summary: "Multi-shot color-consistent film generator with WebVTT captions." },
    { title: "Orbital Drift Arcade", cat: "games", summary: "60 FPS Canvas arcade shooter with WebAudio procedural synth." },
    { title: "Atlas Design System", cat: "web", summary: "WCAG AA accessible component library in pure HTML & CSS." }
  ];
  const modal = document.getElementById("work-modal");
  function renderWorks(cat) {
    const items = WORKS.filter(w => cat === "all" || w.cat === cat);
    document.getElementById("work-grid").innerHTML = items.map((w, i) =>
      '<article class="card"><span class="pill">' + w.cat + '</span><h3>' + w.title + '</h3>' +
      '<p style="color:var(--muted);">' + w.summary + '</p>' +
      '<button class="btn" data-open="' + i + '">Inspect Case Study</button></article>'
    ).join("");
    document.querySelectorAll("[data-open]").forEach(btn => btn.addEventListener("click", () => {
      const item = items[Number(btn.dataset.open)];
      document.getElementById("modal-title").textContent = item.title;
      document.getElementById("modal-desc").textContent = item.summary;
      modal.classList.add("open");
    }));
  }
  document.querySelectorAll("[data-cat]").forEach(b => b.addEventListener("click", () => {
    document.querySelectorAll("[data-cat]").forEach(x => x.classList.remove("btn-primary"));
    b.classList.add("btn-primary");
    renderWorks(b.dataset.cat);
  }));
  document.getElementById("close-modal").addEventListener("click", () => modal.classList.remove("open"));
  renderWorks("all");
})();"""
    elif arch == "docs":
        body = f"""
<main class="container" style="display:grid;grid-template-columns:240px 1fr;gap:28px;padding-top:28px;">
  <aside class="card" style="align-self:start;">
    <input id="docs-search" type="search" placeholder="Search docs..." aria-label="Search docs" style="width:100%;margin-bottom:14px;">
    <nav id="docs-nav" style="display:flex;flex-direction:column;gap:8px;"></nav>
  </aside>
  <article>
    <span class="pill">Interactive Documentation</span>
    <h1 style="margin:8px 0 8px;">{t}</h1>
    <p class="lead">{tag}</p>
    <div id="docs-content" class="grid" style="grid-template-columns:1fr;"></div>
  </article>
</main>"""
        js = base_js + """
  const ARTICLES = [
    { id: "quickstart", title: "Quickstart", body: "Install once and run locally with zero cloud lock-in.", code: "python cli.py doctor\\npython cli.py create website 'SaaS landing page'" },
    { id: "api", title: "API Reference", body: "Use structured JSON endpoints for analysis, generation, and automated QA audits.", code: "POST /creator/build { \\"kind\\": \\"website\\", \\"prompt\\": \\"Analytics dashboard\\" }" },
    { id: "security", title: "Security & Accessibility", body: "Every bundle enforces WCAG AA contrast, zero secret leakage, and clean semantic HTML.", code: "python cli.py create audit ./index.html" }
  ];
  function renderDocs() {
    const q = (document.getElementById("docs-search").value || "").toLowerCase();
    const list = ARTICLES.filter(a => a.title.toLowerCase().includes(q) || a.body.toLowerCase().includes(q));
    document.getElementById("docs-nav").innerHTML = list.map(a => '<a href="#' + a.id + '">' + a.title + '</a>').join("");
    document.getElementById("docs-content").innerHTML = list.map((a, i) =>
      '<section class="card" id="' + a.id + '"><h2 style="margin-top:0;">' + a.title + '</h2><p>' + a.body + '</p>' +
      '<pre style="background:var(--surface-alt);padding:14px;border-radius:10px;overflow-x:auto;"><code>' + a.code + '</code></pre>' +
      '<button class="btn" data-copy="' + i + '">Copy Snippet</button></section>'
    ).join("") || '<p class="lead">No matching documentation sections.</p>';
    document.querySelectorAll("[data-copy]").forEach(btn => btn.addEventListener("click", () => {
      const txt = list[Number(btn.dataset.copy)].code;
      if (navigator.clipboard) navigator.clipboard.writeText(txt).catch(() => {});
      btn.textContent = "Copied!";
      setTimeout(() => { btn.textContent = "Copy Snippet"; }, 1200);
    }));
  }
  document.getElementById("docs-search").addEventListener("input", renderDocs);
  renderDocs();
})();"""
    else:  # saas / landing
        body = f"""
<main class="container">
  <section class="hero">
    <div>
      <span class="pill">Built with Vidya Studio</span>
      <h1>{t}</h1>
      <p class="lead">{tag}</p>
      <div style="display:flex;gap:12px;flex-wrap:wrap;">
        <a class="btn btn-primary" href="#pricing">Explore Plans</a>
        <a class="btn" href="#contact">Request Demo</a>
      </div>
    </div>
    <div class="hero-art">{hero_markup}</div>
  </section>
  <section class="section" id="features">
    <h2>Core Capabilities</h2>
    <div class="grid">
      <article class="card"><h3>Fast & Responsive</h3><p style="color:var(--muted);">Fluid grid layout engineered for desktop, tablet, and mobile screens with zero dependencies.</p></article>
      <article class="card"><h3>Accessible by Default</h3><p style="color:var(--muted);">WCAG AA verified contrast tokens, semantic landmarks, and keyboard-first focus rings.</p></article>
      <article class="card"><h3>Interactive Experience</h3><p style="color:var(--muted);">Live pricing calculator, FAQ accordion, dark/light theme persistence, and validated forms.</p></article>
    </div>
  </section>
  <section class="section" id="pricing">
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:12px;margin-bottom:16px;">
      <h2 style="margin:0;">Simple Pricing</h2>
      <button class="btn" id="billing-toggle" aria-pressed="false">Billing: Monthly (Switch to Annual -20%)</button>
    </div>
    <div class="grid">
      <article class="card"><h3>Starter</h3><div style="font-size:2rem;font-weight:800;" data-price="19">$19/mo</div><p style="color:var(--muted);">Essential tools for solo builders.</p></article>
      <article class="card" style="border-color:var(--accent);"><span class="pill">Most Popular</span><h3>Pro</h3><div style="font-size:2rem;font-weight:800;" data-price="49">$49/mo</div><p style="color:var(--muted);">Full automation, analytics, and priority speed.</p></article>
      <article class="card"><h3>Enterprise</h3><div style="font-size:2rem;font-weight:800;" data-price="149">$149/mo</div><p style="color:var(--muted);">Dedicated support, SSO, and custom SLAs.</p></article>
    </div>
  </section>
  <section class="section" id="faq">
    <h2>Frequently Asked Questions</h2>
    <div class="card">
      <details open><summary style="cursor:pointer;font-weight:600;">Can I customize every section?</summary><p style="color:var(--muted);">Yes — clean CSS custom properties and vanilla JS make editing effortless.</p></details>
      <details style="margin-top:12px;"><summary style="cursor:pointer;font-weight:600;">Does it work offline?</summary><p style="color:var(--muted);">Yes, zero external scripts or trackers are required.</p></details>
    </div>
  </section>
  <section class="section" id="contact">
    <div class="card">
      <h2 style="margin-top:0;">Get Early Access</h2>
      <form id="waitlist-form" style="display:flex;gap:10px;flex-wrap:wrap;">
        <input id="email-input" type="email" required placeholder="you@company.com" aria-label="Email address" style="flex:1;min-width:220px;">
        <button class="btn btn-primary" type="submit">Join Waitlist</button>
      </form>
      <p id="form-status" style="color:var(--accent-2);margin:10px 0 0;"></p>
    </div>
  </section>
</main>"""
        js = base_js + """
  let annual = false;
  const toggle = document.getElementById("billing-toggle");
  if (toggle) {
    toggle.addEventListener("click", () => {
      annual = !annual;
      toggle.setAttribute("aria-pressed", String(annual));
      toggle.textContent = annual ? "Billing: Annual (-20% applied)" : "Billing: Monthly (Switch to Annual -20%)";
      document.querySelectorAll("[data-price]").forEach(el => {
        const base = Number(el.dataset.price);
        const val = annual ? Math.round(base * 0.8) : base;
        el.textContent = "$" + val + "/mo";
      });
    });
  }
  const form = document.getElementById("waitlist-form");
  if (form) {
    form.addEventListener("submit", e => {
      e.preventDefault();
      const email = (document.getElementById("email-input").value || "").trim();
      document.getElementById("form-status").textContent = email ? "Thanks! " + email + " has been registered locally." : "Enter a valid email.";
      form.reset();
    });
  }
})();"""
    return body, js


def _assemble_website_bundle(spec, bundle="single"):
    svg_kind = "bar" if spec["archetype"] == "dashboard" else "illustration"
    hero_svg = director.generate_svg_graphic(spec["corrected"], kind=svg_kind, title=spec["title"], width=640, height=380)
    css = _website_css(spec["theme"])
    hero_markup = hero_svg if bundle == "single" else '<img src="assets/hero.svg" alt="' + escape(spec["title"]) + ' illustration">'
    body_html, js = _website_body_and_js(spec, hero_markup)
    t = escape(spec["title"])
    header_html = f"""<header>
  <div class="container nav">
    <div class="brand"><span class="brand-dot" aria-hidden="true"></span><span>{t}</span></div>
    <nav class="nav-links" aria-label="Primary">
      <button class="btn" id="theme-toggle" type="button">Toggle Theme</button>
    </nav>
  </div>
</header>"""
    footer_html = f'<footer><div class="container">&copy; {t} &mdash; Created with Vidya Creative Studio</div></footer>'

    if bundle == "multifile":
        html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{t}</title>
  <link rel="stylesheet" href="styles.css">
</head>
<body>
{header_html}
{body_html}
{footer_html}
  <script src="app.js"></script>
</body>
</html>
"""
        manifest = json.dumps(dict(name=spec["title"], archetype=spec["archetype"], theme=spec["theme"]["name"]), indent=2)
        return html, {
            "index.html": html,
            "styles.css": css,
            "app.js": js,
            "assets/hero.svg": hero_svg,
            "manifest.json": manifest,
        }

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{t}</title>
  <style>
{css}
  </style>
</head>
<body>
{header_html}
{body_html}
{footer_html}
  <script>
{js}
  </script>
</body>
</html>
"""
    return html, {"index.html": html}


# Playable 60 FPS HTML5 Canvas Game Engine ------------------------------------
_SHARED_GAME_RUNTIME_JS = r"""
const SoundFX = (() => {
  let ctx = null, muted = false;
  function ensure() {
    if (muted) return null;
    if (!ctx) {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (AC) ctx = new AC();
    }
    if (ctx && ctx.state === "suspended") ctx.resume().catch(() => {});
    return ctx;
  }
  function tone(f1, f2, dur, type, vol) {
    const c = ensure();
    if (!c) return;
    const o = c.createOscillator(), g = c.createGain();
    o.type = type || "triangle";
    o.frequency.setValueAtTime(f1, c.currentTime);
    if (f2) o.frequency.exponentialRampToValueAtTime(Math.max(30, f2), c.currentTime + dur);
    g.gain.setValueAtTime(vol || 0.12, c.currentTime);
    g.gain.exponentialRampToValueAtTime(0.001, c.currentTime + dur);
    o.connect(g); g.connect(c.destination);
    o.start(); o.stop(c.currentTime + dur);
  }
  return {
    toggleMute() { muted = !muted; return muted; },
    jump() { tone(240, 620, 0.16, "triangle", 0.13); },
    laser() { tone(980, 180, 0.12, "sawtooth", 0.08); },
    coin() { tone(987, 1318, 0.14, "sine", 0.12); },
    powerup() { tone(440, 880, 0.28, "triangle", 0.14); },
    hit() { tone(160, 55, 0.18, "square", 0.12); },
    explosion() { tone(120, 35, 0.34, "sawtooth", 0.16); },
    victory() { tone(523, 1046, 0.36, "triangle", 0.15); }
  };
})();
"""


def _game_engine_js(spec):
    genre = spec["genre"]
    accent = spec["theme"]["accent"]
    accent2 = spec["theme"]["accent_2"]
    bg = spec["theme"]["bg"]
    storage_key = "vidya_hs_" + _slugify(spec["title"], "game")

    header = f"""(function() {{
{_SHARED_GAME_RUNTIME_JS}
  const canvas = document.getElementById("game-canvas");
  const ctx = canvas.getContext("2d");
  const W = 800, H = 500;
  canvas.width = W; canvas.height = H;
  const ACCENT = {json.dumps(accent)}, ACCENT2 = {json.dumps(accent2)}, BG = {json.dumps(bg)};
  const HS_KEY = {json.dumps(storage_key)};
  const keys = {{}};
  let score = 0, highScore = Number(localStorage.getItem(HS_KEY) || 0), level = 1, lives = 3;
  let paused = false, gameOver = false, started = false, shake = 0;
  let particles = [];

  function addScore(pts) {{
    score += pts;
    if (score > highScore) {{ highScore = score; localStorage.setItem(HS_KEY, String(highScore)); }}
    syncHud();
  }}
  function syncHud() {{
    document.getElementById("hud-score").textContent = String(score);
    document.getElementById("hud-best").textContent = String(highScore);
    document.getElementById("hud-level").textContent = String(level);
    document.getElementById("hud-lives").textContent = String(lives);
  }}
  function burst(x, y, color, n) {{
    for (let i = 0; i < (n || 12); i++) {{
      const a = Math.random() * Math.PI * 2, sp = 60 + Math.random() * 190;
      particles.push({{ x, y, vx: Math.cos(a) * sp, vy: Math.sin(a) * sp, life: 0.45 + Math.random() * 0.35, color: color || ACCENT }});
    }}
  }}
  function updateParticles(dt) {{
    particles = particles.filter(p => {{
      p.x += p.vx * dt; p.y += p.vy * dt; p.life -= dt;
      return p.life > 0;
    }});
    if (shake > 0) shake = Math.max(0, shake - dt * 24);
  }}
  function drawParticles() {{
    particles.forEach(p => {{
      ctx.globalAlpha = Math.max(0, p.life * 1.4);
      ctx.fillStyle = p.color;
      ctx.fillRect(p.x - 3, p.y - 3, 6, 6);
    }});
    ctx.globalAlpha = 1;
  }}
  function showOverlay(title, sub, btnLabel) {{
    const ov = document.getElementById("game-overlay");
    document.getElementById("ov-title").textContent = title;
    document.getElementById("ov-sub").textContent = sub;
    document.getElementById("start-btn").textContent = btnLabel || "Play";
    ov.style.display = "flex";
  }}
  function hideOverlay() {{ document.getElementById("game-overlay").style.display = "none"; }}
  window.addEventListener("keydown", e => {{
    if (["ArrowUp","ArrowDown","ArrowLeft","ArrowRight"," "].includes(e.key)) e.preventDefault();
    keys[e.key.toLowerCase()] = true;
    if (e.key.toLowerCase() === "p" && started && !gameOver) {{ paused = !paused; if (paused) showOverlay("Paused", "Press P to resume", "Resume"); else hideOverlay(); }}
    if (e.key.toLowerCase() === "r") {{ resetGame(); }}
    if (typeof onKeyPress === "function") onKeyPress(e.key.toLowerCase());
  }});
  window.addEventListener("keyup", e => {{ keys[e.key.toLowerCase()] = false; }});
  document.querySelectorAll("[data-touch]").forEach(btn => {{
    const k = btn.dataset.touch;
    const down = e => {{ e.preventDefault(); keys[k] = true; if (typeof onKeyPress === "function") onKeyPress(k); }};
    const up = e => {{ e.preventDefault(); keys[k] = false; }};
    btn.addEventListener("pointerdown", down); btn.addEventListener("pointerup", up); btn.addEventListener("pointerleave", up);
  }});
  document.getElementById("mute-btn").addEventListener("click", e => {{
    const m = SoundFX.toggleMute();
    e.target.textContent = m ? "Audio: Off" : "Audio: On";
  }});
  document.getElementById("restart-btn").addEventListener("click", () => resetGame());
  document.getElementById("start-btn").addEventListener("click", () => {{
    if (paused && !gameOver) {{ paused = false; hideOverlay(); return; }}
    started = true; paused = false; hideOverlay(); if (gameOver) resetGame();
  }});
"""

    if genre == "platformer":
        core = """
  let player, platforms, coins, enemies, portal, coyote = 0;
  function buildLevel(lv) {
    player = { x: 60, y: 360, w: 28, h: 34, vx: 0, vy: 0, onGround: false };
    platforms = [
      { x: 0, y: 455, w: 800, h: 45, mv: 0 },
      { x: 130, y: 365, w: 130, h: 16, mv: 0 },
      { x: 310, y: 295, w: 130, h: 16, mv: 55 + lv * 10, base: 310 },
      { x: 510, y: 235, w: 140, h: 16, mv: 0 },
      { x: 220, y: 175, w: 130, h: 16, mv: 45 + lv * 8, base: 220 },
      { x: 650, y: 155, w: 120, h: 16, mv: 0 }
    ];
    coins = [{ x: 185, y: 332 }, { x: 365, y: 262 }, { x: 570, y: 202 }, { x: 280, y: 142 }, { x: 700, y: 122 }].map(c => ({ ...c, got: false }));
    enemies = [
      { x: 420, y: 427, w: 28, h: 28, dir: 1, lo: 220, hi: 740, sp: 95 + lv * 18 },
      { x: 540, y: 207, w: 26, h: 28, dir: -1, lo: 515, hi: 620, sp: 70 + lv * 12 }
    ];
    portal = { x: 710, y: 105, r: 22 };
  }
  function onKeyPress(k) {
    if ((k === " " || k === "arrowup" || k === "w") && coyote > 0 && started && !paused && !gameOver) {
      player.vy = -540; coyote = 0; SoundFX.jump(); burst(player.x + 14, player.y + 34, ACCENT2, 6);
    }
  }
  function resetGame() { score = 0; level = 1; lives = 3; gameOver = false; paused = false; started = true; hideOverlay(); buildLevel(level); syncHud(); }
  function update(dt, now) {
    const move = (keys["arrowright"] || keys["d"] ? 1 : 0) - (keys["arrowleft"] || keys["a"] ? 1 : 0);
    player.vx = move * 260;
    player.vy += 1280 * dt;
    player.x = Math.max(0, Math.min(W - player.w, player.x + player.vx * dt));
    player.y += player.vy * dt;
    player.onGround = false;
    platforms.forEach(p => {
      if (p.mv) p.x = p.base + Math.sin(now * 1.4) * p.mv;
      if (player.vy >= 0 && player.x + player.w > p.x && player.x < p.x + p.w && player.y + player.h >= p.y && player.y + player.h <= p.y + p.h + 16) {
        player.y = p.y - player.h; player.vy = 0; player.onGround = true;
      }
    });
    coyote = player.onGround ? 0.12 : Math.max(0, coyote - dt);
    coins.forEach(c => {
      if (!c.got && Math.hypot(player.x + 14 - c.x, player.y + 17 - c.y) < 26) {
        c.got = true; addScore(100); SoundFX.coin(); burst(c.x, c.y, "#facc15", 10);
      }
    });
    enemies.forEach((e, idx) => {
      e.x += e.dir * e.sp * dt;
      if (e.x < e.lo || e.x > e.hi) e.dir *= -1;
      if (player.x < e.x + e.w && player.x + player.w > e.x && player.y < e.y + e.h && player.y + player.h > e.y) {
        if (player.vy > 80 && player.y + player.h - e.y < 18) {
          enemies.splice(idx, 1); player.vy = -380; addScore(200); SoundFX.explosion(); burst(e.x + 14, e.y + 14, ACCENT, 14);
        } else {
          lives -= 1; shake = 8; SoundFX.hit(); player.x = 60; player.y = 360; player.vy = 0; syncHud();
          if (lives <= 0) { gameOver = true; showOverlay("Game Over", "Final Score: " + score, "Play Again"); }
        }
      }
    });
    if (Math.hypot(player.x + 14 - portal.x, player.y + 17 - portal.y) < 32) {
      level += 1; addScore(350); SoundFX.victory(); buildLevel(level); syncHud();
    }
  }
  function draw(now) {
    ctx.fillStyle = BG; ctx.fillRect(0, 0, W, H);
    platforms.forEach(p => { ctx.fillStyle = "#263652"; ctx.fillRect(p.x, p.y, p.w, p.h); ctx.fillStyle = ACCENT; ctx.fillRect(p.x, p.y, p.w, 4); });
    coins.forEach(c => { if (!c.got) { ctx.fillStyle = "#facc15"; ctx.beginPath(); ctx.arc(c.x, c.y + Math.sin(now * 5 + c.x) * 4, 9, 0, Math.PI * 2); ctx.fill(); } });
    enemies.forEach(e => { ctx.fillStyle = "#f43f5e"; ctx.fillRect(e.x, e.y, e.w, e.h); });
    ctx.strokeStyle = ACCENT2; ctx.lineWidth = 4; ctx.beginPath(); ctx.arc(portal.x, portal.y, portal.r + Math.sin(now * 6) * 3, 0, Math.PI * 2); ctx.stroke();
    ctx.fillStyle = ACCENT; ctx.fillRect(player.x, player.y, player.w, player.h);
  }
  buildLevel(1);
"""
    elif genre == "shooter":
        core = """
  let ship, bullets, foes, powerups, stars, fireCd = 0, spawnCd = 0;
  function resetGame() {
    score = 0; level = 1; lives = 3; gameOver = false; paused = false; started = true; hideOverlay();
    ship = { x: W / 2, y: H - 64, spread: 0, shield: 0 };
    bullets = []; foes = []; powerups = [];
    stars = Array.from({ length: 70 }, () => ({ x: Math.random() * W, y: Math.random() * H, sp: 30 + Math.random() * 110 }));
    syncHud();
  }
  function spawnWave() {
    const count = 4 + Math.min(6, level);
    for (let i = 0; i < count; i++) {
      foes.push({ x: 80 + i * ((W - 160) / Math.max(1, count - 1)), y: -30 - (i % 2) * 36, hp: 1 + Math.floor(level / 3), sp: 75 + level * 14, phase: i });
    }
  }
  function onKeyPress(k) { if (k === " " && started && !paused && !gameOver && fireCd <= 0) shoot(); }
  function shoot() {
    fireCd = 0.16; SoundFX.laser();
    const angles = ship.spread > 0 ? [-0.22, 0, 0.22] : [0];
    angles.forEach(a => bullets.push({ x: ship.x, y: ship.y - 18, vx: Math.sin(a) * 460, vy: -Math.cos(a) * 520 }));
  }
  function update(dt, now) {
    stars.forEach(s => { s.y += s.sp * dt; if (s.y > H) { s.y = 0; s.x = Math.random() * W; } });
    const dx = (keys["arrowright"] || keys["d"] ? 1 : 0) - (keys["arrowleft"] || keys["a"] ? 1 : 0);
    const dy = (keys["arrowdown"] || keys["s"] ? 1 : 0) - (keys["arrowup"] || keys["w"] ? 1 : 0);
    ship.x = Math.max(24, Math.min(W - 24, ship.x + dx * 340 * dt));
    ship.y = Math.max(80, Math.min(H - 28, ship.y + dy * 300 * dt));
    ship.spread = Math.max(0, ship.spread - dt);
    fireCd = Math.max(0, fireCd - dt);
    if (keys[" "] && fireCd <= 0) shoot();
    spawnCd -= dt;
    if (foes.length === 0 && spawnCd <= 0) { spawnWave(); spawnCd = 1.6; }
    bullets = bullets.filter(b => { b.x += b.vx * dt; b.y += b.vy * dt; return b.y > -20 && b.x > -20 && b.x < W + 20; });
    foes.forEach((f, fi) => {
      f.y += f.sp * dt; f.x += Math.sin(now * 2.5 + f.phase) * 55 * dt;
      bullets.forEach((b, bi) => {
        if (Math.hypot(b.x - f.x, b.y - f.y) < 22) {
          bullets.splice(bi, 1); f.hp -= 1; burst(f.x, f.y, ACCENT, 8);
          if (f.hp <= 0) {
            foes.splice(fi, 1); addScore(120); SoundFX.explosion();
            if (Math.random() < 0.25) powerups.push({ x: f.x, y: f.y });
            if (score >= level * 900) { level += 1; SoundFX.victory(); syncHud(); }
          }
        }
      });
      if (f.y > H + 20 || Math.hypot(f.x - ship.x, f.y - ship.y) < 28) {
        foes.splice(fi, 1); lives -= 1; shake = 9; SoundFX.hit(); syncHud();
        if (lives <= 0) { gameOver = true; showOverlay("Mission Failed", "Final Score: " + score, "Retry"); }
      }
    });
    powerups.forEach((p, pi) => {
      p.y += 120 * dt;
      if (Math.hypot(p.x - ship.x, p.y - ship.y) < 28) {
        powerups.splice(pi, 1); ship.spread = 8; addScore(150); SoundFX.powerup(); burst(p.x, p.y, ACCENT2, 12);
      }
    });
  }
  function draw() {
    ctx.fillStyle = BG; ctx.fillRect(0, 0, W, H);
    ctx.fillStyle = "#94a3b8"; stars.forEach(s => ctx.fillRect(s.x, s.y, 2, 2));
    ctx.fillStyle = "#facc15"; bullets.forEach(b => ctx.fillRect(b.x - 2, b.y - 8, 4, 14));
    foes.forEach(f => { ctx.fillStyle = "#f43f5e"; ctx.beginPath(); ctx.arc(f.x, f.y, 16, 0, Math.PI * 2); ctx.fill(); });
    powerups.forEach(p => { ctx.fillStyle = ACCENT2; ctx.fillRect(p.x - 9, p.y - 9, 18, 18); });
    ctx.fillStyle = ACCENT; ctx.beginPath(); ctx.moveTo(ship.x, ship.y - 22); ctx.lineTo(ship.x + 18, ship.y + 16); ctx.lineTo(ship.x - 18, ship.y + 16); ctx.closePath(); ctx.fill();
  }
  resetGame(); started = false;
"""
    elif genre == "puzzle":
        core = """
  let grid, undoStack = [], hintDir = "";
  function emptyGrid() { return Array.from({ length: 4 }, () => [0, 0, 0, 0]); }
  function cloneGrid(g) { return g.map(r => r.slice()); }
  function addTile(g) {
    const open = [];
    for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) if (g[r][c] === 0) open.push([r, c]);
    if (!open.length) return;
    const [r, c] = open[Math.floor(Math.random() * open.length)];
    g[r][c] = Math.random() < 0.85 ? 2 : 4;
  }
  function slideLine(line) {
    const vals = line.filter(v => v !== 0);
    let gained = 0;
    for (let i = 0; i < vals.length - 1; i++) {
      if (vals[i] === vals[i + 1]) { vals[i] *= 2; gained += vals[i]; vals.splice(i + 1, 1); }
    }
    while (vals.length < 4) vals.push(0);
    return { vals, gained };
  }
  function tryMove(g, dir) {
    let ng = cloneGrid(g), moved = false, gained = 0;
    for (let i = 0; i < 4; i++) {
      let line = [];
      for (let j = 0; j < 4; j++) {
        if (dir === "left") line.push(ng[i][j]);
        else if (dir === "right") line.push(ng[i][3 - j]);
        else if (dir === "up") line.push(ng[j][i]);
        else line.push(ng[3 - j][i]);
      }
      const res = slideLine(line);
      gained += res.gained;
      for (let j = 0; j < 4; j++) {
        const v = res.vals[j];
        if (dir === "left") { if (ng[i][j] !== v) moved = true; ng[i][j] = v; }
        else if (dir === "right") { if (ng[i][3 - j] !== v) moved = true; ng[i][3 - j] = v; }
        else if (dir === "up") { if (ng[j][i] !== v) moved = true; ng[j][i] = v; }
        else { if (ng[3 - j][i] !== v) moved = true; ng[3 - j][i] = v; }
      }
    }
    return { ng, moved, gained };
  }
  function onKeyPress(k) {
    if (!started || paused || gameOver) return;
    if (k === "z" && undoStack.length) { const prev = undoStack.pop(); grid = prev.g; score = prev.s; syncHud(); return; }
    if (k === "h") {
      let best = { dir: "left", gain: -1 };
      ["left", "right", "up", "down"].forEach(d => { const r = tryMove(grid, d); if (r.moved && r.gained > best.gain) best = { dir: d, gain: r.gained }; });
      hintDir = "Hint: " + best.dir.toUpperCase(); return;
    }
    const map = { arrowleft: "left", a: "left", arrowright: "right", d: "right", arrowup: "up", w: "up", arrowdown: "down", s: "down" };
    const dir = map[k];
    if (!dir) return;
    const res = tryMove(grid, dir);
    if (res.moved) {
      undoStack.push({ g: cloneGrid(grid), s: score });
      if (undoStack.length > 20) undoStack.shift();
      grid = res.ng; hintDir = "";
      if (res.gained) { addScore(res.gained); SoundFX.coin(); level = Math.max(level, Math.floor(Math.log2(Math.max(4, ...grid.flat()))) - 1); }
      else SoundFX.jump();
      addTile(grid); syncHud();
      const canMove = ["left", "right", "up", "down"].some(d => tryMove(grid, d).moved);
      if (!canMove) { gameOver = true; showOverlay("No Moves Left", "Final Score: " + score, "Play Again"); }
    }
  }
  function resetGame() {
    score = 0; level = 1; lives = 1; gameOver = false; paused = false; started = true; undoStack = []; hintDir = "";
    grid = emptyGrid(); addTile(grid); addTile(grid); hideOverlay(); syncHud();
  }
  function update() {}
  function draw() {
    ctx.fillStyle = BG; ctx.fillRect(0, 0, W, H);
    const size = 92, gap = 12, ox = (W - (4 * size + 3 * gap)) / 2, oy = 46;
    const cols = { 0: "#1e293b", 2: "#334155", 4: "#0284c7", 8: "#0ea5e9", 16: "#10b981", 32: "#f59e0b", 64: "#f97316", 128: "#ec4899", 256: "#8b5cf6" };
    for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) {
      const v = grid[r][c], x = ox + c * (size + gap), y = oy + r * (size + gap);
      ctx.fillStyle = cols[v] || ACCENT; ctx.fillRect(x, y, size, size);
      if (v) { ctx.fillStyle = "#f8fafc"; ctx.font = "bold 28px system-ui"; ctx.textAlign = "center"; ctx.fillText(String(v), x + size / 2, y + size / 2 + 10); }
    }
    if (hintDir) { ctx.fillStyle = ACCENT2; ctx.font = "bold 16px system-ui"; ctx.textAlign = "center"; ctx.fillText(hintDir + " (Z undo, H hint)", W / 2, H - 18); }
  }
  resetGame(); started = false;
"""
    elif genre == "dungeon":
        core = """
  const COLS = 20, ROWS = 12, TS = 36, OX = 40, OY = 34;
  let map, hero, monsters, chests, stairs;
  function buildFloor(lv) {
    map = Array.from({ length: ROWS }, (_, r) => Array.from({ length: COLS }, (_, c) => (r === 0 || c === 0 || r === ROWS - 1 || c === COLS - 1 ? 1 : 0)));
    for (let i = 0; i < 18; i++) {
      const rr = 2 + Math.floor(Math.random() * (ROWS - 4)), cc = 2 + Math.floor(Math.random() * (COLS - 4));
      if (!(rr === 2 && cc === 2)) map[rr][cc] = 1;
    }
    hero = { c: 2, r: 2, hp: 10 + lv * 2, atk: 2 + Math.floor(lv / 2), potions: 2 };
    stairs = { c: COLS - 3, r: ROWS - 3 }; map[stairs.r][stairs.c] = 0;
    chests = [{ c: 6, r: 3 }, { c: 13, r: 7 }, { c: 4, r: 9 }].filter(p => map[p.r][p.c] === 0);
    monsters = [];
    for (let i = 0; i < 3 + lv; i++) {
      const mc = 5 + ((i * 4) % (COLS - 7)), mr = 2 + ((i * 3) % (ROWS - 4));
      map[mr][mc] = 0; monsters.push({ c: mc, r: mr, hp: 3 + lv });
    }
  }
  function stepMonsters() {
    monsters.forEach(m => {
      const dc = Math.sign(hero.c - m.c), dr = Math.sign(hero.r - m.r);
      if (Math.abs(hero.c - m.c) + Math.abs(hero.r - m.r) === 1) {
        hero.hp -= 1; shake = 6; SoundFX.hit();
        if (hero.hp <= 0) { lives -= 1; if (lives <= 0) { gameOver = true; showOverlay("Fallen in Dungeon", "Score: " + score, "New Run"); } else { hero.hp = 10; } syncHud(); }
        return;
      }
      const nc = m.c + (Math.abs(hero.c - m.c) >= Math.abs(hero.r - m.r) ? dc : 0);
      const nr = m.r + (Math.abs(hero.c - m.c) < Math.abs(hero.r - m.r) ? dr : 0);
      if (map[nr] && map[nr][nc] === 0 && !monsters.some(o => o.c === nc && o.r === nr)) { m.c = nc; m.r = nr; }
    });
  }
  function onKeyPress(k) {
    if (!started || paused || gameOver) return;
    if (k === " " && hero.potions > 0) { hero.potions -= 1; hero.hp += 6; SoundFX.powerup(); return; }
    const d = { arrowleft: [-1,0], a: [-1,0], arrowright: [1,0], d: [1,0], arrowup: [0,-1], w: [0,-1], arrowdown: [0,1], s: [0,1] }[k];
    if (!d) return;
    const nc = hero.c + d[0], nr = hero.r + d[1];
    if (!map[nr] || map[nr][nc] === 1) return;
    const mi = monsters.findIndex(m => m.c === nc && m.r === nr);
    if (mi >= 0) {
      monsters[mi].hp -= hero.atk; SoundFX.laser(); burst(OX + nc * TS + 18, OY + nr * TS + 18, "#f43f5e", 10);
      if (monsters[mi].hp <= 0) { monsters.splice(mi, 1); addScore(150); SoundFX.explosion(); }
    } else {
      hero.c = nc; hero.r = nr;
      const ci = chests.findIndex(ch => ch.c === nc && ch.r === nr);
      if (ci >= 0) { chests.splice(ci, 1); addScore(200); hero.potions += 1; SoundFX.coin(); burst(OX + nc * TS + 18, OY + nr * TS + 18, "#facc15", 10); }
      if (nc === stairs.c && nr === stairs.r) { level += 1; addScore(300); SoundFX.victory(); buildFloor(level); syncHud(); return; }
    }
    stepMonsters();
  }
  function resetGame() { score = 0; level = 1; lives = 3; gameOver = false; paused = false; started = true; hideOverlay(); buildFloor(1); syncHud(); }
  function update() {}
  function draw() {
    ctx.fillStyle = BG; ctx.fillRect(0, 0, W, H);
    for (let r = 0; r < ROWS; r++) for (let c = 0; c < COLS; c++) {
      const dist = Math.hypot(c - hero.c, r - hero.r);
      const x = OX + c * TS, y = OY + r * TS;
      if (dist > 6.5) { ctx.fillStyle = "#05070d"; ctx.fillRect(x, y, TS - 2, TS - 2); continue; }
      ctx.fillStyle = map[r][c] ? "#334155" : "#151f33"; ctx.fillRect(x, y, TS - 2, TS - 2);
    }
    ctx.fillStyle = ACCENT2; ctx.fillRect(OX + stairs.c * TS + 5, OY + stairs.r * TS + 5, TS - 12, TS - 12);
    chests.forEach(ch => { if (Math.hypot(ch.c - hero.c, ch.r - hero.r) <= 6.5) { ctx.fillStyle = "#facc15"; ctx.fillRect(OX + ch.c * TS + 7, OY + ch.r * TS + 7, TS - 16, TS - 16); } });
    monsters.forEach(m => { if (Math.hypot(m.c - hero.c, m.r - hero.r) <= 6.5) { ctx.fillStyle = "#f43f5e"; ctx.beginPath(); ctx.arc(OX + m.c * TS + 17, OY + m.r * TS + 17, 12, 0, Math.PI * 2); ctx.fill(); } });
    ctx.fillStyle = ACCENT; ctx.beginPath(); ctx.arc(OX + hero.c * TS + 17, OY + hero.r * TS + 17, 13, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = "#f8fafc"; ctx.font = "14px system-ui"; ctx.textAlign = "left";
    ctx.fillText("HP: " + hero.hp + "  ATK: " + hero.atk + "  Potions (Space): " + hero.potions, OX, H - 12);
  }
  buildFloor(1);
"""
    elif genre == "racer":
        core = """
  let carX, speed, nitro, roadPos, rivals, timeLeft;
  function resetGame() {
    score = 0; level = 1; lives = 3; gameOver = false; paused = false; started = true; hideOverlay();
    carX = 0; speed = 220; nitro = 100; roadPos = 0; timeLeft = 45;
    rivals = Array.from({ length: 5 }, (_, i) => ({ z: 260 + i * 260, lane: (i % 3 - 1) * 0.55 }));
    syncHud();
  }
  function update(dt) {
    const steer = (keys["arrowright"] || keys["d"] ? 1 : 0) - (keys["arrowleft"] || keys["a"] ? 1 : 0);
    const boost = keys[" "] && nitro > 5;
    const targetSp = boost ? 540 : (keys["arrowup"] || keys["w"] ? 360 : 250);
    speed += (targetSp - speed) * Math.min(1, dt * 4);
    nitro = boost ? Math.max(0, nitro - 38 * dt) : Math.min(100, nitro + 12 * dt);
    const curve = Math.sin(roadPos * 0.0025) * 0.65;
    carX = Math.max(-1.15, Math.min(1.15, carX + (steer * 1.85 - curve * 0.35) * dt));
    roadPos += speed * dt;
    timeLeft -= dt;
    addScore(Math.round(speed * dt * 0.15));
    if (Math.floor(roadPos / 2600) + 1 > level) { level += 1; timeLeft += 18; SoundFX.victory(); syncHud(); }
    rivals.forEach(r => {
      r.z -= (speed - 140) * dt;
      if (r.z < 20) {
        if (Math.abs(r.lane - carX) < 0.34) {
          lives -= 1; shake = 10; speed = 120; SoundFX.explosion(); burst(W / 2, H - 80, "#f43f5e", 16); syncHud();
          if (lives <= 0) { gameOver = true; showOverlay("Crashed!", "Distance Score: " + score, "Race Again"); }
        }
        r.z = 1100 + Math.random() * 400; r.lane = (Math.floor(Math.random() * 3) - 1) * 0.55;
      }
    });
    if (timeLeft <= 0) { gameOver = true; showOverlay("Time Up", "Final Score: " + score, "Race Again"); }
  }
  function draw() {
    ctx.fillStyle = BG; ctx.fillRect(0, 0, W, H);
    const horizon = 185;
    ctx.fillStyle = "#16263d"; ctx.fillRect(0, 0, W, horizon);
    const curve = Math.sin(roadPos * 0.0025) * 140;
    for (let i = 0; i < 42; i++) {
      const t1 = i / 42, t2 = (i + 1) / 42;
      const y1 = horizon + t1 * t1 * (H - horizon), y2 = horizon + t2 * t2 * (H - horizon);
      const w1 = 42 + t1 * 340, w2 = 42 + t2 * 340;
      const cx1 = W / 2 + curve * (1 - t1) * (1 - t1) - carX * t1 * 180;
      const cx2 = W / 2 + curve * (1 - t2) * (1 - t2) - carX * t2 * 180;
      const stripe = Math.floor((roadPos * 0.06 + (1 - t1) * 18)) % 2 === 0;
      ctx.fillStyle = stripe ? "#1e293b" : "#172033";
      ctx.beginPath(); ctx.moveTo(cx1 - w1, y1); ctx.lineTo(cx1 + w1, y1); ctx.lineTo(cx2 + w2, y2); ctx.lineTo(cx2 - w2, y2); ctx.closePath(); ctx.fill();
      ctx.fillStyle = stripe ? ACCENT : "#f8fafc";
      ctx.fillRect(cx1 - w1 - 8, y1, 8, Math.max(2, y2 - y1)); ctx.fillRect(cx1 + w1, y1, 8, Math.max(2, y2 - y1));
    }
    rivals.sort((a, b) => b.z - a.z).forEach(r => {
      const p = Math.max(0.05, Math.min(1, 1 - r.z / 1200));
      const ry = horizon + p * p * (H - horizon);
      const rw = 16 + p * 74, rh = 10 + p * 44;
      const rx = W / 2 + curve * (1 - p) * (1 - p) + (r.lane - carX) * p * 220;
      ctx.fillStyle = "#f43f5e"; ctx.fillRect(rx - rw / 2, ry - rh, rw, rh);
    });
    ctx.fillStyle = ACCENT; ctx.fillRect(W / 2 - 36, H - 72, 72, 42);
    ctx.fillStyle = ACCENT2; ctx.fillRect(24, H - 28, nitro * 1.4, 12);
    ctx.fillStyle = "#f8fafc"; ctx.font = "bold 14px system-ui"; ctx.textAlign = "left";
    ctx.fillText("SPD " + Math.round(speed) + " km/h  |  TIME " + Math.max(0, timeLeft).toFixed(1) + "s  |  NITRO", 24, H - 36);
  }
  resetGame(); started = false;
"""
    else:  # arcade (neon brick-breaker)
        core = """
  let paddle, balls, bricks, capsules;
  function buildBricks(lv) {
    bricks = [];
    for (let r = 0; r < 5; r++) for (let c = 0; c < 10; c++) {
      bricks.push({ x: 48 + c * 71, y: 58 + r * 30, w: 63, h: 20, hp: r === 0 ? 2 : 1, color: r % 2 ? ACCENT : ACCENT2 });
    }
  }
  function resetGame() {
    score = 0; level = 1; lives = 3; gameOver = false; paused = false; started = true; hideOverlay();
    paddle = { x: W / 2 - 58, y: H - 38, w: 116, h: 14 };
    balls = [{ x: W / 2, y: H - 56, vx: 230, vy: -270, r: 8 }];
    capsules = []; buildBricks(1); syncHud();
  }
  canvas.addEventListener("pointermove", e => {
    const rect = canvas.getBoundingClientRect();
    paddle.x = Math.max(0, Math.min(W - paddle.w, ((e.clientX - rect.left) / rect.width) * W - paddle.w / 2));
  });
  function update(dt) {
    const move = (keys["arrowright"] || keys["d"] ? 1 : 0) - (keys["arrowleft"] || keys["a"] ? 1 : 0);
    paddle.x = Math.max(0, Math.min(W - paddle.w, paddle.x + move * 460 * dt));
    balls.forEach((b, bi) => {
      b.x += b.vx * dt; b.y += b.vy * dt;
      if (b.x < b.r || b.x > W - b.r) { b.vx *= -1; b.x = Math.max(b.r, Math.min(W - b.r, b.x)); }
      if (b.y < b.r) { b.vy *= -1; b.y = b.r; }
      if (b.vy > 0 && b.x > paddle.x && b.x < paddle.x + paddle.w && b.y + b.r >= paddle.y && b.y <= paddle.y + 16) {
        const hit = (b.x - (paddle.x + paddle.w / 2)) / (paddle.w / 2);
        b.vx = hit * 340; b.vy = -Math.abs(b.vy); SoundFX.jump();
      }
      bricks.forEach((br, ki) => {
        if (b.x + b.r > br.x && b.x - b.r < br.x + br.w && b.y + b.r > br.y && b.y - b.r < br.y + br.h) {
          b.vy *= -1; br.hp -= 1; burst(b.x, b.y, br.color, 9);
          if (br.hp <= 0) {
            bricks.splice(ki, 1); addScore(100); SoundFX.coin();
            if (Math.random() < 0.2) capsules.push({ x: br.x + br.w / 2, y: br.y });
          } else SoundFX.hit();
        }
      });
      if (b.y > H + 20) balls.splice(bi, 1);
    });
    if (balls.length === 0) {
      lives -= 1; shake = 8; SoundFX.hit(); syncHud();
      if (lives <= 0) { gameOver = true; showOverlay("Game Over", "Final Score: " + score, "Play Again"); }
      else balls.push({ x: paddle.x + paddle.w / 2, y: H - 56, vx: 220, vy: -270, r: 8 });
    }
    capsules.forEach((cp, ci) => {
      cp.y += 150 * dt;
      if (cp.x > paddle.x && cp.x < paddle.x + paddle.w && cp.y > paddle.y && cp.y < paddle.y + 20) {
        capsules.splice(ci, 1); SoundFX.powerup(); addScore(150);
        if (balls.length < 4) balls.push({ x: paddle.x + paddle.w / 2, y: paddle.y - 12, vx: -220, vy: -290, r: 8 });
      }
    });
    if (bricks.length === 0) { level += 1; SoundFX.victory(); buildBricks(level); syncHud(); }
  }
  function draw() {
    ctx.fillStyle = BG; ctx.fillRect(0, 0, W, H);
    bricks.forEach(br => { ctx.fillStyle = br.hp > 1 ? "#facc15" : br.color; ctx.fillRect(br.x, br.y, br.w, br.h); });
    capsules.forEach(cp => { ctx.fillStyle = "#f472b6"; ctx.fillRect(cp.x - 10, cp.y - 6, 20, 12); });
    ctx.fillStyle = ACCENT; ctx.fillRect(paddle.x, paddle.y, paddle.w, paddle.h);
    ctx.fillStyle = "#f8fafc"; balls.forEach(b => { ctx.beginPath(); ctx.arc(b.x, b.y, b.r, 0, Math.PI * 2); ctx.fill(); });
  }
  resetGame(); started = false;
"""

    footer = """
  let lastTs = performance.now();
  function loop(ts) {
    const dt = Math.min(0.05, (ts - lastTs) / 1000);
    lastTs = ts;
    if (started && !paused && !gameOver) { update(dt, ts / 1000); updateParticles(dt); }
    ctx.save();
    if (shake > 0) ctx.translate((Math.random() - 0.5) * shake, (Math.random() - 0.5) * shake);
    draw(ts / 1000);
    drawParticles();
    ctx.restore();
    requestAnimationFrame(loop);
  }
  syncHud();
  showOverlay(document.title, "Press Play to start", "Play");
  requestAnimationFrame(loop);
})();
"""
    return header + core + footer


def _assemble_game_bundle(spec, bundle="single"):
    theme = spec["theme"]
    t = escape(spec["title"])
    controls = escape(spec["controls"])
    css = f""":root {{
  --bg: {theme['bg']}; --surface: {theme['surface']}; --fg: {theme['fg']};
  --muted: {theme['muted']}; --accent: {theme['accent']}; --accent-2: {theme['accent_2']}; --border: {theme['border']};
}}
* {{ box-sizing: border-box; }}
body {{ margin: 0; font-family: system-ui, sans-serif; background: var(--bg); color: var(--fg); display: flex; flex-direction: column; align-items: center; min-height: 100vh; padding: 16px; }}
.hud {{ width: min(820px, 100%); display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 10px 16px; margin-bottom: 12px; }}
.stage {{ position: relative; width: min(820px, 100%); }}
canvas {{ width: 100%; height: auto; display: block; border-radius: 14px; border: 2px solid var(--border); background: var(--bg); }}
.overlay {{ position: absolute; inset: 0; display: flex; flex-direction: column; align-items: center; justify-content: center; background: rgba(6,10,20,0.8); border-radius: 14px; text-align: center; padding: 20px; }}
.btn {{ padding: 9px 16px; border-radius: 9px; border: 1px solid var(--border); background: var(--surface); color: var(--fg); font-weight: 700; cursor: pointer; }}
.btn-primary {{ background: var(--accent); color: #090d16; border-color: transparent; }}
.touch {{ width: min(820px, 100%); display: flex; justify-content: space-between; margin-top: 12px; gap: 10px; flex-wrap: wrap; }}
.pad {{ display: flex; gap: 8px; }}
.hint {{ color: var(--muted); font-size: 0.9rem; margin-top: 10px; text-align: center; }}
"""
    js = _game_engine_js(spec)
    body = f"""<header class="hud" aria-label="Game status">
  <strong>{t}</strong>
  <div>Score: <span id="hud-score">0</span> &bull; Best: <span id="hud-best">0</span> &bull; Lv: <span id="hud-level">1</span> &bull; Lives: <span id="hud-lives">3</span></div>
  <div style="display:flex;gap:8px;">
    <button class="btn" id="mute-btn" type="button">Audio: On</button>
    <button class="btn" id="restart-btn" type="button">Restart</button>
  </div>
</header>
<main class="stage">
  <canvas id="game-canvas" aria-label="{t} game canvas"></canvas>
  <div class="overlay" id="game-overlay">
    <h1 id="ov-title" style="margin:0 0 8px;">{t}</h1>
    <p id="ov-sub" style="color:var(--muted);margin:0 0 18px;">{controls}</p>
    <button class="btn btn-primary" id="start-btn" type="button">Play</button>
  </div>
</main>
<section class="touch" aria-label="Touch controls">
  <div class="pad">
    <button class="btn" data-touch="arrowleft" type="button">Left</button>
    <button class="btn" data-touch="arrowup" type="button">Up</button>
    <button class="btn" data-touch="arrowdown" type="button">Down</button>
    <button class="btn" data-touch="arrowright" type="button">Right</button>
  </div>
  <button class="btn btn-primary" data-touch=" " type="button">Action / Jump / Fire</button>
</section>
<p class="hint">{controls}</p>"""

    if bundle == "multifile":
        sprites_svg = director.generate_svg_graphic(spec["corrected"], kind="sprite", title=spec["title"], width=256, height=256)
        html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{t}</title>
  <link rel="stylesheet" href="style.css">
</head>
<body>
{body}
  <script src="game.js"></script>
</body>
</html>
"""
        return html, {"index.html": html, "style.css": css, "game.js": js, "assets/sprites.svg": sprites_svg}

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{t}</title>
  <style>
{css}
  </style>
</head>
<body>
{body}
  <script>
{js}
  </script>
</body>
</html>
"""
    return html, {"index.html": html}


# Static & Runtime Verification + Auto-Repair ---------------------------------
def check_js_syntax(code):
    """Validate JavaScript syntax offline (delimiter/string balance + safety) plus `node --check` when available."""
    src = str(code or "")
    issues = []
    if has_secret(src):
        issues.append("JavaScript contains a secret or credential pattern.")
    if re.search(r"\beval\s*\(|document\.write\s*\(", src):
        issues.append("Unsafe dynamic execution (eval or document.write) found.")

    # Lightweight offline JS lexer for balanced quotes, comments, and {}()[] delimiters.
    stack = []
    pairs = {"{": "}", "(": ")", "[": "]"}
    closing = {"}": "{", ")": "(", "]": "["}
    i, n = 0, len(src)
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "/":
            i = src.find("\n", i + 2)
            if i == -1:
                break
            continue
        if ch == "/" and nxt == "*":
            end = src.find("*/", i + 2)
            if end == -1:
                issues.append("Unterminated block comment in JavaScript.")
                break
            i = end + 2
            continue
        if ch in ("'", '"', "`"):
            quote = ch
            i += 1
            while i < n:
                if src[i] == "\\":
                    i += 2
                    continue
                if src[i] == quote:
                    break
                i += 1
            if i >= n:
                issues.append(f"Unterminated {quote} string literal in JavaScript.")
                break
            i += 1
            continue
        if ch in pairs:
            stack.append(ch)
        elif ch in closing:
            if not stack or stack[-1] != closing[ch]:
                issues.append(f"Unmatched closing {ch!r} in JavaScript.")
                break
            stack.pop()
        i += 1
    if stack:
        issues.append(f"Unclosed delimiter(s) in JavaScript: {''.join(stack[-4:])}")

    # Optional exact syntax check via `node --check` when Node.js is installed.
    node = shutil.which("node")
    if node and not issues and src.strip():
        try:
            with tempfile.NamedTemporaryFile("w", suffix=".js", encoding="utf-8", delete=False) as tf:
                tf.write(src)
                tmp_path = Path(tf.name)
            try:
                res = subprocess.run([node, "--check", str(tmp_path)], capture_output=True, text=True, timeout=8)
                if res.returncode != 0:
                    err = (res.stderr or res.stdout).strip().splitlines()[:3]
                    issues.append("Node JS syntax error: " + " | ".join(err))
            finally:
                tmp_path.unlink(missing_ok=True)
        except (OSError, subprocess.SubprocessError):
            pass
    return dict(ok=(len(issues) == 0), issues=issues)


class _AuditHTMLParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.stack = []
        self.unbalanced = []
        self.has_viewport = False
        self.has_title = False
        self.has_canvas = False
        self.landmarks = set()
        self.links = []
        self.scripts = []
        self.styles = []
        self._capture = None
        self._buf = []

    def handle_starttag(self, tag, attrs):
        t = tag.lower()
        amap = {k.lower(): (v or "") for k, v in attrs}
        if t == "meta" and amap.get("name", "").lower() == "viewport":
            self.has_viewport = True
        elif t == "title":
            self.has_title = True
        elif t == "canvas":
            self.has_canvas = True
        elif t in ("header", "main", "nav", "footer", "section", "article"):
            self.landmarks.add(t)
        elif t in ("script", "img") and amap.get("src"):
            self.links.append(amap["src"])
        elif t == "link" and amap.get("href"):
            self.links.append(amap["href"])

        if t == "script" and not amap.get("src"):
            self._capture = "script"
            self._buf = []
        elif t == "style":
            self._capture = "style"
            self._buf = []
        if t not in _VOID_HTML_TAGS:
            self.stack.append(t)

    def handle_endtag(self, tag):
        t = tag.lower()
        if t == "script" and self._capture == "script":
            self.scripts.append("".join(self._buf))
            self._capture = None
        elif t == "style" and self._capture == "style":
            self.styles.append("".join(self._buf))
            self._capture = None
        if t in _VOID_HTML_TAGS:
            return
        if self.stack and self.stack[-1] == t:
            self.stack.pop()
        elif t in self.stack:
            while self.stack and self.stack[-1] != t:
                self.unbalanced.append(self.stack.pop())
            if self.stack:
                self.stack.pop()
        else:
            self.unbalanced.append(f"</{t}>")

    def handle_data(self, data):
        if self._capture is not None:
            self._buf.append(data)


def audit_web_project(target_path_or_html, kind="auto"):
    """Audit a single HTML file, raw HTML string, or multi-file web/game folder for quality and safety."""
    base_dir = None
    if isinstance(target_path_or_html, Path) or (
        isinstance(target_path_or_html, str)
        and "<html" not in target_path_or_html.lower()
        and "<!doctype" not in target_path_or_html.lower()
        and Path(target_path_or_html).exists()
    ):
        p = Path(target_path_or_html).expanduser().resolve()
        if p.is_dir():
            base_dir = p
            index_file = p / "index.html"
            if not index_file.is_file():
                return dict(ok=False, score=0.0, checks={}, issues=["Missing index.html in project directory."], stats={})
            html = index_file.read_text(encoding="utf-8", errors="replace")
        else:
            base_dir = p.parent
            html = p.read_text(encoding="utf-8", errors="replace")
    else:
        html = str(target_path_or_html or "")

    parser = _AuditHTMLParser()
    parser.feed(html)
    issues = []
    checks = {}

    has_doctype = "<!doctype html>" in html.lower()
    checks["doctype"] = has_doctype
    if not has_doctype:
        issues.append("Missing <!DOCTYPE html> declaration.")
    checks["viewport"] = parser.has_viewport
    if not parser.has_viewport:
        issues.append("Missing responsive <meta name=\"viewport\"> tag.")
    checks["title"] = parser.has_title
    if not parser.has_title:
        issues.append("Missing <title> element.")
    balanced = not parser.unbalanced and not parser.stack
    checks["balanced_html"] = balanced
    if not balanced:
        issues.append("Unbalanced HTML tags detected.")
    checks["semantic_landmarks"] = bool(parser.landmarks)
    if not parser.landmarks:
        issues.append("No semantic HTML landmarks (<header>, <main>, <section>) found.")

    no_secret = not has_secret(html)
    checks["no_secrets"] = no_secret
    if not no_secret:
        issues.append("HTML contains a secret or credential pattern.")

    # Gather CSS & JS (inline + linked relative files when auditing a directory).
    css_blobs = list(parser.styles)
    js_blobs = list(parser.scripts)
    missing_assets = []
    if base_dir is not None:
        for ref in parser.links:
            if ref.startswith(("http://", "https://", "data:", "blob:", "#")):
                continue
            target = (base_dir / ref).resolve()
            if not target.is_relative_to(base_dir) or not target.is_file():
                missing_assets.append(ref)
            elif target.suffix.lower() == ".css":
                css_blobs.append(target.read_text(encoding="utf-8", errors="replace"))
            elif target.suffix.lower() == ".js":
                js_blobs.append(target.read_text(encoding="utf-8", errors="replace"))
    checks["assets_intact"] = len(missing_assets) == 0
    if missing_assets:
        issues.append("Missing relative assets: " + ", ".join(missing_assets[:5]))

    # WCAG AA contrast verification on CSS custom property tokens (--bg, --fg).
    all_css = "\n".join(css_blobs)
    bg_m = re.search(r"--bg\s*:\s*(#[0-9a-fA-F]{3,6})", all_css)
    fg_m = re.search(r"--fg\s*:\s*(#[0-9a-fA-F]{3,6})", all_css)
    wcag_ok = True
    wcag_val = None
    if bg_m and fg_m:
        wcag_val = contrast_ratio(fg_m.group(1), bg_m.group(1))
        wcag_ok = wcag_val >= 4.5
        if not wcag_ok:
            issues.append(f"Low WCAG contrast ratio ({wcag_val}:1 < 4.5:1) between --fg and --bg.")
    checks["wcag_contrast"] = wcag_ok

    # JS syntax & safety checks across all inline and linked scripts.
    js_ok = True
    for blob in js_blobs:
        res = check_js_syntax(blob)
        if not res["ok"]:
            js_ok = False
            issues.extend(res["issues"])
    checks["js_syntax"] = js_ok

    inferred_kind = str(kind or "auto").lower().strip()
    if inferred_kind == "auto":
        inferred_kind = "game" if parser.has_canvas else "website"
    if inferred_kind == "game":
        all_js = "\n".join(js_blobs)
        checks["game_canvas"] = parser.has_canvas
        checks["game_loop"] = "requestAnimationFrame" in all_js
        checks["game_input"] = ("keydown" in all_js) or ("pointerdown" in all_js)
        if not checks["game_canvas"]:
            issues.append("Game is missing a <canvas> element.")
        if not checks["game_loop"]:
            issues.append("Game is missing a requestAnimationFrame loop.")
        if not checks["game_input"]:
            issues.append("Game is missing keyboard or pointer input listeners.")

    passed = sum(1 for v in checks.values() if v)
    score = round(passed / max(1, len(checks)), 3)
    return dict(
        ok=(len(issues) == 0),
        kind=inferred_kind,
        score=score,
        wcag_contrast=wcag_val,
        checks=checks,
        issues=issues,
        stats=dict(html_chars=len(html), scripts=len(js_blobs), styles=len(css_blobs)),
    )


def repair_web_project(brain, html, audit_report, prompt, kind="website", max_repairs=2, fallback_html=None):
    """Closed-loop LLM repair: feed exact audit diagnostics back to `brain`, falling back to verified HTML if needed."""
    current = str(html or "")
    report = audit_report if audit_report is not None else audit_web_project(current, kind=kind)
    if report["ok"] or brain is None:
        return dict(html=current, audit=report, repaired=False, used_fallback=False)

    for _ in range(max(1, int(max_repairs))):
        msg = (
            f"Fix the following HTML5 {kind} for request: {prompt}\n"
            f"Audit issues to fix:\n- " + "\n- ".join(report["issues"]) + "\n"
            f"Return ONLY the complete fixed <!DOCTYPE html> document.\n\n{current[:12000]}"
        )
        try:
            reply, _, _ = brain.complete(
                [dict(role="system", content="You are an expert web & game engineer. Return only valid HTML."),
                 dict(role="user", content=msg)],
                [], None,
            )
        except Exception:
            break
        m = re.search(r"(<!DOCTYPE html>[\s\S]*</html>)", str(reply or ""), re.I)
        candidate = m.group(1) if m else str(reply or "").strip()
        if candidate:
            cand_audit = audit_web_project(candidate, kind=kind)
            if cand_audit["ok"]:
                return dict(html=candidate, audit=cand_audit, repaired=True, used_fallback=False)
            if cand_audit["score"] > report["score"]:
                current, report = candidate, cand_audit

    if fallback_html:
        fb_audit = audit_web_project(fallback_html, kind=kind)
        return dict(html=fallback_html, audit=fb_audit, repaired=False, used_fallback=True)
    return dict(html=current, audit=report, repaired=False, used_fallback=False)


# Public Builders & Studio Tool Wrapper ---------------------------------------
def create_website(prompt, archetype="auto", bundle="single", out_dir=None, brain=None):
    """Build and audit an interactive single-file or multi-file website / web app."""
    spec = plan_website(prompt, archetype=archetype, brain=brain)
    html, files = _assemble_website_bundle(spec, bundle=bundle)
    audit = audit_web_project(html, kind="website")
    saved_path = None
    if out_dir is not None:
        root = Path(out_dir).expanduser().resolve()
        root.mkdir(parents=True, exist_ok=True)
        slug = f"{_slugify(spec['title'], 'site')}-{uuid.uuid4().hex[:6]}"
        if bundle == "multifile":
            proj = root / slug
            proj.mkdir(parents=True, exist_ok=True)
            for rel, content in files.items():
                dest = (proj / rel).resolve()
                if not dest.is_relative_to(proj):
                    raise ValueError("Invalid relative asset path.")
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(content, encoding="utf-8")
            saved_path = str(proj)
            audit = audit_web_project(proj, kind="website")
        else:
            file = root / f"{slug}.html"
            file.write_text(html, encoding="utf-8")
            saved_path = str(file)
            audit = audit_web_project(file, kind="website")
    return dict(spec=spec, html=html, files=files, path=saved_path, audit=audit)


def create_game(prompt, genre="auto", bundle="single", out_dir=None, brain=None):
    """Build and audit a playable 60 FPS HTML5 Canvas game with WebAudio SFX and touch/keyboard controls."""
    spec = plan_game(prompt, genre=genre, brain=brain)
    html, files = _assemble_game_bundle(spec, bundle=bundle)
    audit = audit_web_project(html, kind="game")
    saved_path = None
    if out_dir is not None:
        root = Path(out_dir).expanduser().resolve()
        root.mkdir(parents=True, exist_ok=True)
        slug = f"{_slugify(spec['title'], 'game')}-{uuid.uuid4().hex[:6]}"
        if bundle == "multifile":
            proj = root / slug
            proj.mkdir(parents=True, exist_ok=True)
            for rel, content in files.items():
                dest = (proj / rel).resolve()
                if not dest.is_relative_to(proj):
                    raise ValueError("Invalid relative asset path.")
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(content, encoding="utf-8")
            saved_path = str(proj)
            audit = audit_web_project(proj, kind="game")
        else:
            file = root / f"{slug}.html"
            file.write_text(html, encoding="utf-8")
            saved_path = str(file)
            audit = audit_web_project(file, kind="game")
    return dict(spec=spec, html=html, files=files, path=saved_path, audit=audit)


class CreatorStudio:
    """Folder-confined interactive Website, Web-App, Game, and SVG asset studio for Vidya agents."""

    def __init__(self, out_dir=None, brain=None):
        self.out = Path(out_dir or "~/.vidya/creations").expanduser().resolve()
        self.out.mkdir(parents=True, exist_ok=True)
        self.brain = brain
        self.last_report = None

    def _confined(self, path):
        p = Path(path).expanduser()
        if p.is_symlink():
            raise ValueError("Symlinks are not permitted in CreatorStudio.")
        resolved = p.resolve() if p.is_absolute() else (self.out / p).resolve()
        if not resolved.is_relative_to(self.out):
            raise ValueError("Target path must stay inside the CreatorStudio folder.")
        if resolved in GUARD_FILES:
            raise ValueError("Guard files cannot be modified by CreatorStudio.")
        return resolved

    def create_website(self, prompt, archetype="auto", bundle="single"):
        res = create_website(prompt, archetype=archetype, bundle=bundle, out_dir=self.out, brain=self.brain)
        self.last_report = dict(kind="website", path=res["path"], spec=res["spec"], audit=res["audit"])
        return json.dumps(dict(
            saved=res["path"], title=res["spec"]["title"], archetype=res["spec"]["archetype"],
            bundle=bundle, fixes=res["spec"]["fixes"], audit=res["audit"],
        ), ensure_ascii=False, indent=2)

    def create_game(self, prompt, genre="auto", bundle="single"):
        res = create_game(prompt, genre=genre, bundle=bundle, out_dir=self.out, brain=self.brain)
        self.last_report = dict(kind="game", path=res["path"], spec=res["spec"], audit=res["audit"])
        return json.dumps(dict(
            saved=res["path"], title=res["spec"]["title"], genre=res["spec"]["genre"],
            controls=res["spec"]["controls"], bundle=bundle, fixes=res["spec"]["fixes"], audit=res["audit"],
        ), ensure_ascii=False, indent=2)

    def audit_web_project(self, path, kind="auto"):
        target = self._confined(path)
        if not target.exists():
            raise ValueError(f"{target} does not exist.")
        return json.dumps(audit_web_project(target, kind=kind), ensure_ascii=False, indent=2)

    def create_svg_asset(self, prompt, kind="auto", title=None, width=800, height=480):
        _screen_creative_prompt(prompt)
        svg = director.generate_svg_graphic(prompt, kind=kind, title=title, width=width, height=height)
        file = self.out / f"asset-{_slugify(prompt, 'graphic')}-{uuid.uuid4().hex[:6]}.svg"
        file.write_text(svg, encoding="utf-8")
        return f"Saved SVG asset to {file}"

    def list_creations(self, limit=40):
        entries = []
        for item in sorted(self.out.iterdir()):
            if item.name.startswith("."):
                continue
            kind = "project_dir" if item.is_dir() else item.suffix.lstrip(".")
            entries.append(f"{item.name} ({kind})")
            if len(entries) >= max(1, min(int(limit), 100)):
                break
        return "\n".join(entries) or "No creations yet."

    def tools(self):
        return [
            Tool("create_website", "Create a responsive, WCAG-verified interactive website or web app (saas, landing, dashboard, ecommerce, portfolio, docs) as a single HTML file or multi-file project.",
                 schema(["prompt"], prompt=("string", "Website or web app description"),
                        archetype=("string", "auto|saas|landing|dashboard|ecommerce|portfolio|docs"),
                        bundle=("string", "single or multifile", {"enum": ["single", "multifile"]})),
                 self.create_website, "write"),
            Tool("create_game", "Create a playable 60 FPS HTML5 Canvas game (platformer, shooter, puzzle, arcade, dungeon, racer) with procedural WebAudio SFX, levels, HUD, and touch/keyboard controls.",
                 schema(["prompt"], prompt=("string", "Game description and theme"),
                        genre=("string", "auto|platformer|shooter|puzzle|arcade|dungeon|racer"),
                        bundle=("string", "single or multifile", {"enum": ["single", "multifile"]})),
                 self.create_game, "write"),
            Tool("audit_web_project", "Audit an HTML file or web/game folder for HTML balance, WCAG contrast, broken assets, secrets, and JavaScript syntax.",
                 schema(["path"], path=("string", "HTML file or project folder inside CreatorStudio"),
                        kind=("string", "auto|website|game")),
                 self.audit_web_project, "read"),
            Tool("create_svg_asset", "Generate a clean, XSS-safe vector SVG chart, flowchart, logo, icon, or game sprite inside CreatorStudio.",
                 schema(["prompt"], prompt=("string", "Graphic description"),
                        kind=("string", "auto|bar|line|pie|donut|flowchart|sprite|logo|illustration"),
                        title=("string", "Optional title"),
                        width=("integer", "Width px"), height=("integer", "Height px")),
                 self.create_svg_asset, "write"),
            Tool("list_creations", "List generated websites, games, and SVG assets in CreatorStudio.",
                 schema(limit=("integer", "Max items to list")),
                 self.list_creations, "read"),
        ]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    w = sub.add_parser("website", help="Generate an interactive website or web app")
    w.add_argument("prompt")
    w.add_argument("--archetype", default="auto")
    w.add_argument("--multifile", action="store_true")
    w.add_argument("--out", type=Path, default=Path("~/.vidya/creations"))

    g = sub.add_parser("game", help="Generate a playable HTML5 Canvas game")
    g.add_argument("prompt")
    g.add_argument("--genre", default="auto")
    g.add_argument("--multifile", action="store_true")
    g.add_argument("--out", type=Path, default=Path("~/.vidya/creations"))

    a = sub.add_parser("audit", help="Audit an HTML file or web/game folder")
    a.add_argument("target", type=Path)
    a.add_argument("--kind", default="auto")

    args = p.parse_args()
    if args.command == "website":
        res = create_website(args.prompt, archetype=args.archetype,
                             bundle="multifile" if args.multifile else "single", out_dir=args.out)
        print(json.dumps(dict(path=res["path"], spec=res["spec"], audit=res["audit"]), indent=2))
    elif args.command == "game":
        res = create_game(args.prompt, genre=args.genre,
                          bundle="multifile" if args.multifile else "single", out_dir=args.out)
        print(json.dumps(dict(path=res["path"], spec=res["spec"], audit=res["audit"]), indent=2))
    else:
        print(json.dumps(audit_web_project(args.target, kind=args.kind), indent=2))


if __name__ == "__main__":
    main()
