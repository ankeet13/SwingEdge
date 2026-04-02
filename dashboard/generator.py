"""
SwingEdge — HTML Dashboard Generator
Creates an interactive visual dashboard from scan results.
"""

import json
import os
import sys
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def generate_dashboard(scan_result: dict, output_path: str = "output/dashboard.html"):
    """
    Generate a full interactive HTML dashboard from scan results.
    
    Args:
        scan_result: Output from scan_universe().
        output_path: Where to save the HTML file.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    top_picks = scan_result.get("actionable", scan_result.get("top_picks", []))
    all_results = scan_result.get("all_results", [])
    stats = scan_result.get("scan_stats", {})
    model_stats = scan_result.get("model_stats", {})

    # Prepare data for JS
    picks_json = json.dumps(top_picks, default=str)
    all_json = json.dumps(all_results, default=str)
    stats_json = json.dumps(stats, default=str)
    model_json = json.dumps(model_stats, default=str)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>SwingEdge Dashboard</title>
<style>
  @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@300;400;500;600;700&family=Outfit:wght@300;400;500;600;700;800&display=swap');

  :root {{
    --bg: #06070a;
    --bg-card: #0d0f14;
    --bg-card-hover: #131620;
    --bg-elevated: #181c26;
    --border: #1e2233;
    --border-active: #2d3350;
    --text: #e4e6ed;
    --text-dim: #7a7f96;
    --text-muted: #4a4f63;
    --green: #10b981;
    --green-bg: rgba(16,185,129,0.08);
    --green-border: rgba(16,185,129,0.2);
    --red: #ef4444;
    --red-bg: rgba(239,68,68,0.08);
    --red-border: rgba(239,68,68,0.2);
    --amber: #f59e0b;
    --amber-bg: rgba(245,158,11,0.08);
    --blue: #3b82f6;
    --blue-bg: rgba(59,130,246,0.08);
    --blue-border: rgba(59,130,246,0.2);
    --purple: #8b5cf6;
  }}

  * {{ margin: 0; padding: 0; box-sizing: border-box; }}

  body {{
    background: var(--bg);
    color: var(--text);
    font-family: 'Outfit', sans-serif;
    min-height: 100vh;
    padding: 24px;
  }}

  .container {{ max-width: 1400px; margin: 0 auto; }}

  /* Header */
  .header {{
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    margin-bottom: 32px;
    padding-bottom: 24px;
    border-bottom: 1px solid var(--border);
  }}
  .logo {{
    font-size: 28px;
    font-weight: 800;
    letter-spacing: -0.5px;
  }}
  .logo span {{ color: var(--green); }}
  .header-meta {{
    text-align: right;
    color: var(--text-dim);
    font-size: 13px;
    font-family: 'JetBrains Mono', monospace;
  }}

  /* Stats Bar */
  .stats-bar {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
    gap: 12px;
    margin-bottom: 32px;
  }}
  .stat-card {{
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 16px 20px;
  }}
  .stat-label {{
    font-size: 11px;
    color: var(--text-muted);
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-bottom: 6px;
    font-family: 'JetBrains Mono', monospace;
  }}
  .stat-value {{
    font-size: 24px;
    font-weight: 700;
  }}
  .stat-value.green {{ color: var(--green); }}
  .stat-value.amber {{ color: var(--amber); }}
  .stat-value.blue {{ color: var(--blue); }}

  /* Section Headers */
  .section-header {{
    font-size: 18px;
    font-weight: 700;
    margin-bottom: 16px;
    display: flex;
    align-items: center;
    gap: 8px;
  }}
  .section-header .badge {{
    font-size: 11px;
    background: var(--green-bg);
    color: var(--green);
    padding: 3px 10px;
    border-radius: 20px;
    font-family: 'JetBrains Mono', monospace;
    border: 1px solid var(--green-border);
  }}

  /* Pick Cards */
  .picks-grid {{ display: flex; flex-direction: column; gap: 16px; margin-bottom: 40px; }}

  .pick-card {{
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 14px;
    overflow: hidden;
    transition: border-color 0.2s;
  }}
  .pick-card:hover {{ border-color: var(--border-active); }}

  .pick-card-header {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 20px 24px;
    border-bottom: 1px solid var(--border);
    background: var(--bg-card-hover);
  }}
  .pick-rank {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 12px;
    color: var(--text-muted);
    background: var(--bg-elevated);
    width: 28px; height: 28px;
    display: flex; align-items: center; justify-content: center;
    border-radius: 6px;
    margin-right: 12px;
  }}
  .pick-ticker {{
    font-size: 22px;
    font-weight: 700;
    letter-spacing: -0.3px;
  }}
  .pick-price {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 18px;
    color: var(--text-dim);
  }}
  .pick-verdict {{
    font-size: 12px;
    font-weight: 600;
    padding: 5px 14px;
    border-radius: 20px;
    text-transform: uppercase;
    letter-spacing: 0.5px;
  }}
  .verdict-buy {{ background: var(--green-bg); color: var(--green); border: 1px solid var(--green-border); }}
  .verdict-lean {{ background: var(--amber-bg); color: var(--amber); border: 1px solid rgba(245,158,11,0.2); }}
  .verdict-neutral {{ background: var(--bg-elevated); color: var(--text-dim); border: 1px solid var(--border); }}
  .verdict-sell {{ background: var(--red-bg); color: var(--red); border: 1px solid var(--red-border); }}

  .pick-body {{ padding: 20px 24px; }}

  .pick-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr 1fr;
    gap: 20px;
  }}

  .trade-plan {{
    background: var(--bg-elevated);
    border-radius: 10px;
    padding: 16px;
  }}
  .trade-plan h4 {{
    font-size: 11px;
    color: var(--text-muted);
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-bottom: 12px;
    font-family: 'JetBrains Mono', monospace;
  }}
  .trade-row {{
    display: flex;
    justify-content: space-between;
    padding: 6px 0;
    font-size: 14px;
    border-bottom: 1px solid rgba(255,255,255,0.03);
  }}
  .trade-row:last-child {{ border: none; }}
  .trade-row .label {{ color: var(--text-dim); }}
  .trade-row .value {{ font-family: 'JetBrains Mono', monospace; font-weight: 500; }}
  .trade-row .value.green {{ color: var(--green); }}
  .trade-row .value.red {{ color: var(--red); }}

  /* Signal Bars */
  .signals-section {{ margin-top: 16px; }}
  .signal-row {{
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 5px 0;
    font-size: 13px;
  }}
  .signal-name {{
    width: 180px;
    color: var(--text-dim);
    font-size: 12px;
    font-family: 'JetBrains Mono', monospace;
  }}
  .signal-bar-container {{
    flex: 1;
    height: 6px;
    background: var(--bg-elevated);
    border-radius: 3px;
    position: relative;
    overflow: visible;
  }}
  .signal-bar {{
    height: 100%;
    border-radius: 3px;
    position: absolute;
    transition: width 0.5s ease;
  }}
  .signal-bar.positive {{
    background: var(--green);
    left: 50%;
  }}
  .signal-bar.negative {{
    background: var(--red);
    right: 50%;
  }}
  .signal-val {{
    width: 50px;
    text-align: right;
    font-family: 'JetBrains Mono', monospace;
    font-size: 12px;
  }}

  /* Analysis Detail */
  .analysis-list {{
    margin-top: 16px;
    padding: 16px;
    background: var(--bg-elevated);
    border-radius: 10px;
  }}
  .analysis-item {{
    font-size: 13px;
    color: var(--text-dim);
    padding: 4px 0;
    line-height: 1.5;
  }}
  .analysis-item strong {{
    color: var(--text);
    font-weight: 500;
  }}

  /* All Stocks Table */
  .table-container {{
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 14px;
    overflow: hidden;
    margin-bottom: 40px;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 13px;
  }}
  th {{
    text-align: left;
    padding: 12px 16px;
    font-size: 11px;
    color: var(--text-muted);
    text-transform: uppercase;
    letter-spacing: 1px;
    font-family: 'JetBrains Mono', monospace;
    border-bottom: 1px solid var(--border);
    background: var(--bg-card-hover);
  }}
  td {{
    padding: 10px 16px;
    border-bottom: 1px solid rgba(255,255,255,0.02);
    font-family: 'JetBrains Mono', monospace;
  }}
  tr:hover td {{ background: var(--bg-card-hover); }}

  .score-pill {{
    display: inline-block;
    padding: 2px 10px;
    border-radius: 12px;
    font-size: 12px;
    font-weight: 600;
  }}

  /* Footer */
  .footer {{
    text-align: center;
    padding: 24px;
    color: var(--text-muted);
    font-size: 12px;
    border-top: 1px solid var(--border);
  }}
  .footer a {{ color: var(--blue); text-decoration: none; }}

  /* Responsive */
  @media (max-width: 900px) {{
    .pick-grid {{ grid-template-columns: 1fr; }}
    .stats-bar {{ grid-template-columns: repeat(2, 1fr); }}
  }}
</style>
</head>
<body>

<div class="container">
  <!-- Header -->
  <div class="header">
    <div>
      <div class="logo">Swing<span>Edge</span></div>
      <div style="color: var(--text-dim); font-size: 13px; margin-top: 4px;">
        AI-Powered Swing Trade Scanner
      </div>
    </div>
    <div class="header-meta">
      <div>{timestamp}</div>
      <div style="margin-top: 4px;">Model accuracy: {model_stats.get('cv_mean', 0):.1%} · {stats.get('total_scanned', 0)} stocks scanned</div>
    </div>
  </div>

  <!-- Stats Bar -->
  <div class="stats-bar">
    <div class="stat-card">
      <div class="stat-label">Stocks Scanned</div>
      <div class="stat-value blue">{stats.get('successful', 0)}</div>
    </div>
    <div class="stat-card">
      <div class="stat-label">Actionable Setups</div>
      <div class="stat-value green">{stats.get('actionable_count', 0)}</div>
    </div>
    <div class="stat-card">
      <div class="stat-label">Model Accuracy</div>
      <div class="stat-value amber">{model_stats.get('cv_mean', 0):.1%}</div>
    </div>
    <div class="stat-card">
      <div class="stat-label">Scan Time</div>
      <div class="stat-value">{stats.get('elapsed_seconds', 0)}s</div>
    </div>
    <div class="stat-card">
      <div class="stat-label">Base Win Rate</div>
      <div class="stat-value">{model_stats.get('base_win_rate', 0):.1%}</div>
    </div>
  </div>

  <!-- Top Picks -->
  <div class="section-header">
    Top Setups <span class="badge">{len(top_picks)} found</span>
  </div>
  <div class="picks-grid" id="picksGrid"></div>

  <!-- All Results Table -->
  <div class="section-header" style="margin-top: 40px;">All Scanned Stocks</div>
  <div class="table-container">
    <table>
      <thead>
        <tr>
          <th>Ticker</th>
          <th>Price</th>
          <th>Trend</th>
          <th>Confluence</th>
          <th>ML Prob</th>
          <th>Combined</th>
          <th>Verdict</th>
          <th>Bull / Bear</th>
        </tr>
      </thead>
      <tbody id="allTable"></tbody>
    </table>
  </div>

  <!-- Disclaimer -->
  <div class="footer">
    SwingEdge is a technical analysis tool for educational purposes only.
    It does not constitute financial advice. All trading involves risk.
    Past performance does not guarantee future results. Always do your own research.
  </div>
</div>

<script>
const picks = {picks_json};
const allResults = {all_json};

// Render top picks
const picksGrid = document.getElementById('picksGrid');
picks.forEach((pick, idx) => {{
  const verdictClass = pick.verdict.includes('BUY') ? 'verdict-buy' :
                        pick.verdict.includes('LEAN_BULLISH') ? 'verdict-lean' :
                        pick.verdict.includes('SELL') ? 'verdict-sell' : 'verdict-neutral';

  const targetsHTML = (pick.targets || []).map(t =>
    `<div class="trade-row">
      <span class="label">Target ${{t.tier}}</span>
      <span class="value green">$${{t.price}} (+${{t.upside_pct}}%)</span>
    </div>`
  ).join('');

  const signalsHTML = Object.entries(pick.raw_signals || {{}}).map(([name, val]) => {{
    const pct = Math.abs(val) * 50;
    const cls = val >= 0 ? 'positive' : 'negative';
    const color = val >= 0 ? 'var(--green)' : 'var(--red)';
    return `<div class="signal-row">
      <span class="signal-name">${{name.replace(/_/g, ' ')}}</span>
      <div class="signal-bar-container">
        <div class="signal-bar ${{cls}}" style="width: ${{pct}}%;"></div>
      </div>
      <span class="signal-val" style="color: ${{color}}">${{val > 0 ? '+' : ''}}${{val.toFixed(2)}}</span>
    </div>`;
  }}).join('');

  const detailsHTML = (pick.details || []).map(d => {{
    const parts = d.match(/\\[(.+?)\\] (.+)/);
    if (parts) return `<div class="analysis-item"><strong>${{parts[1]}}:</strong> ${{parts[2]}}</div>`;
    return `<div class="analysis-item">${{d}}</div>`;
  }}).join('');

  const sizing = pick.position_sizing || {{}};

  picksGrid.innerHTML += `
    <div class="pick-card">
      <div class="pick-card-header">
        <div style="display:flex;align-items:center;">
          <span class="pick-rank">${{idx + 1}}</span>
          <span class="pick-ticker">${{pick.ticker}}</span>
          <span class="pick-price" style="margin-left:12px;">$${{pick.price}}</span>
        </div>
        <div style="display:flex;align-items:center;gap:12px;">
          <span style="font-family:'JetBrains Mono';font-size:14px;color:${{pick.combined_score >= 40 ? 'var(--green)' : pick.combined_score >= 10 ? 'var(--amber)' : 'var(--red)'}}">${{pick.combined_score.toFixed(1)}}</span>
          <span class="pick-verdict ${{verdictClass}}">${{pick.verdict.replace(/_/g, ' ')}}</span>
        </div>
      </div>
      <div class="pick-body">
        <div class="pick-grid">
          <div class="trade-plan">
            <h4>Trade Plan</h4>
            <div class="trade-row"><span class="label">Entry</span><span class="value">$${{pick.entry}}</span></div>
            <div class="trade-row"><span class="label">Stop Loss</span><span class="value red">$${{pick.stop_loss}} (${{pick.risk_pct}}%)</span></div>
            ${{targetsHTML}}
          </div>
          <div class="trade-plan">
            <h4>Position Sizing</h4>
            <div class="trade-row"><span class="label">Shares</span><span class="value">${{sizing.shares || 0}}</span></div>
            <div class="trade-row"><span class="label">Position</span><span class="value">$${{(sizing.position_value || 0).toLocaleString()}}</span></div>
            <div class="trade-row"><span class="label">Risk</span><span class="value red">$${{sizing.dollar_risk || 0}}</span></div>
            <div class="trade-row"><span class="label">% of Account</span><span class="value">${{sizing.pct_of_account || 0}}%</span></div>
          </div>
          <div class="trade-plan">
            <h4>Signals (${{pick.bullish_signals}} bull / ${{pick.bearish_signals}} bear)</h4>
            ${{signalsHTML}}
          </div>
        </div>
        <div class="analysis-list">
          ${{detailsHTML}}
        </div>
      </div>
    </div>
  `;
}});

// Render all results table
const tbody = document.getElementById('allTable');
allResults.sort((a, b) => b.combined_score - a.combined_score);
allResults.forEach(r => {{
  const scoreColor = r.combined_score >= 40 ? 'var(--green)' :
                      r.combined_score >= 10 ? 'var(--amber)' :
                      r.combined_score >= -10 ? 'var(--text-dim)' : 'var(--red)';
  const scoreBg = r.combined_score >= 40 ? 'var(--green-bg)' :
                   r.combined_score >= 10 ? 'var(--amber-bg)' :
                   r.combined_score >= -10 ? 'var(--bg-elevated)' : 'var(--red-bg)';
  const verdictColor = r.verdict.includes('BUY') ? 'var(--green)' :
                        r.verdict.includes('BULLISH') ? 'var(--amber)' :
                        r.verdict.includes('SELL') ? 'var(--red)' : 'var(--text-dim)';
  const trendColor = r.trend.includes('UP') ? 'var(--green)' :
                      r.trend.includes('DOWN') ? 'var(--red)' : 'var(--text-dim)';

  tbody.innerHTML += `<tr>
    <td style="font-weight:600;color:var(--text)">${{r.ticker}}</td>
    <td>$${{r.price}}</td>
    <td style="color:${{trendColor}}">${{r.trend}}</td>
    <td>${{r.confluence_score.toFixed(1)}}</td>
    <td>${{(r.ml_probability * 100).toFixed(0)}}%</td>
    <td><span class="score-pill" style="background:${{scoreBg}};color:${{scoreColor}}">${{r.combined_score.toFixed(1)}}</span></td>
    <td style="color:${{verdictColor}}">${{r.verdict.replace(/_/g, ' ')}}</td>
    <td>${{r.bullish_signals}} / ${{r.bearish_signals}}</td>
  </tr>`;
}});
</script>

</body>
</html>"""

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)

    print(f"\n  Dashboard saved to {output_path}")
    print(f"  Open in browser: file://{os.path.abspath(output_path)}")
    return output_path


# ──────────────────────────────────────────────
# Quick test
# ──────────────────────────────────────────────
if __name__ == "__main__":
    from scanner.screener import scan_universe
    import config.tickers as ticker_config

    print("=" * 60)
    print("  SwingEdge — Dashboard Generator Test")
    print("=" * 60)

    # Quick scan
    ticker_config.CUSTOM = [
        "AAPL", "NVDA", "MSFT", "BHP.AX", "CBA.AX",
        "GOOGL", "AMZN", "JPM", "XOM", "TSLA",
    ]

    result = scan_universe(
        markets=["custom"],
        top_n=5,
        use_ml=True,
        train_tickers=["AAPL", "MSFT", "GOOGL", "AMZN", "JPM"],
    )

    path = generate_dashboard(result)
    print(f"\n  Done! Open {path} in your browser.")