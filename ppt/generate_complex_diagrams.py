
import os

# Configuration
OUTPUT_DIR = r"f:\file_sum\python\Reinforcement-Learning-in-Finance_Minimal-implementation\ppt\RL_Deep_Dive_2026_ppt169_20260125\svg_output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Modern Tech Style Definitions
GRADIENT_DEFS = """
    <!-- Simple Solid Background -->
    <rect width="100%" height="100%" fill="#020617" />
    <!-- Grid simulated with opacity if needed, but keeping it simple for now -->
"""

# Common Components
def get_header(title, subtitle=""):
    return f"""
    <g transform="translate(60, 60)">
        <text x="0" y="0" font-family="Arial" font-weight="bold" font-size="48" fill="#F8FAFC">{title}</text>
        <text x="5" y="40" font-family="Arial" font-size="24" fill="#94A3B8">{subtitle}</text>
        <line x1="0" y1="60" x2="1160" y2="60" stroke="#38BDF8" stroke-width="2" />
        <rect x="0" y="58" width="200" height="4" fill="#38BDF8" />
    </g>
    """

def create_card(x, y, w, h, title, content_lines, color="#38BDF8"):
    lines_svg = ""
    for i, line in enumerate(content_lines):
        # Indent inner text for cleaner XML
        lines_svg += f'        <text x="{x+20}" y="{y+70+i*35}" font-family="Arial" font-size="18" fill="#CBD5E1">• {line}</text>\n'
    
    return f"""
    <g>
        <rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="#1E293B" stroke="{color}" stroke-width="1" />
        <line x1="{x}" y1="{y+45}" x2="{x+w}" y2="{y+45}" stroke="{color}" stroke-opacity="0.3"/>
        <text x="{x+20}" y="{y+32}" font-family="Arial" font-weight="bold" font-size="22" fill="{color}">{title}</text>
{lines_svg}    </g>
    """

def save_svg(filename, content):
    full_svg = f"""<?xml version="1.0" encoding="UTF-8" standalone="no"?>
    <svg width="1280" height="720" viewBox="0 0 1280 720" xmlns="http://www.w3.org/2000/svg">
    {GRADIENT_DEFS}
    {content}
    </svg>"""
    with open(os.path.join(OUTPUT_DIR, filename), "w", encoding="utf-8") as f:
        f.write(full_svg)
    print(f"Generated {filename}")

# ================= SLIDE GENERATORS =================

def gen_cover():
    content = """
    <g transform="translate(640, 300)" text-anchor="middle">
        <text y="0" font-family="Arial" font-weight="bold" font-size="64" fill="#F8FAFC">DEEP REINFORCEMENT LEARNING</text>
        <text y="80" font-family="Arial" font-weight="bold" font-size="56" fill="#38BDF8">IN QUANTITATIVE FINANCE</text>
        <line x1="-200" y1="120" x2="200" y2="120" stroke="#94A3B8" stroke-width="2"/>
        <text y="160" font-family="monospace" font-size="28" fill="#94A3B8">System Architecture &amp; Algorithmic Design</text>
        <text y="300" font-family="Arial" font-size="20" fill="#64748B">January 2026 • Minimal Implementation Series</text>
    </g>
    """
    save_svg("01_Cover.svg", content)

def gen_env_details():
    content = get_header("The Environment: StockDayEnv", "Gymnasium-compatible Financial Simulation")
    
    # State Space Visualization
    content += """
    <g transform="translate(100, 180)">
        <text x="0" y="-30" font-family="Arial" font-size="24" fill="#F8FAFC" font-weight="bold">State Space (Observation)</text>
        <!-- Tensor Box -->
        <rect x="0" y="0" width="400" height="400" rx="0" fill="#0F172A" stroke="#38BDF8" stroke-width="2"/>
        <text x="200" y="30" text-anchor="middle" font-family="monospace" font-size="20" fill="#38BDF8">Shape: (Seq_Len=10, Feats=78)</text>
        
        <!-- Feature Groups -->
        <g transform="translate(20, 70)">
             <rect x="0" y="0" width="360" height="50" fill="#1E293B" rx="5"/>
             <text x="20" y="32" font-family="monospace" font-size="18" fill="#94A3B8">OHLCV (Open,High,Low,Close,Vol)</text>
             
             <rect x="0" y="60" width="360" height="150" fill="#1E293B" rx="5"/>
             <text x="20" y="92" font-family="monospace" font-size="18" fill="#94A3B8">Tech Indicators (TA-Lib)</text>
             <text x="40" y="120" font-family="monospace" font-size="16" fill="#64748B">• MACD, RSI, KDJ, CCI</text>
             <text x="40" y="145" font-family="monospace" font-size="16" fill="#64748B">• Bollinger Bands (Up/Low)</text>
             <text x="40" y="170" font-family="monospace" font-size="16" fill="#64748B">• PSY (Psychological Line)</text>
             
             <rect x="0" y="220" width="360" height="50" fill="#1E293B" rx="5"/>
             <text x="20" y="252" font-family="monospace" font-size="18" fill="#94A3B8">Account State (Balance, Pos)</text>
        </g>
    </g>
    """
    
    # Action Space
    content += """
    <g transform="translate(600, 180)">
         <text x="0" y="-30" font-family="Arial" font-size="24" fill="#F8FAFC" font-weight="bold">Action Space (Continuous)</text>
         
         <rect x="0" y="0" width="500" height="150" fill="none" stroke="#64748B" stroke-dasharray="5,5"/>
         <line x1="250" y1="20" x2="250" y2="130" stroke="#F8FAFC"/>
         <circle cx="250" cy="75" r="5" fill="#FFF"/>
         
         <text x="20" y="75" font-family="monospace" font-size="20" fill="#F43F5E">-1.0 (Sell 100%)</text>
         <text x="350" y="75" font-family="monospace" font-size="20" fill="#10B981">+1.0 (Buy 100%)</text>
         <text x="260" y="40" font-family="monospace" font-size="16" fill="#94A3B8">0 (Hold)</text>
         
         <!-- Mapping Logic -->
         <g transform="translate(0, 180)">
             <rect x="0" y="0" width="500" height="220" fill="#1E293B" stroke="#818CF8" rx="8"/>
             <text x="20" y="30" font-family="Arial" font-weight="bold" fill="#818CF8">Execution Logic</text>
             <text x="20" y="70" font-family="monospace" font-size="16" fill="#CBD5E1">if action &gt; 0:</text>
             <text x="40" y="95" font-family="monospace" font-size="16" fill="#94A3B8">buy_amount = balance * action</text>
             
             <text x="20" y="130" font-family="monospace" font-size="16" fill="#CBD5E1">elif action &lt; 0:</text>
             <text x="40" y="155" font-family="monospace" font-size="16" fill="#94A3B8">sell_amount = stock_owned * abs(action)</text>
             
             <text x="20" y="190" font-family="monospace" font-size="16" fill="#CBD5E1">Transaction Fee: 0.02%</text>
         </g>
    </g>
    """
    save_svg("02_Environment.svg", content)

def gen_ppo_arch():
    content = get_header("PPO-Clip Architecture", "Proximal Policy Optimization with Finance-Specific Tweaks")
    
    content += """
    <g transform="translate(100, 150)">
        <!-- Diagram Flow -->
        <rect x="50" y="150" width="100" height="200" rx="10" fill="#334155" stroke="#94A3B8"/>
        <text x="100" y="250" text-anchor="middle" fill="#FFF" font-weight="bold">Input State</text>
        
        <!-- Backbone -->
        <path d="M 150 250 L 300 250" stroke="#94A3B8" stroke-width="2" marker-end="url(#arrow)"/>
        <rect x="300" y="100" width="200" height="300" rx="10" fill="#4F46E5" fill-opacity="0.3" stroke="#4F46E5" stroke-width="2"/>
        <text x="400" y="230" text-anchor="middle" fill="#818CF8" font-size="24" font-weight="bold">Backbone</text>
        <text x="400" y="270" text-anchor="middle" fill="#C7D2FE" font-size="18">iTransformer / LSTM</text>
        
        <!-- Heads -->
        <path d="M 500 250 L 600 150" stroke="#F472B6" stroke-width="2"/> 
        <path d="M 500 250 L 600 350" stroke="#38BDF8" stroke-width="2"/>
        
        <!-- Actor Head -->
        <rect x="600" y="80" width="200" height="120" rx="10" fill="#BE185D" fill-opacity="0.2" stroke="#F472B6"/>
        <text x="700" y="130" text-anchor="middle" fill="#F472B6" font-weight="bold" font-size="20">ACTOR Head</text>
        <text x="700" y="160" text-anchor="middle" fill="#FBCFE8" font-family="monospace">μ(s), σ(s)</text>
        
        <!-- Critic Head -->
        <rect x="600" y="300" width="200" height="120" rx="10" fill="#0369A1" fill-opacity="0.2" stroke="#38BDF8"/>
        <text x="700" y="350" text-anchor="middle" fill="#38BDF8" font-weight="bold" font-size="20">CRITIC Head</text>
        <text x="700" y="380" text-anchor="middle" fill="#BAE6FD" font-family="monospace">V(s)</text>
        
        <!-- Features Box -->
        <g transform="translate(850, 100)">
             <text x="0" y="0" font-family="Arial" font-size="22" fill="#F8FAFC" font-weight="bold">Key Enhancements</text>
             <rect x="0" y="20" width="330" height="280" fill="#1E293B" stroke="#64748B"/>
             <text x="20" y="60" fill="#F472B6" font-weight="bold">1. Dual Optimizers</text>
             <text x="20" y="90" fill="#94A3B8" font-size="16">Separate LR for Actor (1e-4) &amp; Critic (3e-4)</text>
             
             <text x="20" y="140" fill="#F472B6" font-weight="bold">2. Normalized Returns</text>
             <text x="20" y="170" fill="#94A3B8" font-size="16">Target V(s) scaled to μ=0, σ=1</text>
             
             <text x="20" y="220" fill="#F472B6" font-weight="bold">3. GAE (Avg Est)</text>
             <text x="20" y="250" fill="#94A3B8" font-size="16">λ=0.95 for bias-variance trade-off</text>
        </g>
    </g>
    """
    save_svg("03_PPO_Arch.svg", content)

def gen_reward_machine():
    content = get_header("Dual-Layer Reward Machine", "Intrinsic Learning Implementation")
    
    content += """
    <g transform="translate(50, 150)">
        <!-- Formula Breakdown -->
        <rect x="0" y="0" width="1180" height="120" fill="#0F172A" stroke="#22D3EE" rx="10"/>
        <text x="590" y="50" text-anchor="middle" font-family="Times New Roman" font-style="italic" font-size="36" fill="#F8FAFC">
            R = w₁R_norm - w₂σ_down + w₃D_ret + w₄T_ry
        </text>
        <line x1="100" y1="70" x2="1080" y2="70" stroke="#334155"/>
        
        <!-- Components -->
        <g transform="translate(40, 150)">
             <!-- R_norm -->
             <g transform="translate(0, 0)">
                 <rect width="260" height="200" fill="#1E293B" stroke="#22D3EE"/>
                 <text x="130" y="40" text-anchor="middle" fill="#22D3EE" font-weight="bold">Absolute Return</text>
                 <text x="130" y="100" text-anchor="middle" fill="#94A3B8" font-size="14">Log-Return with Tanh compression</text>
                 <text x="130" y="150" text-anchor="middle" fill="#FFF" font-family="monospace">20 * tanh(r/20)</text>
             </g>
             
             <!-- Downside Risk -->
             <g transform="translate(280, 0)">
                 <rect width="260" height="200" fill="#1E293B" stroke="#F43F5E"/>
                 <text x="130" y="40" text-anchor="middle" fill="#F43F5E" font-weight="bold">Downside Risk</text>
                 <text x="130" y="100" text-anchor="middle" fill="#94A3B8" font-size="14">Penalize only negative/loss volatility</text>
                 <text x="130" y="150" text-anchor="middle" fill="#FFF" font-family="monospace">√[Σ min(0, r)²]</text>
             </g>
             
             <!-- Diff Return -->
             <g transform="translate(560, 0)">
                 <rect width="260" height="200" fill="#1E293B" stroke="#A78BFA"/>
                 <text x="130" y="40" text-anchor="middle" fill="#A78BFA" font-weight="bold">Alpha (Differential)</text>
                 <text x="130" y="100" text-anchor="middle" fill="#94A3B8" font-size="14">Excess return over Market / Beta</text>
                 <text x="130" y="150" text-anchor="middle" fill="#FFF" font-family="monospace">(Rp - Rm) / β</text>
             </g>

             <!-- Treynor -->
             <g transform="translate(840, 0)">
                 <rect width="260" height="200" fill="#1E293B" stroke="#34D399"/>
                 <text x="130" y="40" text-anchor="middle" fill="#34D399" font-weight="bold">Treynor Ratio</text>
                 <text x="130" y="100" text-anchor="middle" fill="#94A3B8" font-size="14">Risk-adjusted return vs systematic risk</text>
                 <text x="130" y="150" text-anchor="middle" fill="#FFF" font-family="monospace">(Rp - Rf) / β</text>
             </g>
        </g>
    </g>
    """
    save_svg("04_Reward_Machine.svg", content)

def gen_itransformer():
    content = get_header("iTransformer Backbone", "Inverted Transformer for Time-Series")
    
    content += """
    <g transform="translate(100, 150)">
        <!-- Comparison Logic -->
        <g transform="translate(0, 0)">
            <text x="0" y="0" font-family="Arial" font-size="24" fill="#94A3B8" font-weight="bold">Vanilla Transformer</text>
            <rect x="0" y="20" width="400" height="150" fill="#0F172A" stroke="#64748B" rx="5"/>
            <text x="200" y="100" text-anchor="middle" fill="#64748B">Embeds Time Steps (t1, t2...)</text>
        </g>
        
        <g transform="translate(600, 0)">
             <text x="0" y="0" font-family="Arial" font-size="24" fill="#22D3EE" font-weight="bold">iTransformer (Ours)</text>
             <rect x="0" y="20" width="400" height="150" fill="#0F172A" stroke="#22D3EE" stroke-width="2" rx="5" />
             <text x="200" y="100" text-anchor="middle" fill="#22D3EE" font-size="20">Embeds Series / Features (Open, High...)</text>
        </g>
        
        <!-- Architecture Detail -->
        <g transform="translate(100, 250)">
             <!-- Input -->
             <rect x="300" y="0" width="400" height="50" fill="#1E293B"/>
             <text x="500" y="32" text-anchor="middle" fill="#FFF">Multivariate Series [N, T]</text>
             <line x1="500" y1="50" x2="500" y2="100" stroke="#FFF" stroke-width="2" marker-end="url(#arrow)"/>
             
             <!-- Inverted Embedding -->
             <rect x="250" y="100" width="500" height="60" fill="#4F46E5" rx="5"/>
             <text x="500" y="137" text-anchor="middle" fill="#FFF" font-weight="bold">Inverted Embedding Layer</text>
             
             <!-- Attention Blcok -->
             <rect x="250" y="200" width="500" height="120" fill="#4F46E5" fill-opacity="0.5" rx="5"/>
             <text x="500" y="260" text-anchor="middle" fill="#FFF">Self-Attention on Variables</text>
             <text x="500" y="290" text-anchor="middle" fill="#C7D2FE" font-size="14">Correlates Open vs Close vs RSI...</text>
             
             <!-- Output -->
             <line x1="500" y1="320" x2="500" y2="380" stroke="#FFF" stroke-width="2"/>
             <rect x="350" y="380" width="300" height="50" fill="#F43F5E"/>
             <text x="500" y="412" text-anchor="middle" fill="#FFF">Representation Vector</text>
        </g>
    </g>
    """
    save_svg("05_iTransformer.svg", content)

def gen_tech_stack():
    content = get_header("Technology Stack", "Scaleable &amp; Modern Infrastructure")
    content += create_card(50, 150, 350, 220, "Backend Core", [
        "Python 3.9+", "FastAPI (Async Server)", "Uvicorn", "WebSocket (Full Duplex)"
    ], "#FCD34D")
    
    content += create_card(450, 150, 350, 220, "AI &amp; Computation", [
        "PyTorch 2.x", "NumPy / Pandas", "TA-Lib (Indicators)", "Scikit-Learn"
    ], "#F472B6")
    
    content += create_card(850, 150, 350, 220, "Frontend &amp; Vis", [
        "Vue 3 (Composition API)", "Vite", "ECharts 5.0", "TailwindCSS"
    ], "#34D399")
    
    content += create_card(50, 420, 1150, 150, "Data Infrastructure", [
        "AKShare (Open Source Financial Data)",
        "Raw/Processed CSV Pipeline",
        "JSON-based Artifact Storage"
    ], "#60A5FA")
    
    save_svg("06_TechStack.svg", content)

def gen_performance():
    content = get_header("Key Performance Metrics", "Comprehensive Evaluation Framework")
    
    content += """
    <g transform="translate(100, 150)">
        <!-- Sharpe -->
        <g>
            <rect x="0" y="0" width="500" height="120" fill="#1E293B" rx="10"/>
            <text x="20" y="40" fill="#38BDF8" font-size="24" font-weight="bold">Sharpe Ratio</text>
            <text x="20" y="80" fill="#94A3B8" font-family="monospace" font-size="18">SR = (Rp - Rf) / σp</text> 
            <circle cx="450" cy="60" r="30" fill="none" stroke="#38BDF8" stroke-width="4"/>
            <text x="450" y="68" text-anchor="middle" fill="#38BDF8" font-weight="bold">Risk</text>
        </g>
        
        <!-- Win Rate -->
        <g transform="translate(0, 150)">
            <rect x="0" y="0" width="500" height="120" fill="#1E293B" rx="10"/>
            <text x="20" y="40" fill="#10B981" font-size="24" font-weight="bold">Win Rate Analysis</text>
            <text x="20" y="80" fill="#94A3B8" font-size="18">Classification: "Should Buy" vs "Did Buy"</text> 
        </g>
        
        <!-- Calmar -->
        <g transform="translate(550, 0)">
            <rect x="0" y="0" width="500" height="120" fill="#1E293B" rx="10"/>
            <text x="20" y="40" fill="#F43F5E" font-size="24" font-weight="bold">Calmar Ratio</text>
            <text x="20" y="80" fill="#94A3B8" font-family="monospace" font-size="18">CR = AnnualRet / MaxDrawdown</text> 
        </g>
        
        <!-- Visualization -->
        <g transform="translate(550, 150)">
             <rect x="0" y="0" width="500" height="300" fill="#0F172A" stroke="#64748B"/>
             <!-- Decorate chart -->
             <polyline points="0,250 100,200 200,220 300,100 400,150 500,50" fill="none" stroke="#10B981" stroke-width="3"/>
             <text x="250" y="280" text-anchor="middle" fill="#64748B">Visualized Curve in Dashboard</text>
        </g>
    </g>
    """
    save_svg("07_Metrics.svg", content)

def gen_future():
    content = get_header("Future Roadmap", "Extensions &amp; Agentic Capabilities")
    
    content += create_card(100, 200, 300, 300, "LLM Agent Integration", [
        "GPT-4o / Claude 3.5",
        "Market Sentiment Analysis",
        "Natural Language Explanation",
        "Zero-Shot Trading"
    ], "#818CF8")
    
    content += create_card(490, 200, 300, 300, "Multi-Agent System", [
        "Market Maker Agent",
        "Arbitrage Agent",
        "Competititve Self-Play",
        "Ensemble Strategies"
    ], "#34D399")
    
    content += create_card(880, 200, 300, 300, "HFT Real-time", [
        "Tick-level Data Support",
        "Order Book L2 Integration",
        "&lt; 10ms Inference Latency",
        "FPGA Acceleration Support"
    ], "#F43F5E")
    
    save_svg("08_Future.svg", content)

# Execution
gen_cover()
gen_env_details()
gen_ppo_arch()
gen_reward_machine()
gen_itransformer()
gen_tech_stack()
gen_performance()
gen_future()

print("All diagrams generated.")
