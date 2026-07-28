import streamlit as st

def apply_styles():
    st.markdown("""
    <style>
        /* Dark theme globally */
        .stApp {
            background-color: #0b0b14;
            color: #e2e2e9;
            font-family: 'Outfit', 'Inter', sans-serif;
        }
        
        /* Header styling */
        .main-title {
            font-size: 2.8rem;
            font-weight: 800;
            background: linear-gradient(135deg, #00d2d3, #2ecc71);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 0.2rem;
            text-align: left;
        }
        
        .subtitle {
            font-size: 1.1rem;
            color: #8c8c9e;
            margin-bottom: 2rem;
        }

        /* Metric Cards Glassmorphism styling */
        .metric-container {
            display: flex;
            gap: 1rem;
            margin-bottom: 2rem;
        }
        
        .metric-card {
            background: rgba(17, 17, 34, 0.75);
            border: 1px solid rgba(44, 44, 66, 0.8);
            border-radius: 12px;
            padding: 1.5rem;
            flex: 1;
            text-align: center;
            transition: transform 0.3s ease, border-color 0.3s ease;
            box-shadow: 0 4px 20px rgba(0, 0, 0, 0.2);
        }
        
        .metric-card:hover {
            transform: translateY(-5px);
            border-color: rgba(46, 213, 115, 0.4);
        }
        
        .metric-label {
            font-size: 0.9rem;
            color: #8c8c9e;
            text-transform: uppercase;
            font-weight: 600;
            margin-bottom: 0.5rem;
            letter-spacing: 0.05em;
        }
        
        .metric-value {
            font-size: 2.2rem;
            font-weight: 700;
        }
        
        .metric-desc {
            font-size: 0.8rem;
            color: #5c5c7e;
            margin-top: 0.4rem;
        }

        /* Style Sidebar */
        .css-1d391kg {
            background-color: #111122 !important;
            border-right: 1px solid #2c2c42 !important;
        }
        
        /* Log messages list styling */
        .log-box {
            background: #111122;
            border: 1px solid #2c2c42;
            border-radius: 8px;
            padding: 1rem;
            max-height: 380px;
            overflow-y: auto;
            font-family: 'Courier New', Courier, monospace;
            font-size: 0.85rem;
            color: #2ecc71;
        }
        
        .log-entry {
            margin-bottom: 0.4rem;
            border-bottom: 1px solid #1a1a2e;
            padding-bottom: 0.3rem;
        }
        
        .log-time { color: #8c8c9e; }
        .log-spe { color: #2ecc71; font-weight: bold; }
        .log-warn { color: #ff4757; font-weight: bold; }
        .log-info { color: #1e90ff; }
    </style>
    """, unsafe_allow_html=True)
