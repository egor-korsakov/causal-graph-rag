"""Launcher for Causal Graph ODE RAG - Wave Dynamics Interactive Visualizer.

Usage:
    python run_visualizer.py [--port 8000] [--host 127.0.0.1]
"""

import argparse
import sys
from pathlib import Path

# Fix Windows console encoding
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def main():
    parser = argparse.ArgumentParser(description="Launch Causal Graph ODE Interactive Web Visualizer")
    parser.add_argument("--host", default="127.0.0.1", help="Host interface (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind (default: 8000)")
    parser.add_argument("--reload", action="store_true", help="Enable live auto-reload for development")
    args = parser.parse_args()

    import uvicorn

    url = f"http://{args.host}:{args.port}"
    print("=" * 80)
    print("  CAUSAL GRAPH ODE RAG: INTERACTIVE WAVE DYNAMICS VISUALIZER")
    print("=" * 80)
    print(f"\n  [OK] Server is ready to serve!")
    print(f"  [->] Open your web browser at: \033[1;36m{url}\033[0m")
    print(f"  [i]  Interactive continuous backward diffusion from symptom to root cause.")
    print(f"  [i]  Full benchmark dataset (16 questions) + Cytoscape graph animation.")
    print("\n  Press CTRL+C to stop the server.\n" + "-" * 80 + "\n")

    uvicorn.run("web.app:app", host=args.host, port=args.port, reload=args.reload)


if __name__ == "__main__":
    main()
