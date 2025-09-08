"""Main application entry point for AAG"""

import sys
import os
import argparse
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))
sys.path.insert(0, str(Path(__file__).parent / "config"))

from config.settings import settings
from app.frontend import AAGFrontend


def main():
    """Main application entry point"""
    parser = argparse.ArgumentParser(description="AAG - Agentic Augmented Generation")
    parser.add_argument(
        "--host", default=settings.GRADIO_SERVER_NAME, help="Server host"
    )
    parser.add_argument(
        "--port", type=int, default=settings.GRADIO_SERVER_PORT, help="Server port"
    )
    parser.add_argument(
        "--share",
        action="store_true",
        default=settings.GRADIO_SHARE,
        help="Share the app",
    )
    parser.add_argument("--debug", action="store_true", help="Enable debug mode")

    args = parser.parse_args()

    # Update settings from command line
    settings.GRADIO_SERVER_NAME = args.host
    settings.GRADIO_SERVER_PORT = args.port
    settings.GRADIO_SHARE = args.share
    settings.DEBUG = args.debug

    print(f"Starting AAG - Agentic Augmented Generation")
    print(f"Server: {settings.GRADIO_SERVER_NAME}:{settings.GRADIO_SERVER_PORT}")
    print(f"Share: {settings.GRADIO_SHARE}")
    print(f"Debug: {settings.DEBUG}")

    try:
        # Create and launch frontend
        frontend = AAGFrontend()
        frontend.launch(
            server_name=settings.GRADIO_SERVER_NAME,
            server_port=settings.GRADIO_SERVER_PORT,
            share=settings.GRADIO_SHARE,
        )
    except KeyboardInterrupt:
        print("\nShutting down AAG...")
    except Exception as e:
        print(f"Error starting AAG: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
