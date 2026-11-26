"""Production-like local server using Waitress (multi-threaded, no debugger).

Usage:  python serve.py
Equivalent CLI:  waitress-serve --listen=127.0.0.1:5050 --call app:create_app
"""
import logging

from waitress import serve

from app import create_app

if __name__ == "__main__":
    app = create_app()
    host, port = app.config["HOST"], app.config["PORT"]
    logging.getLogger(__name__).info("Open http://%s:%s in your browser (Ctrl+C to stop)", host, port)
    serve(app, host=host, port=port, threads=8)
