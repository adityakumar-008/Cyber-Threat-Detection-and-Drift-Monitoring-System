"""
wsgi.py
-------
Production entry point. The Flask dev server (`python app.py`) is fine
for local demos, but it is single-threaded, auto-reloads on file
changes, and prints a "do not use in production" warning on every
start — not appropriate for anything beyond your own machine.

Run with a real WSGI server instead:

  Windows / macOS / Linux (waitress, pure-Python, already in requirements.txt):
      waitress-serve --host=0.0.0.0 --port=5000 wsgi:app

  Linux/macOS (gunicorn, if you prefer it — install separately):
      gunicorn -w 4 -b 0.0.0.0:5000 wsgi:app
"""
from app import app  # noqa: F401  (gunicorn/waitress import this `app` object)

if __name__ == "__main__":
    # Convenience: `python wsgi.py` runs waitress directly, no separate
    # CLI command to remember.
    from waitress import serve
    print("Production server running at http://0.0.0.0:5000")
    serve(app, host="0.0.0.0", port=5000)
