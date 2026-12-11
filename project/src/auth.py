"""
auth.py
-------
Minimal session-based authentication for the dashboard. This is a
demo-grade login (single shared admin account), not a multi-user
identity system — good enough to stop the dashboard being wide open,
while staying simple enough to read and explain in a viva.

Credentials are read from environment variables so they are not
hardcoded in source control:
    DASHBOARD_USER     (default: "admin")
    DASHBOARD_PASSWORD (default: "admin123")

Usage in app.py:
    from auth import auth_bp, login_required
    app.register_blueprint(auth_bp)
    app.secret_key = ...

    @app.route("/some-protected-page")
    @login_required
    def page(): ...
"""
import os
from functools import wraps

from flask import Blueprint, request, redirect, url_for, session, render_template_string

DASHBOARD_USER = os.environ.get("DASHBOARD_USER", "admin")
DASHBOARD_PASSWORD = os.environ.get("DASHBOARD_PASSWORD", "admin123")

auth_bp = Blueprint("auth", __name__)

LOGIN_PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Sign in — Threat Detection Dashboard</title>
<style>
  :root{--bg:#0A0E17;--panel:#121729;--line:#232A42;--text:#E7EAF3;--muted:#8992AC;--blue:#3B82F6;--red:#EF4444;}
  *{box-sizing:border-box;}
  body{margin:0;min-height:100vh;display:flex;align-items:center;justify-content:center;
       background:var(--bg);color:var(--text);
       font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Arial,sans-serif;}
  .card{width:320px;background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:28px;}
  .logo{display:flex;align-items:center;gap:10px;margin-bottom:18px;}
  .mark{width:34px;height:34px;border-radius:9px;background:linear-gradient(145deg,#3B82F6,#2563EB);
        display:flex;align-items:center;justify-content:center;font-size:16px;}
  h1{font-size:15px;margin:0;font-weight:700;}
  p.sub{color:var(--muted);font-size:12.5px;margin:2px 0 20px;}
  label{display:block;font-size:12px;color:var(--muted);margin-bottom:5px;}
  input{width:100%;padding:9px 11px;margin-bottom:14px;border-radius:7px;border:1px solid var(--line);
        background:#0D1220;color:var(--text);font-size:13.5px;}
  button{width:100%;padding:10px;border:0;border-radius:7px;background:var(--blue);color:#fff;
         font-weight:600;font-size:13.5px;cursor:pointer;}
  .err{color:var(--red);font-size:12.5px;margin:-8px 0 14px;}
</style>
</head>
<body>
  <form class="card" method="post">
    <div class="logo"><div class="mark">🛡️</div><div>
      <h1>Cyber Threat Detection</h1><p class="sub" style="margin:0;">Sign in to continue</p>
    </div></div>
    {% if error %}<div class="err">{{ error }}</div>{% endif %}
    <label>Username</label>
    <input type="text" name="username" autofocus required>
    <label>Password</label>
    <input type="password" name="password" required>
    <button type="submit">Sign in</button>
  </form>
</body>
</html>
"""


def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if not session.get("logged_in"):
            return redirect(url_for("auth.login", next=request.path))
        return view(*args, **kwargs)
    return wrapped


@auth_bp.route("/login", methods=["GET", "POST"])
def login():
    error = None
    if request.method == "POST":
        username = request.form.get("username", "")
        password = request.form.get("password", "")
        if username == DASHBOARD_USER and password == DASHBOARD_PASSWORD:
            session["logged_in"] = True
            session["user"] = username
            next_url = request.args.get("next") or url_for("dashboard")
            return redirect(next_url)
        error = "Invalid username or password."
    return render_template_string(LOGIN_PAGE, error=error)


@auth_bp.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("auth.login"))
