"""Authenticated localhost API; shared by the ROS bridge and ground viewer."""
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import secrets

from .core import Conflict


def token_file(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return path.read_text().strip()
    with path.open('x') as f:
        path.chmod(0o600)
        value = secrets.token_hex(32)
        f.write(value+'\n')
    return value


def make_server(mission, token, port):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def reply(self, code, value):
            body = json.dumps(value, allow_nan=False).encode()
            self.send_response(code)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def authorized(self):
            if hmac.compare_digest(self.headers.get('Authorization', ''), 'Bearer '+token):
                return True
            self.reply(401, dict(error='Authentication required'))
            return False

        def do_GET(self):
            if self.authorized():
                if self.path == '/state':
                    self.reply(200, mission.snapshot())
                else:
                    self.reply(404, dict(error='Unknown endpoint'))

        def do_POST(self):
            if not self.authorized():
                return
            if self.path != '/command':
                return self.reply(404, dict(error='Unknown endpoint'))
            try:
                length = int(self.headers.get('Content-Length', 0))
                if not 0 < length <= 65536:
                    raise ValueError('Invalid request size')
                body = json.loads(self.rfile.read(length))
                if not isinstance(body, dict):
                    raise ValueError('Expected a JSON object')
                self.reply(200, mission.command(body))
            except Conflict as e:
                self.reply(409, dict(error=str(e)))
            except (ValueError, TypeError, KeyError) as e:
                self.reply(400, dict(error=str(e)))

    return ThreadingHTTPServer(('127.0.0.1', port), Handler)
