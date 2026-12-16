"""Local, read-only training dashboard and terminal monitor. No cloud deployment."""
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
import training_status as status

FOLLOW=status.ROOT/'provenance/training_dashboard_follow.json'


def followed():
    saved=status.load(FOLLOW).get('run')
    return Path(saved) if saved and Path(saved).is_dir() else status.latest()


def handler(run=None):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            host=self.headers.get('Host','').split(':')[0]
            if host not in ('localhost','127.0.0.1'):
                self.send_error(403);return
            if self.path=='/api/status':
                data=status.snapshot(run or followed(),include_gpu=True)
                body=json.dumps(data,allow_nan=False).encode();mime='application/json'
            elif self.path=='/':
                body=Path(__file__).with_suffix('.html').read_bytes();mime='text/html; charset=utf-8'
            elif self.path=='/favicon.ico':
                self.send_response(204);self.end_headers();return
            else:self.send_error(404);return
            self.send_response(200);self.send_header('Content-Type',mime);self.send_header('Cache-Control','no-store')
            self.send_header('X-Content-Type-Options','nosniff');self.send_header('Content-Length',str(len(body)))
            self.end_headers();self.wfile.write(body)
        def log_message(self,*args):pass
    return Handler


def health(port):
    try:
        with urllib.request.urlopen(f'http://127.0.0.1:{port}/api/status',timeout=2) as r:
            return json.load(r).get('app')=='fig4-training'
    except (OSError,ValueError):return False


def start_background(port=8764,run=None):
    if run:status.write(FOLLOW,dict(updated_at=status.utc(),run=str(Path(run).resolve())))
    url=f'http://127.0.0.1:{port}/'
    if health(port):return url
    log=status.ROOT/'logs/training_dashboard.log';log.parent.mkdir(parents=True,exist_ok=True)
    with log.open('a') as out:
        child=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'--serve','--port',str(port)],
            stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
    for _ in range(30):
        if health(port):
            status.write(status.ROOT/'provenance/training_dashboard_server.json',dict(pid=child.pid,url=url,started_at=status.utc(),bind='127.0.0.1',read_only=True))
            return url
        if child.poll() is not None:raise RuntimeError('Dashboard did not start; see '+str(log))
        time.sleep(.1)
    raise RuntimeError('Dashboard startup timed out; see '+str(log))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,help='Monitor one experiment; default follows the latest launched run')
    p.add_argument('--serve',action='store_true',help='Run the local web server in this terminal')
    p.add_argument('--open',action='store_true',help='Start the background dashboard and open it in the browser')
    p.add_argument('--watch',action='store_true',help='Refresh the terminal display without affecting training')
    p.add_argument('--port',type=int,default=8764);p.add_argument('--interval',type=float,default=5)
    a=p.parse_args()
    if a.interval<1:p.error('--interval must be at least one second')
    if not 1024<=a.port<=65535:p.error('--port must be between 1024 and 65535')
    if a.open:
        url=start_background(a.port,a.output);print(url,flush=True)
        subprocess.Popen(['xdg-open',url],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True)
        return
    if a.serve:
        server=ThreadingHTTPServer(('127.0.0.1',a.port),handler(a.output))
        print(f'Figure 4 training dashboard: http://127.0.0.1:{a.port}/ (read-only)',flush=True)
        try:server.serve_forever()
        except KeyboardInterrupt:pass
        finally:server.server_close()
        return
    from training_console import heartbeat
    try:
        while True:
            data=status.snapshot(a.output or followed(),include_gpu=True)
            if a.watch and sys.stdout.isatty():print('\033[2J\033[H',end='')
            print('FIGURE 4 · TRAINING MONITOR\n'+data.get('run','No run'),flush=True);heartbeat(data)
            print('State: '+data['state']+' | '+data.get('eta',{}).get('basis',''),flush=True)
            for fit in data.get('fits',[]):
                label='DONE' if fit['complete'] else 'RUN ' if fit['running'] else 'WAIT'
                print(f"  {label}  {fit['name']:<48} epochs {fit['epochs']:>3}/{fit['target_epochs'] or '—'}",flush=True)
            if not a.watch:break
            time.sleep(a.interval)
    except KeyboardInterrupt:print('Monitor closed; training was not stopped.',flush=True)

if __name__=='__main__':main()
