"""Segmented HTTPS transfers inside the existing verified, byte-limited queue.

Only publisher-checksummed payloads use aria2. Other sources keep the bounded
range transport. A .aria2 control file is NEVER treated as a contiguous prefix.
"""
import hashlib
import json
import os
import re
import selectors
import shutil
import signal
import subprocess
import time
from pathlib import Path
from resumable_transfer import (ResumableTransfer, RetryableTransferError,
                                SourceUnavailable, SourceChanged, CorruptPayload,
                                partial_bytes, state_path, control_path, clear_segment_state)

# With --human-readable=false aria2 prints integer byte counts (with optional B).
PROGRESS = re.compile(r'\[#[0-9a-f]+\s+(\d+)B?/(\d+)B?\(')


def aria2_command(executable, url, part, connections=4, timeout=60, retries=5,
                  parent_pid=None, expected_md5=None):
    if expected_md5 and not re.fullmatch(r"[0-9a-f]{32}", expected_md5):
        raise ValueError("Invalid publisher MD5")
    return [str(executable), '--no-conf=true', '--no-netrc=true',
            '--continue=true', '--always-resume=true', '--allow-overwrite=false',
            '--user-agent=MethylomeResearchCollection/1.0', '--header=Accept-Encoding: identity',
            '--auto-file-renaming=false', '--file-allocation=none',
            '--check-certificate=true', '--check-integrity='+('true' if expected_md5 else 'false'),
            '--auto-save-interval=2', '--summary-interval=5',
            '--show-console-readout=true', '--human-readable=false',
            '--truncate-console-readout=false', '--enable-color=false',
            '--console-log-level=warn', '--download-result=full',
            '--max-concurrent-downloads=1', f'--split={connections}',
            f'--max-connection-per-server={connections}', '--min-split-size=1M',
            '--max-download-limit=0', f'--connect-timeout={min(timeout,30)}',
            f'--timeout={timeout}', f'--max-tries={retries}', '--retry-wait=5',
            '--lowest-speed-limit=0', f'--stop-with-process={parent_pid or os.getpid()}',
            '--dir='+str(part.parent), '--out='+part.name] + ([f'--checksum=md5={expected_md5}'] if expected_md5 else []) + [url]


def inspect_aria2(executable='aria2c'):
    path=shutil.which(executable)
    if not path:
        return dict(available=False, executable=None, error='aria2c not installed')
    try:
        result=subprocess.run([path,'--version'],capture_output=True,text=True,timeout=10)
        return dict(available=result.returncode==0, executable=path,
                    version=result.stdout.splitlines()[0] if result.stdout else '',
                    error=result.stderr.strip()[:1000], returncode=result.returncode)
    except (OSError,subprocess.SubprocessError) as exc:
        return dict(available=False, executable=path, error=str(exc))


class Aria2Transfer(ResumableTransfer):
    def __init__(self, core, policy, manifest, executable='aria2c', connections=4, **kw):
        super().__init__(core,policy,**kw)
        if not 1<=connections<=16:
            raise ValueError('aria2 connections must be between 1 and 16 per file')
        self.executable,self.connections=executable,connections
        self.entries={f['url']:f for f in manifest['files']}
        self.logdir=Path(core.BASE)/'logs'/'aria2';self.logdir.mkdir(parents=True,exist_ok=True)

    def save_state(self, row, part, completed, phase, **extra):
        value=dict(engine='aria2c',url=row['url'],expected_bytes=row['expected_bytes'],
                   completed_bytes=max(0,min(completed,row['expected_bytes'])),
                   phase=phase,updated_at=self.c.now(),**extra)
        path=state_path(part);tmp=Path(str(path)+'.tmp')
        tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)

    def fetch(self, row, part, size):
        # A successful public GET may select the bounded transport after an aria2 failure.
        with self.c.connect() as db:
            exists=db.execute("SELECT 1 FROM sqlite_master WHERE name='transfer_overrides'").fetchone()
            override=db.execute('SELECT engine FROM transfer_overrides WHERE url=?',(row['url'],)).fetchone() if exists else None
        if override and override[0]=='range':
            if (not part.exists() or part.stat().st_size==0) and partial_bytes(row)==0:
                clear_segment_state(part)
                return super().fetch(row,part,size)
            if not control_path(part).exists() and not state_path(part).exists():
                return super().fetch(row,part,size)
            # Useful segmented bytes keep their original transport and segment map.
        # Whole-file publisher identity is required for segmented transport.
        if not self.entries[row['url']].get('publisher_md5'):
            return super().fetch(row,part,size)
        self._stopping()
        control,marker=control_path(part),state_path(part)
        start=partial_bytes(row)
        saved=json.loads(marker.read_text()) if marker.exists() else None
        if saved and (saved.get('url')!=row['url'] or saved.get('expected_bytes')!=size):
            raise SourceChanged('aria2 state disagrees with the frozen source manifest')
        if saved and not control.exists() and part.exists():
            if saved.get('phase')=='transferred':
                # A previous stop during the whole-file verifier; never redownload.
                return size
            if saved.get('phase')!='prepared':
                raise SourceChanged('Segmented partial has lost its .aria2 control file; retained for review')
        if part.exists() and part.stat().st_size>size:
            raise CorruptPayload('Partial exceeds manifest byte size')
        if not control.exists() and not saved and start==size:
            return size  # Old contiguous download stopped during verification.
        if shutil.disk_usage(self.c.RAW).free<self.policy.reserve_free_bytes+size:
            raise OSError('Insufficient working-space reserve for segmented transfer')
        if not saved:
            self.save_state(row,part,start,'prepared')
        logpath=self.logdir/(hashlib.sha256(row['url'].encode()).hexdigest()+'.log')
        cmd=aria2_command(self.executable,row['url'],part,self.connections,self.timeout,
                          min(self.chunk_retries,5), expected_md5=self.entries[row['url']]['publisher_md5'])
        self.event(row['url'],'aria2_resume' if start or control.exists() else 'aria2_start',start,
                   error=f'{self.connections} connections; log={logpath}')
        before=part.stat() if part.exists() else None
        original_identity=(before.st_size,before.st_mtime_ns) if before else None
        last=start;buffer='';stopping=False;stop_at=None
        with logpath.open('ab',buffering=0) as log:
            log.write(('\n'+self.c.now()+' '+json.dumps(cmd)+'\n').encode())
            try:
                child=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                       start_new_session=True)
            except OSError:
                # Failed before spawning: old contiguous bytes remain contiguous.
                if not saved and not control.exists():marker.unlink(missing_ok=True)
                raise
            selector=selectors.DefaultSelector()
            selector.register(child.stdout,selectors.EVENT_READ)
            self.save_state(row,part,last,'active',pid=child.pid)
            try:
                while True:
                    if self.c.STOP.is_set() and not stopping and child.poll() is None:
                        stopping=True;stop_at=time.monotonic();child.send_signal(signal.SIGINT)
                    if stopping and child.poll() is None and time.monotonic()-stop_at>20:
                        child.kill()
                    for key,_ in selector.select(.2):
                        data=os.read(key.fd,65536)
                        if not data:
                            selector.unregister(key.fileobj);continue
                        log.write(data)
                        buffer+=data.decode(errors='replace')
                        matches=list(PROGRESS.finditer(buffer))
                        if matches:
                            for match in matches:
                                if int(match[2]) not in (0,size):
                                    child.send_signal(signal.SIGINT)
                                    raise SourceChanged('Remote byte size differs from frozen manifest')
                                last=int(match[1])
                            self.save_state(row,part,last,'active',pid=child.pid)
                            buffer=buffer[matches[-1].end():]
                        buffer=buffer[-8192:]
                    if child.poll() is not None and not selector.get_map():break
                code=child.wait()
            finally:
                selector.close()
                if child.poll() is None:
                    child.send_signal(signal.SIGINT)
                    try:child.wait(timeout=20)
                    except subprocess.TimeoutExpired:child.kill();child.wait()
                child.stdout.close()
            if code==0:
                self.save_state(row,part,size,'transferred',returncode=0)
                with self.c.connect() as db:
                    db.execute('DELETE FROM transfer_retry_state WHERE url=?',(row['url'],))
                return size
            # A missing control file must never authorize treating holes as bytes.
            after=part.stat() if part.exists() else None
            current_identity=(after.st_size,after.st_mtime_ns) if after else None
            phase='prepared' if not control.exists() and original_identity==current_identity and (not saved or saved.get('phase')=='prepared') else 'active'
            self.save_state(row,part,last,phase,returncode=code)
            if stopping or self.c.STOP.is_set():
                raise InterruptedError('aria2 stopped; partial and control state retained')
            message=f'aria2 exit {code}; partial/control retained; log={logpath}'
            http_codes=re.findall(r'\bstatus[=:]\s*(\d{3})\b',buffer)
            http_status=int(http_codes[-1]) if http_codes else None
            if http_status in (400,401,403,404,410):
                raise SourceUnavailable(message+f'; HTTP {http_status}; public-source recheck required')
            if code in (3,24):raise SourceUnavailable(message)
            if code in (8,10,13):raise SourceChanged(message)
            if code in (9,14,15,16,17,18,28):raise OSError(message)
            if code==32:raise CorruptPayload(message)
            raise RetryableTransferError(message)
