import argparse
import json
import re
import tempfile
import time
from pathlib import Path


def response_error(text):
    lines = text.splitlines()
    for line in lines:
        if line.startswith(('PocketGPT: [generation failed]', 'PocketGPT: [empty generation:', '[FAIL]')):
            return line
        if line.startswith('[CHAT] ') and (
            re.search(r'\bFAIL\b', line)
            or 'runtime is not ready' in line
            or 'prompt too long' in line
        ):
            return line
    replies = [line.removeprefix('PocketGPT: ').strip() for line in lines
               if line.startswith('PocketGPT: ') and not line.startswith('PocketGPT: thinking...')]
    if not any(replies):
        return 'No nonempty model reply received'
    stats = re.search(r'^\[STATS\] tokens=(\d+)\b', text, re.MULTILINE)
    if not stats or int(stats.group(1)) == 0:
        return 'Missing successful generation statistics (tokens must be greater than zero)'
    return None


def xiao_lines(port, log, timeout):
    pending = bytearray()
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        chunk = port.read(256)
        if not chunk:
            continue
        log.write(chunk)
        pending.extend(chunk)
        while b'\n' in pending:
            line, _, remainder = pending.partition(b'\n')
            pending = bytearray(remainder)
            yield line.rstrip(b'\r').decode('utf-8', 'replace')
        if len(pending) > 8192:
            raise RuntimeError('Unexpected serial data without a line ending. Check the port and baud rate.')
    raise TimeoutError('Timed out waiting for a complete XIAO response.')


def check_xiao_status(port, log):
    port.reset_input_buffer()
    port.write(b'!status\n')
    port.flush()
    for line in xiao_lines(port, log, 60):
        if not line.startswith('PG UI v='):
            continue
        fields = dict(item.split('=', 1) for item in line.split() if '=' in item)
        if fields.get('v') != 'flash-psram-round':
            raise RuntimeError('Expected the XIAO Flash/PSRAM touchscreen firmware.')
        if fields.get('state') != 'ready' or fields.get('ready') != '1':
            raise RuntimeError(f"XIAO is not ready (state={fields.get('state', 'unknown')}).")
        return


def read_xiao_hello(port, log):
    acknowledged = False
    answered = False
    port.write(b'hello\n')
    port.flush()
    for line in xiao_lines(port, log, 90):
        if line.startswith(('PG ERR ', 'PG UI INPUT_ERROR', 'PG BOOT ')):
            raise RuntimeError(line)
        if line.startswith('PG INPUT '):
            acknowledged = line == 'PG INPUT source=serial hello'
            answered = False
        elif acknowledged and line.startswith('PG UI ANSWER '):
            ids = re.search(r'(?:^| )ids=(\d+(?:,\d+)*)$', line)
            if not ids or not any(int(token) >= 10 for token in ids[1].split(',')):
                raise RuntimeError('XIAO reported no generated text tokens.')
            answered = True
        elif acknowledged and (line == 'PG TEXT' or line.startswith('PG TEXT ')):
            reply = line[len('PG TEXT'):].strip()
            if not answered or not reply:
                raise RuntimeError('Incomplete XIAO answer or empty text.')
            return reply


def run_xiao_smoke(port, output):
    started = time.monotonic()
    result = {'board': 'xiao', 'prompt': 'hello', 'ok': False}
    try:
        with (output / 'boot.txt').open('wb') as boot:
            check_xiao_status(port, boot)
        with (output / 'hello.txt').open('wb') as transcript:
            result['reply'] = read_xiao_hello(port, transcript)
        result['ok'] = True
    except (OSError, RuntimeError) as exc:
        result['error'] = str(exc)
        raise
    finally:
        result['host_elapsed_seconds'] = time.monotonic() - started
        (output / 'results.json').write_text(json.dumps([result], indent=2) + '\n')
    print(f"XIAO passed: {result['reply']}")


def main():
    ap = argparse.ArgumentParser(description='Test PocketGPT inference on the selected USB serial device.')
    ap.add_argument('--board', choices=('devkit', 'xiao'), default='devkit')
    ap.add_argument('--port', required=True)
    ap.add_argument('--output', type=Path, help='New results directory (optional for XIAO).')
    ap.add_argument('--baud', type=int, default=115200)
    ap.add_argument('--hello-only', action='store_true')
    args = ap.parse_args()
    import serial
    if args.output is not None:
        args.output.mkdir(parents=True, exist_ok=False)
    elif args.board == 'xiao':
        destination = Path('serial-results')
        destination.mkdir(exist_ok=True)
        args.output = Path(tempfile.mkdtemp(prefix='xiao-', dir=destination))
    else:
        ap.error('--output is required for the DevKit')
    questions = ['hello', 'who are you?', 'what can you do?', 'what is 2+2?', '2+4*5']
    if args.hello_only:
        questions = questions[:1]
    s = serial.Serial()
    s.port, s.baudrate, s.timeout = args.port, args.baud, .2
    s.dtr = s.rts = False
    def wait_prompt(timeout):
        data = bytearray()
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            data.extend(s.read(8192))
            if data.endswith(b'You> '):
                return bytes(data)
        raise RuntimeError('Timed out waiting for the DevKit prompt. Check board and baud rate.')
    s.open()
    try:
        if args.board == 'xiao':
            print(f'Writing USB results to {args.output}')
            run_xiao_smoke(s, args.output)
            return
        boot = wait_prompt(60)
        (args.output / 'boot.txt').write_bytes(boot)
        if b'[READY]' not in boot or b'Flash=33554432' not in boot:
            raise RuntimeError('Expected DevKit boot was not observed; no questions sent. Reset board after opening.')
        results = []
        for q in questions:
            start = time.monotonic()
            s.write((q + '\n').encode())
            s.flush()
            data = wait_prompt(180)
            text = data.decode('utf-8', 'replace')
            error = response_error(text)
            results.append(dict(prompt=q, serial=text, host_elapsed_seconds=time.monotonic()-start,
                                ok=error is None, error=error))
            (args.output / 'results.json').write_text(json.dumps(results, indent=2))
            if error is not None:
                raise RuntimeError(f'Inference failed for {q!r}: {error}. Transcript saved to {args.output / "results.json"}')
            print(q, 'passed')
    finally:
        s.close()


if __name__ == '__main__':
    main()
