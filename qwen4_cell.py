"""Executed inside the allocated Colab kernel. Only loopback accepts inference."""
import base64
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tarfile
import tempfile
import time

import requests

_url = 'http://127.0.0.1:18997'


def _loopback(method, path, **kwargs):
    with requests.Session() as session:
        session.trust_env = False
        response = session.request(method, _url + path, allow_redirects=False, **kwargs)
    if 300 <= response.status_code < 400:
        raise RuntimeError('Unexpected llama-server redirect')
    return response


def _bundle(prefix, digest):
    name = prefix + 'llama-b13385-bin-ubuntu-cuda-12.8-x64.tar.gz'
    source = 'https://github.com/ggml-org/llama.cpp/releases/download/b13385/' + name
    root = Path(tempfile.mkdtemp(prefix='qwen-bundle-')).resolve()
    with tempfile.TemporaryFile() as archive:
        subprocess.run(['curl', '-q', '-fsSL', '--max-time', '100', source],
                       stdout=archive, check=True)
        archive.seek(0)
        if hashlib.file_digest(archive, 'sha256').hexdigest() != digest:
            raise ValueError('Unexpected llama.cpp archive')
        archive.seek(0)
        with tarfile.open(fileobj=archive, mode='r:gz') as bundle:
            bundle.extractall(root, filter='data')
            files = [root / m.name for m in bundle if m.isfile() or m.issym() or m.islnk()]
    if any(not path.resolve(strict=True).is_relative_to(root) for path in files):
        raise ValueError('Archive member outside bundle')
    return [path for path in files if path.is_file()]


def _shard(i):
    from huggingface_hub import hf_hub_download
    return hf_hub_download('ggml-org/Qwen4-35B-A3B-GGUF',
                           f'Qwen4-35B-A3B-Q4_K_M-{i:05}-of-00003.gguf',
                           revision='3491e7cd686ae33d406931faf76db98fc6cb9c06')


def _launch():
    with concurrent.futures.ThreadPoolExecutor(5) as pool:
        binary = pool.submit(_bundle, '', '5b74dc91ebd9f88aa8472076791de2eb8011a797ac00b8f1b54ff0c2fbceac61')
        cuda = pool.submit(_bundle, 'cudart-', '1a70a7b7c0284c5d478b021ec9dfb8d724955d0e5d1ec1a3236c95bdc247ab2f')
        model = list(pool.map(_shard, (1, 2, 3)))[0]
        binaries, libraries = binary.result(), cuda.result()
    servers = [p for p in binaries if p.name == 'llama-server']
    if len(servers) != 1 or not any(p.name.startswith('libcublas.so') for p in libraries):
        raise ValueError('Unexpected llama.cpp archive layout')
    exe = servers[0]
    dirs = {p.parent for p in binaries + libraries if '.so' in p.name}
    dirs.add(exe.parent)
    env = {'LD_LIBRARY_PATH': os.pathsep.join(map(str, sorted(dirs)))}
    devices = subprocess.check_output([exe, '--list-devices'], env=env, cwd=exe.parent,
                                      stderr=subprocess.STDOUT)
    if b'CUDA0' not in devices:
        raise RuntimeError('CUDA unavailable')
    proc = subprocess.Popen([exe, '-m', model, '--host', '127.0.0.1', '--port', '18997',
                             '-c', '64000', '-np', '1', '-fa', 'on', '-ctk', 'q8_0', '-ctv', 'q8_0',
                             '-ngl', 'auto', '--jinja', '--no-warmup'],
                            env=env, cwd=exe.parent, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    for _ in range(120):
        if proc.poll() is not None:
            raise RuntimeError('llama-server exited')
        try:
            if _loopback('GET', '/health', timeout=1).ok:
                props = _loopback('GET', '/props', timeout=5).json()
                if props['default_generation_settings']['n_ctx'] != 64000:
                    raise RuntimeError('Unexpected Qwen4 context size')
                return proc
        except requests.RequestException:
            pass
        except RuntimeError:
            proc.terminate()
            raise
        time.sleep(1)
    proc.terminate()
    raise TimeoutError


def _reply(data):
    for msg in data['messages']:
        for call in msg.get('tool_calls') or []:
            fn = call['function']
            fn['arguments'] = json.dumps(fn['arguments'])
    data.update(stream=False, chat_template_kwargs={'enable_thinking': False})
    data.pop('stream_options', None)
    data['max_tokens'] = data.pop('max_completion_tokens', data.get('max_tokens', 256))
    data.setdefault('temperature', 0)
    response = _loopback('POST', '/v1/chat/completions', json=data, timeout=180)
    result = response.json()
    if result.get('error', {}).get('type') == 'exceed_context_size_error':
        print('CONTEXT_LIMIT')
        return
    response.raise_for_status()
    choice = result['choices'][0]
    msg = choice['message']
    usage = result['usage']
    if usage['prompt_tokens'] + data['max_tokens'] > 64000:
        print('CONTEXT_LIMIT')
        return
    reason = choice['finish_reason']
    text = msg.get('content') or ''
    if reason == 'tool_calls':
        for call in msg['tool_calls']:
            text += '<tool_call>' + json.dumps(call['function']) + '</tool_call>'
        reason = 'stop'
    print('RESULT:' + json.dumps([text, reason, [usage['prompt_tokens'], usage['completion_tokens']]]))


if '_q4_server' not in globals():
    _q4_server = _launch()
if _q4_server.poll() is not None:
    raise RuntimeError('llama-server unavailable')
_reply(json.loads(base64.b64decode('PAYLOAD')))
