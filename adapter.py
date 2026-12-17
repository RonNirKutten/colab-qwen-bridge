import fcntl
import tempfile
from pathlib import Path
from contextlib import contextmanager, nullcontext, redirect_stderr, redirect_stdout
import base64
import hmac
import json
import logging
import os
import re
import stat
import signal
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer

from colab_cli.common import state
from colab_cli.runtime import ColabRuntime

MODEL = "Qwen/Qwen3.5-4B"
QWEN4 = "Qwen4-35B-A3B"
API = "https://colaboratory.googleapis.com"
RUNTIMES = API + "/v1beta/runtimes"
SPEC = dict(variant="VARIANT_GPU", accelerator="L4", shape="SHAPE_STANDARD")

CELL = '''
import base64, json, torch
from transformers import AutoTokenizer, AutoModelForImageTextToText
if "_qwen_loaded" not in globals():
    model_id = "MODEL_ID"
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForImageTextToText.from_pretrained(model_id, torch_dtype=torch.float16, attn_implementation="sdpa").to("cuda").eval()
    _qwen_loaded = True

def _respond(params):
    prompt = tok.apply_chat_template(params["messages"], tools=params.get("tools"), enable_thinking=False, tokenize=False, add_generation_prompt=True)
    inputs = tok(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")
    temp = params.get("temperature", 0)
    opts = dict(do_sample=True, temperature=temp, top_p=params.get("top_p", 1.0)) if temp else dict(do_sample=False)
    limit = params.get("max_tokens", params.get("max_completion_tokens", 256))
    tokens = inputs.input_ids
    mask = inputs.attention_mask
    size = tokens.shape[1]
    if not size or size + limit > min(64000, model.config.text_config.max_position_embeddings):
        print("CONTEXT_LIMIT")
    else:
        with torch.inference_mode():
            start, past = 0, None
            while size - start > 4000:
                end = start + 4000
                result = model(input_ids=tokens[:, start:end], attention_mask=mask[:, :end],
                               past_key_values=past, use_cache=True, logits_to_keep=1)
                past = result.past_key_values
                if past is None:
                    raise RuntimeError("Missing prefill cache")
                start = end
            # generate returns the uncached suffix followed by the completion.
            output = model.generate(input_ids=tokens[:, start:], attention_mask=mask,
                                    past_key_values=past, use_cache=True, max_new_tokens=limit,
                                    eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id, **opts)
            ids = output[0, size-start:]
        reason = "length" if len(ids) == limit and ids[-1].item() != tok.eos_token_id else "stop"
        print("RESULT:" + json.dumps([tok.decode(ids, skip_special_tokens=True), reason, [size, len(ids)]]))

_respond(json.loads(base64.b64decode("PAYLOAD")))
'''


def check(stop, deadline):
    if stop.is_set():
        raise InterruptedError
    if time.monotonic() >= deadline:
        raise TimeoutError


class ContextError(Exception):
    pass


JUPYTER_TIMEOUT = 540


class _JupyterExpired(BaseException):
    """Unwind through ordinary client exception handlers."""


@contextmanager
def _jupyter_timeout():
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    alarm, timer = signal.SIGALRM, signal.ITIMER_REAL
    previous = signal.getsignal(alarm)
    # Leave existing timers (including nested deadlines) and signal masks alone.
    if (previous is None or any(signal.getitimer(timer))
            or alarm in signal.pthread_sigmask(signal.SIG_BLOCK, set())
            or alarm in signal.sigpending()):
        raise TimeoutError

    def expire(*_):
        raise _JupyterExpired

    try:
        signal.signal(alarm, expire)
        try:
            signal.setitimer(timer, JUPYTER_TIMEOUT)
            yield
        finally:
            try:
                signal.setitimer(timer, 0)
            finally:
                signal.signal(alarm, previous)
    except _JupyterExpired:
        raise TimeoutError from None


def generate(runtime, data):
    payload = base64.b64encode(json.dumps(data).encode()).decode()
    cell = (Path(__file__).with_name("qwen4_cell.py").read_text()
            if data.get("model") == QWEN4 else CELL)
    code = cell.replace("MODEL_ID", MODEL).replace("PAYLOAD", payload)
    with _jupyter_timeout():
        outputs = list(runtime.execute_code(code, timeout=600))
    if any(o["output_type"] == "error" for o in outputs):
        raise RuntimeError
    stdout = "".join(o["text"] for o in outputs if o.get("name") == "stdout")
    for line in reversed(stdout.splitlines()):
        if line == "CONTEXT_LIMIT":
            raise ContextError
        if line.startswith("RESULT:"):
            answer, reason, *counts = json.loads(line[7:])
            if isinstance(answer, str) and reason in ("stop", "length"):
                return (answer, reason, *counts)
    raise RuntimeError


class CleanupError(Exception):
    pass


JOURNAL = Path(__file__).resolve().with_name(".colab-runtime.json")
OPERATION = re.compile(r"operations/[A-Za-z0-9_.~-]+")
IDLE = 180


class Owner:
    def __init__(self, stop, path=JOURNAL, request=None, *, clock=time.monotonic,
                 timeout=300, delay=2, cleanup_timeout=600):
        project = os.environ.get("COLAB_QUOTA_PROJECT", "").strip()
        if not re.fullmatch(r"[a-z][a-z0-9-]{4,28}[a-z0-9]", project):
            raise SystemExit("Set COLAB_QUOTA_PROJECT to a valid Google Cloud project ID")
        self.project = project
        self.headers = {"x-goog-user-project": project}
        self.stop, self.path, self.request = stop, path, request
        self.clock, self.timeout, self.delay = clock, timeout, delay
        self.cleanup_timeout = cleanup_timeout
        self.lock = threading.Lock()
        self.kernel = self.timer = self.deadline = None
        self.rid = self.operation = self.delete_operation = None
        self.allocated = self.failed = False
        self.loaded_model = None

    @property
    def url(self):
        return RUNTIMES + "/" + self.rid

    def connect(self):
        if self.request is None:
            state.use_public_api = True
            with redirect_stdout(None), redirect_stderr(None):
                self.request = state.client.session.request

    def call(self, method, target, **kwargs):
        self.connect()
        return self.request(method, target, headers=self.headers, timeout=30,
                            allow_redirects=False, **kwargs)

    def read(self, target):
        response = self.call("GET", target)
        if response.status_code != 200:
            raise RuntimeError
        return response.json()

    def sync_directory(self):
        fd = os.open(self.path.parent, os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    def save(self, phase):
        with tempfile.NamedTemporaryFile(dir=self.path.parent, prefix=self.path.name,
                                         mode="w", delete=False) as out:
            json.dump(dict(runtime_id=self.rid, operation=self.operation,
                           project=self.project, phase=phase, delete_operation=self.delete_operation), out)
            out.flush()
            os.fsync(out.fileno())
        os.replace(out.name, self.path)
        self.sync_directory()

    def forget(self):
        self.path.unlink()
        self.sync_directory()
        self.rid = self.operation = self.delete_operation = None
        self.allocated = False

    def fail(self, reason="manual review required"):
        self.failed = True
        self.stop.set()
        print("Cleanup unconfirmed for " + (self.rid or "runtime journal") + ": " + reason, file=sys.stderr, flush=True)
        raise CleanupError from None

    def recover(self):
        with self.lock:
            try:
                try:
                    fd = os.open(self.path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
                except FileNotFoundError:
                    return
                with os.fdopen(fd) as source:
                    info = os.fstat(fd)
                    if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid()
                            or stat.S_IMODE(info.st_mode) != 0o600):
                        raise ValueError
                    data = json.load(source, object_pairs_hook=unique_object)
            except Exception:
                self.fail()
            # A quota project is shared. The CLI exposes no verified principal
            # binding here, so never replay an old process's deletion authority.
            if isinstance(data, dict) and data.get("project") != self.project:
                self.fail("project mismatch or legacy journal; manual review required")
            self.fail()

    def allocate(self):
        self.connect()
        deadline = time.monotonic() + self.timeout
        self.rid = "hermes-" + uuid.uuid4().hex
        try:
            self.save("submitting")
        except Exception:
            self.fail()
        response = self.call("POST", RUNTIMES, params={"runtimeId": self.rid},
                             json=dict(runtimeSpec=SPEC))
        if 400 <= response.status_code < 500 and response.status_code != 408:
            self.reject()
        if response.status_code not in (200, 201, 202):
            raise RuntimeError
        result = response.json()
        name = result.get("name", "")
        if OPERATION.fullmatch(name):
            self.operation = name
            self.save("pending")
        while result.get("done") is not True:
            if not self.operation:
                raise RuntimeError
            check(self.stop, deadline)
            self.stop.wait(min(self.delay, max(0, deadline - time.monotonic())))
            check(self.stop, deadline)
            result = self.read(API + "/v1/" + self.operation)
            if result.get("name", self.operation) != self.operation:
                self.fail()
        if "error" in result:
            self.reject()
        resource = self.confirm_create(result)
        check(self.stop, deadline)
        if "connectionInfo" not in resource:
            resource = self.read(self.url)
        info = resource["connectionInfo"]
        self.kernel = ColabRuntime(info["url"], info["token"])

    def reject(self):
        # A definitive create rejection (especially a collision) grants no ownership.
        try:
            self.forget()
        except Exception:
            self.fail()
        raise RuntimeError

    def confirm_create(self, result):
        # Only the response to our POST or its own completed operation can
        # establish ownership. A runtime lookup can never supply this proof.
        resource = result.get("response")
        if (result.get("done") is not True or "error" in result
                or result.get("name", self.operation) != self.operation
                or not isinstance(resource, dict)):
            self.fail()
        name = resource.get("name")
        if name is not None:
            if name != "runtimes/" + self.rid:
                self.fail()
        else:
            info = resource.get("connectionInfo")
            if not isinstance(info, dict) or not info.get("url") or not info.get("token"):
                self.fail()
        self.allocated = True
        self.save("confirmed")
        return resource

    def poll_operation(self, operation, deadline, *, deleting=False):
        while True:
            try:
                response = self.call("GET", API + "/v1/" + operation)
            except Exception:
                response = None  # Retry only the read-only operation poll.
            if response is not None and response.status_code == 404:
                if deleting and self.call("GET", self.url).status_code == 404:
                    return None
                self.fail()
            if response is not None and response.status_code == 200:
                result = response.json()
                if result.get("name", operation) != operation:
                    self.fail()
                if result.get("done") is True:
                    return result
            if time.monotonic() >= deadline:
                self.fail()
            time.sleep(self.delay)

    def reconcile(self):
        until = time.monotonic() + self.cleanup_timeout
        if not self.allocated:
            if not self.operation:
                self.fail()
            result = self.poll_operation(self.operation, until)
            if "error" in result:
                return
            self.confirm_create(result)

        # Never issue a second DELETE after an uncertain outcome.
        self.save("deleting")
        deleted = self.call("DELETE", self.url)
        if deleted.status_code in (204, 404):
            return
        if deleted.status_code not in (200, 202):
            self.fail()
        result = deleted.json() if deleted.content else {}
        if "error" in result:
            self.fail()
        if result.get("done") is True or (deleted.status_code == 200 and not result):
            return
        name = result.get("name", "")
        if not OPERATION.fullmatch(name):
            self.fail()
        self.delete_operation = name
        self.save("deleting")
        result = self.poll_operation(name, until, deleting=True)
        if result is not None and "error" in result:
            self.fail()

    def cleanup(self):
        self.disarm()
        if self.failed or not self.rid:
            return
        if self.kernel is not None:
            try:
                self.kernel.stop()
            except Exception:
                pass
            self.kernel = None
        try:
            self.reconcile()
            self.forget()
        except CleanupError:
            raise
        except Exception:
            self.fail()

    def disarm(self):
        if self.timer:
            self.timer.cancel()
        self.timer = self.deadline = None

    def arm(self):
        self.timer = threading.Timer(max(0, self.deadline - self.clock()), self.expire)
        self.timer.daemon = True
        self.timer.start()

    def expire(self):
        with self.lock:
            if self.deadline is None:
                return
            if self.clock() >= self.deadline:
                try:
                    self.cleanup()
                except CleanupError:
                    pass  # fail() has alerted and stopped the server

    def close(self):
        self.stop.set()
        with self.lock:
            self.cleanup()

    def generate(self, data):
        selected = data.get("model", MODEL)
        if self.kernel is not None and self.loaded_model not in (None, selected):
            self.cleanup()
        if self.kernel is None:
            self.allocate()
        self.loaded_model = selected
        return generate(self.kernel, data)

    @contextmanager
    def session(self, data):
        with self.lock:
            check(self.stop, float("inf"))
            if self.deadline is not None and self.clock() >= self.deadline:
                self.cleanup()
            self.disarm()
            try:
                yield self.generate(data)
                if self.stop.is_set():
                    self.cleanup()
                elif self.kernel is not None:
                    self.deadline = self.clock() + IDLE
                    self.arm()
            except BaseException:
                self.cleanup()
                raise


def function_name(item):
    if isinstance(item, dict) and item.get("type") == "function":
        fn = item.get("function")
        if isinstance(fn, dict):
            name = fn.get("name")
            if isinstance(name, str) and re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", name):
                return name


def valid_id(value):
    return isinstance(value, str) and 0 < len(value) <= 256 and value.strip()


def unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError
    return obj


def arguments(raw):
    if isinstance(raw, str):
        raw = json.loads(raw, object_pairs_hook=unique_object)
    if not isinstance(raw, dict):
        raise ValueError
    json.dumps(raw, allow_nan=False)
    return raw


def validate(data):
    """Validate a freshly decoded request and normalize history for Qwen in place."""
    if not isinstance(data, dict) or data.get("model") not in (MODEL, QWEN4):
        return "Unknown model"
    allowed = {"model", "messages", "stream", "stream_options", "tools", "tool_choice",
               "parallel_tool_calls", "temperature", "max_tokens", "max_completion_tokens",
               "top_p", "user", "n", "frequency_penalty", "presence_penalty", "stop"}
    if data["model"] == QWEN4:
        # The Hermes default "medium" is unsupported by this template.
        data.pop("reasoning_effort", None)
        data.pop("reasoning", None)
    if data.keys() - allowed:
        return "Unsupported parameter: " + ", ".join(sorted(data.keys() - allowed))
    if type(data.get("stream", False)) is not bool or type(data.get("parallel_tool_calls", True)) is not bool:
        return "Expected boolean flags"
    options = data.get("stream_options", {})
    if (not isinstance(options, dict) or options.keys() - {"include_usage"}
            or type(options.get("include_usage", False)) is not bool
            or "stream_options" in data and not data.get("stream")):
        return "Invalid stream_options"
    if (type(data.get("n", 1)) is not int or data.get("n", 1) != 1
            or not isinstance(data.get("user", ""), str) or data.get("stop") is not None
            or any(type(data.get(k, 0)) not in (float, int) or data.get(k, 0) != 0
                   for k in ("presence_penalty", "frequency_penalty"))):
        return "Unsupported generation settings"
    p = data.get("top_p", 1)
    if type(p) not in (float, int) or not 0 < p <= 1:
        return "Invalid top_p"
    tools = data.get("tools", [])
    if not isinstance(tools, list):
        return "Expected tools array"
    names = set()
    for tool in tools:
        name = function_name(tool)
        if not name or name in names:
            return "Invalid or duplicate tool"
        names.add(name)
        fn = tool["function"]
        schema = fn.get("parameters", {})
        if (not isinstance(schema, dict) or schema.get("type", "object") != "object"
                or not isinstance(fn.get("description", ""), str)
                or fn.get("strict", False) is not False):
            return "Invalid tool definition or unsupported strict schema"
    choice = data.get("tool_choice", "auto" if tools else "none")
    if choice != "none" and (not names or choice not in ("auto", "required") and function_name(choice) not in names):
        return "Invalid tool_choice"
    messages = data.get("messages")
    if not isinstance(messages, list) or not messages:
        return "Expected messages"
    pending = {}
    seen = set()
    for m in messages:
        if not isinstance(m, dict) or not isinstance(m.get("name", ""), str):
            return "Invalid message"
        role = m.get("role")
        fields = {"role", "content", "name"}
        if role == "tool":
            fields.add("tool_call_id")
            key = m.get("tool_call_id")
            if not valid_id(key) or key not in pending or m.get("name", pending[key]) != pending[key]:
                return "Unmatched tool result"
            del pending[key]
        elif pending or role not in ("assistant", "user", "system"):
            return "Unexpected message role or missing tool result"
        if role == "assistant":
            fields.add("tool_calls")
            calls = m.get("tool_calls")
            if calls is not None:
                if not isinstance(calls, list):
                    return "Expected tool_calls array"
                for call in calls:
                    name = function_name(call)
                    if not name or not valid_id(call.get("id")) or call["id"] in seen:
                        return "Invalid tool call"
                    key = call["id"]
                    seen.add(key)
                    pending[key] = name
                    raw = call["function"].get("arguments")
                    try:
                        if not isinstance(raw, str):
                            raise ValueError
                        call["function"]["arguments"] = arguments(raw)
                    except (ValueError, RecursionError):
                        return "Expected JSON object arguments"
                if calls and m.get("content") is None:
                    m["content"] = ""
        if m.keys() - fields or not isinstance(m.get("content"), str):
            return "Expected text content"
    if pending:
        return "Missing tool result"
    field = "max_tokens" if "max_tokens" in data else "max_completion_tokens"
    limit = data.get(field, 256)
    if (type(limit) is not int or limit < 1
            or limit > 4096 and data["model"] != QWEN4
            or "max_tokens" in data and "max_completion_tokens" in data):
        return "Invalid token limit"
    if limit > 4096:
        data[field] = 4096
    temp = data.get("temperature", 0)
    if type(temp) not in (int, float) or not 0 <= temp <= 2:
        return "Invalid temperature"


CYCLE_STOP = ("I stopped a repeated tool-call cycle because the same calls returned "
              "identical results at least three times. Please review the previous "
              "actions and retry with a narrower task.")


POLLING_STOP = ("I stopped because the same tool was called eight times in a row "
                "with identical arguments. Please review the results before retrying.")
BUDGET_STOP = ("I stopped because this turn reached the limit of 12 completed tool "
               "calls. Please review the results and send a new message to continue.")


def qwen4_stop_message(messages):
    stop = cycle_stop_message(messages)
    if stop:
        return stop

    # Validated history contains exactly one result per completed call.
    completed = 0
    for message in reversed(messages):
        if message["role"] == "user":
            break
        if message["role"] == "tool":
            completed += 1
            if completed >= 12:
                return BUDGET_STOP


def repeated_tool_cycle(messages):
    return cycle_stop_message(messages) is not None


def cycle_stop_message(messages):
    """Compare three consecutive groups of complete batches in validated history."""
    max_calls = 12
    results = {}
    batches = []
    total = 0
    for message in reversed(messages):
        if message["role"] == "tool":
            if len(results) == max_calls:
                break
            results[message["tool_call_id"]] = (len(results), message["content"])
            continue
        calls = message.get("tool_calls")
        if message["role"] != "assistant" or not calls:
            break
        total += len(calls)
        if total > 3 * max_calls:
            break
        batch = []
        for call in calls:
            fn = call["function"]
            args = json.dumps(fn["arguments"], sort_keys=True, separators=(",", ":"))
            # Match by ID within a batch, then compare result order and content across batches.
            batch.append((fn["name"], args, results[call["id"]]))
        batches.append(batch)
        results.clear()
        if total == 3 * max_calls:
            break

    # Equal groups have equal call counts, so the 36-call bound limits each to 12.
    if any(batches[:n] == batches[n:2*n] == batches[2*n:3*n]
               for n in range(1, len(batches) // 3 + 1)):
        return CYCLE_STOP
    if len(batches) >= 8 and all(len(batch) == 1 and batch[0][:2] == batches[0][0][:2]
                                 for batch in batches[:8]):
        return POLLING_STOP


def prepare_tools(data):
    mode = data.get("tool_choice", "auto")
    if mode == "none":
        data.pop("tools", None)
        return
    instructions = []
    if isinstance(mode, dict):
        name = function_name(mode)
        data["tools"] = [t for t in data["tools"] if function_name(t) == name]
        instructions.append(f"Call the {name} function in your next response.")
    elif mode == "required":
        instructions.append("Call at least one provided function in your next response.")
    if data.get("tools") and not data.get("parallel_tool_calls", True):
        instructions.append("Make at most one function call in your next response.")
    if instructions:
        messages = data["messages"]
        if messages[0]["role"] != "system":
            messages.insert(0, dict(role="system", content=""))
        messages[0]["content"] += "\n" + " ".join(instructions)


TOOL_MARKUP = re.compile(r"</?(?:tool_call|function|parameter)\b")
FUNCTION = re.compile(r"<function=([A-Za-z0-9_-]{1,64})>\s*")
PARAMETER = re.compile(r"<parameter=([A-Za-z0-9_-]{1,64})>")
JSON_TYPES = {"integer": (int,), "number": (int, float), "boolean": (bool,),
              "object": (dict,), "array": (list,), "null": (type(None),)}


def xml_call(text, pos, schemas):
    match = FUNCTION.match(text, pos)
    if not match or match[1] not in schemas:
        raise ValueError
    name, pos = match[1], match.end()
    properties = schemas[name].get("properties", {})
    if not isinstance(properties, dict):
        raise ValueError
    args = {}
    while not text.startswith("</function>", pos):
        match = PARAMETER.match(text, pos)
        if not match or match[1] in args:
            raise ValueError
        key, pos = match[1], match.end()
        end = text.index("</parameter>", pos)
        if TOOL_MARKUP.search(text, pos, end):
            raise ValueError
        value = text[pos:end].removeprefix("\n").removesuffix("\n")
        schema = properties.get(key, {})
        if not isinstance(schema, dict):
            raise ValueError
        kind = schema.get("type", "string")
        if kind != "string":
            value = json.loads(value, object_pairs_hook=unique_object)
            if not isinstance(kind, str) or type(value) not in JSON_TYPES.get(kind, ()):
                raise ValueError
        args[key] = value
        pos = end + len("</parameter>")
        while pos < len(text) and text[pos].isspace():
            pos += 1
    return {"name": name, "arguments": args}, pos + len("</function>")


def parse_calls(text, schemas):
    opening, closing = "<tool_call>", "</tool_call>"
    decoder = json.JSONDecoder(object_pairs_hook=unique_object)
    calls, parts = [], []
    pos = 0
    while True:
        start = text.find(opening, pos)
        part = text[pos:start if start >= 0 else None]
        if TOOL_MARKUP.search(part):
            raise ValueError
        parts.append(part)
        if start < 0:
            return "".join(parts).strip(), calls
        pos = start + len(opening)
        while pos < len(text) and text[pos].isspace():
            pos += 1
        if text.startswith("<function=", pos):
            obj, end = xml_call(text, pos, schemas)
        else:
            obj, end = decoder.raw_decode(text, pos)
        pos = text.find(closing, end)
        if (pos < 0 or text[end:pos].strip() or not isinstance(obj, dict)
                or not isinstance(obj.get("name"), str) or obj["name"] not in schemas):
            raise ValueError
        args = arguments(obj.get("arguments"))
        fn = dict(name=obj["name"], arguments=json.dumps(args, ensure_ascii=False))
        calls.append(dict(type="function", id="call_" + uuid.uuid4().hex, function=fn))
        pos += len(closing)


def assistant(data, answer, reason):
    choice = data.get("tool_choice", "auto")
    message = dict(role="assistant", content=answer)
    schemas = {function_name(t): t["function"].get("parameters", {}) for t in data.get("tools", [])}
    if choice != "none" and schemas and reason == "stop":
        try:
            content, calls = parse_calls(answer, schemas)
        except (ValueError, RecursionError):
            calls = []
        if calls:
            if len(calls) > 1 and not data.get("parallel_tool_calls", True):
                raise RuntimeError
            return dict(message, content=content or None, tool_calls=calls), "tool_calls"
        if choice != "auto":
            raise RuntimeError
    return message, reason


class Handler(BaseHTTPRequestHandler):
    timeout = 10

    def log_message(self, *args):
        pass

    def send_json(self, status, data):
        raw = json.dumps(data).encode()
        self.send_response(status)
        if status == 401:
            self.send_header("WWW-Authenticate", "Bearer")
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def error(self, status, message):
        kind = "server_error" if status >= 500 else "invalid_request_error"
        self.send_json(status, dict(error=dict(message=message, type=kind)))

    def authorized(self):
        values = self.headers.get_all("Authorization", [])
        if len(values) != 1:
            return False
        scheme, _, token = values[0].partition(" ")
        return scheme.lower() == "bearer" and hmac.compare_digest(
            token.lstrip(" ").encode("latin-1"), self.server.token
        )

    def do_GET(self):
        if self.path != "/v1/models":
            return self.error(404, "Unknown path")
        if not self.authorized():
            return self.error(401, "Unauthorized")
        model = dict(id=MODEL, object="model", created=0, owned_by="Qwen")
        self.send_json(200, dict(object="list", data=[model, dict(model, id=QWEN4)]))

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            return self.error(404, "Unknown path")
        if not self.authorized():
            return self.error(401, "Unauthorized")
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 1048576:
                raise ValueError
            data = json.loads(self.rfile.read(size), object_pairs_hook=unique_object)
            json.dumps(data, allow_nan=False)
            problem = validate(data)
        except (ValueError, RecursionError):
            return self.error(400, "Invalid JSON or body size")

        if problem:
            return self.error(400, problem)
        try:
            owner = self.server.owner
            stop = qwen4_stop_message(data["messages"]) if data["model"] == QWEN4 else None
            if stop:
                with owner.lock:
                    owner.cleanup()
                if data.get("tool_choice", "auto") not in ("auto", "none"):
                    return self.error(400, "tool_choice requires another tool call. " + stop)
                session = nullcontext((stop, "stop", (0, 0)))
            else:
                prepare_tools(data)
                session = owner.session(data)
            with session as result:
                answer, reason, *counts = result
                message, reason = assistant(data, answer, reason)
                usage = None
                if counts:
                    prompt, generated = counts[0]
                    usage = dict(prompt_tokens=prompt, completion_tokens=generated, total_tokens=prompt+generated)
                meta = dict(id="chatcmpl-" + uuid.uuid4().hex, created=int(time.time()), model=data["model"])
                if data.get("stream"):
                    return self.stream(meta, message, reason, usage, data.get("stream_options", {}).get("include_usage"))
                choice = dict(index=0, message=message, finish_reason=reason)
                self.send_json(200, dict(meta, object="chat.completion", choices=[choice], usage=usage))

        except ContextError:
            limit = 64000
            return self.error(400, f"Prompt and requested output must fit within {limit} tokens")
        except CleanupError:
            return self.error(503, "Runtime cleanup unconfirmed")
        except TimeoutError:
            return self.error(504, "Colab timed out")
        except Exception:
            return self.error(502, "Colab request failed")

    def stream(self, meta, message, reason, usage, include_usage):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()

        def event(choices, counts=None):
            chunk = dict(meta, object="chat.completion.chunk", choices=choices)
            if include_usage:
                chunk["usage"] = counts
            self.wfile.write(("data: " + json.dumps(chunk) + "\n\n").encode())

        for index, call in enumerate(message.get("tool_calls", [])):
            call["index"] = index
        event([dict(index=0, delta=message, finish_reason=None)])
        event([dict(index=0, delta={}, finish_reason=reason)])
        if include_usage:
            event([], usage)
        self.wfile.write(b"data: [DONE]\n\n")


def load_token():
    try:
        path = os.environ["COLAB_ADAPTER_TOKEN_FILE"]
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as source:
            info = os.fstat(fd)
            if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid()
                    or info.st_mode & 0o077):
                raise ValueError
            token = source.read(8195).removesuffix(b"\n").removesuffix(b"\r")
            if len(token) > 8192 or not re.fullmatch(rb"[A-Za-z0-9._~+/-]+=*", token):
                raise ValueError
            return token
    except (KeyError, OSError, ValueError):
        raise SystemExit("COLAB_ADAPTER_TOKEN_FILE must point to a private, readable file containing one bearer token") from None


def server(port=18765, owner=None):
    token = load_token()
    http = HTTPServer(("127.0.0.1", port), Handler)
    http.token = token
    http.owner = owner or Owner(threading.Event())
    http.stop = http.owner.stop
    http.timeout = .25
    return http


def serve(port, owner):
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda *_: owner.stop.set())
    try:
        owner.recover()
        if not owner.stop.is_set():
            with server(port, owner) as http:
                while not owner.stop.is_set():
                    http.handle_request()
    finally:
        owner.close()
    if owner.failed:
        sys.exit(1)


if __name__ == "__main__":
    logging.disable(logging.CRITICAL)
    # Lock the directory across atomic journal replacements and all ports.
    directory = os.open(JOURNAL.parent, os.O_DIRECTORY)
    try:
        fcntl.flock(directory, fcntl.LOCK_EX | fcntl.LOCK_NB)
        serve(int(sys.argv[1]) if len(sys.argv) > 1 else 18765, Owner(threading.Event()))
    finally:
        os.close(directory)
