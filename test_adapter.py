from io import BytesIO
import json
import os
import signal
import stat
import threading
import unittest
import tempfile
from pathlib import Path
from http.client import HTTPResponse
from unittest.mock import Mock, patch

import adapter as a

body = dict(model="Qwen/Qwen3.5-4B",
            messages=[dict(role="user", content="'); raise Exception() # שלום")])
pending = {"name": "operations/abc"}
ready = dict(done=True, response=dict(connectionInfo=dict(url="https://proxy", token="dummy")))


def reply(data=None, status=200):
    return Mock(content=bool(data), status_code=status, json=Mock(return_value=data))


def setUpModule():
    project = patch.dict(os.environ, COLAB_QUOTA_PROJECT="test-project")
    project.start()
    unittest.addModuleCleanup(project.stop)
    guard = patch.object(a, "state", spec_set=[])
    guard.start()
    unittest.addModuleCleanup(guard.stop)


class Lifecycle(unittest.TestCase):
    def setUp(self):
        self.stop = threading.Event()
        folder = tempfile.TemporaryDirectory(dir=".")
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "journal"
        self.now = 0
        timer = patch("adapter.threading.Timer")
        self.timer = timer.start()
        self.addCleanup(timer.stop)
        self.request = Mock(side_effect=[reply(pending), reply(ready), reply()])
        runtime = patch.object(a, "ColabRuntime")
        self.runtime = runtime.start()
        self.addCleanup(runtime.stop)
        self.execute = self.runtime.return_value.execute_code
        self.execute.return_value = [dict(output_type="stream", name="stdout",
                                          text='RESULT:["ok", "stop"]\n')]

    def owner(self, request=True, **kwargs):
        return a.Owner(self.stop, self.path, self.request if request else None,
                       clock=lambda: self.now, delay=0, **kwargs)

    def invoke(self, timeout=300, request=True):
        owner = self.owner(request, timeout=timeout)
        try:
            with owner.session(body) as result:
                return result
        finally:
            owner.close()

    def test_jupyter_deadline(self):
        self.assertEqual(a.JUPYTER_TIMEOUT, 540)
        previous = signal.getsignal(signal.SIGALRM)
        for lazy in (False, True):
            with self.subTest(lazy=lazy):
                self.stop.clear()
                self.request.reset_mock()
                self.request.side_effect = [reply(pending), reply(ready), reply()]
                events = []

                def stall():
                    try:
                        threading.Event().wait(.5)
                    finally:
                        events.append("unwind")
                    return self.execute.return_value

                self.execute.side_effect = lambda *args, **kw: (
                    (item for _ in [0] for item in stall()) if lazy else stall())
                self.runtime.return_value.stop.side_effect = lambda: events.append(
                    signal.getitimer(signal.ITIMER_REAL))
                with patch.object(a, "JUPYTER_TIMEOUT", .03), self.assertRaises(TimeoutError):
                    self.invoke()
                self.assertEqual(events, ["unwind", (0, 0)])
                self.assertIs(signal.getsignal(signal.SIGALRM), previous)
                self.deleted()

    def test_alarm_conflicts(self):
        with patch.object(signal, "getitimer", return_value=(10, 2)), \
                patch.object(signal, "setitimer") as arm, self.assertRaises(TimeoutError):
            a.generate(self.runtime.return_value, body)
        arm.assert_not_called()
        for check in ("pthread_sigmask", "sigpending"):
            with patch.object(signal, check, return_value={signal.SIGALRM}), \
                    self.assertRaises(TimeoutError):
                a.generate(self.runtime.return_value, body)
        self.execute.assert_not_called()

    def test_alarm_handler_restored(self):
        handler = Mock()
        previous = signal.signal(signal.SIGALRM, handler)
        try:
            self.assertEqual(self.invoke(), ("ok", "stop"))
            self.assertIs(signal.getsignal(signal.SIGALRM), handler)
            self.assertEqual(signal.getitimer(signal.ITIMER_REAL), (0, 0))
        finally:
            signal.signal(signal.SIGALRM, previous)

    def test_reuse_and_expiry(self):
        owner = self.owner()
        owner.recover()
        self.request.assert_not_called()
        with owner.session(body):
            self.now = 400
        self.assertEqual(self.timer.call_args.args[0], 180)
        expire = self.timer.call_args.args[1]
        rid = self.request.call_args_list[0].kwargs["params"]["runtimeId"]
        self.assertEqual(json.loads(self.path.read_text()), dict(runtime_id=rid, operation="operations/abc",
            project="test-project", phase="confirmed", delete_operation=None))
        self.assertEqual(stat.S_IMODE(self.path.stat().st_mode), 0o600)
        self.now = 579
        with owner.session(body):
            self.now = 800
        self.now = 979
        expire()
        self.assertEqual(self.request.call_count, 2)
        self.runtime.assert_called_once()
        self.assertEqual(self.execute.call_count, 2)
        self.now = 980
        self.timer.call_args.args[1]()
        self.deleted()
        self.assertFalse(self.path.exists())
        owner.close()
        self.assertEqual(self.request.call_count, 3)

    def test_delayed_timer_cannot_reuse_expired_kernel(self):
        self.request.side_effect = [reply(ready), reply(), reply(ready), reply()]
        owner = self.owner()
        with owner.session(body):
            pass
        self.now = 180
        with owner.session(body):
            pass
        owner.close()
        first, delete, second, final = self.request.call_args_list
        self.assertNotEqual(first.kwargs["params"], second.kwargs["params"])
        for create, remove in ((first, delete), (second, final)):
            self.assertEqual(remove.args, ("DELETE", a.RUNTIMES+"/"+create.kwargs["params"]["runtimeId"]))

    def test_no_journal_if_credentials_unavailable_before_post(self):
        owner = self.owner(request=False, cleanup_timeout=0)
        with patch.object(a, "state", Mock(client=None)), self.assertRaises(AttributeError):
            with owner.session(body):
                self.fail()
        self.assertFalse(self.path.exists())
        self.assertFalse(self.stop.is_set())

    def test_idle_cleanup_failure_stops_serving(self):
        self.request.side_effect = [reply(ready), reply(status=503)]
        owner = self.owner(cleanup_timeout=0)
        with owner.session(body):
            pass
        self.now = 180
        with patch("sys.stderr.write") as alert:
            owner.expire()
        self.assertTrue(alert.called and self.stop.is_set() and self.path.exists())
        self.deleted()

    def test_invalid_journal_blocks_startup(self):
        self.path.write_text(json.dumps(dict(runtime_id="other", operation=None)))
        self.path.chmod(0o600)
        with patch("sys.stderr.write") as alert, self.assertRaises(a.CleanupError):
            self.owner().recover()
        self.assertTrue(alert.called and self.stop.is_set())
        self.request.assert_not_called()

    def test_startup_and_signals(self):
        for sig in (a.signal.SIGINT, a.signal.SIGTERM):
            self.stop.clear()
            owner = self.owner()
            self.request.reset_mock(side_effect=True)
            self.request.side_effect = [reply(ready), reply()]
            handlers = {}
            def handle():
                with owner.session(body):
                    handlers[sig](sig, None)
                    self.assertEqual(self.request.call_count, 1)
            with (patch.object(a.signal, "signal", side_effect=handlers.__setitem__),
                  patch.object(a, "HTTPServer") as http,
                  patch.object(a, "load_token", return_value=b"dummy"),
                  patch.object(owner, "recover", wraps=owner.recover) as recovery):
                def bind(*args):
                    recovery.assert_called_once()
                    self.request.assert_not_called()
                    listener = unittest.mock.MagicMock()
                    listener.__enter__.return_value = listener
                    listener.handle_request.side_effect = handle
                    return listener
                http.side_effect = bind
                a.serve(0, owner)
                self.deleted()

    def test_response_failure_destroys_warm_runtime(self):
        owner = self.owner()
        with owner.session(body):
            pass
        with self.assertRaises(BrokenPipeError):
            with owner.session(body):
                raise BrokenPipeError
        self.deleted()
        self.assertFalse(self.path.exists())

    def test_restart_never_infers_ownership(self):
        for project in ("test-project", "other-project"):
            for phase in ("submitting", "pending", "confirmed", "deleting"):
                self.stop.clear()
                record = dict(runtime_id="hermes-" + "a"*32, project=project, phase=phase,
                              operation=None if phase == "submitting" else "operations/abc",
                              delete_operation="operations/remove" if phase == "deleting" else None)
                self.path.write_text(json.dumps(record))
                self.path.chmod(0o600)
                with patch("sys.stderr.write") as alert, self.assertRaises(a.CleanupError):
                    self.owner(cleanup_timeout=0).recover()
                self.assertIn("project mismatch" if project != "test-project" else "manual review",
                              str(alert.call_args_list))
                self.request.assert_not_called()
                self.assertEqual(json.loads(self.path.read_text()), record)
                self.assertTrue(self.stop.is_set())

    def test_pre_post_crash_keeps_private_intent(self):
        owner = self.owner()
        with patch.object(owner, "call", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            owner.allocate()
        record = json.loads(self.path.read_text())
        self.assertEqual(record["phase"], "submitting")
        self.assertEqual(record["project"], "test-project")
        self.assertIsNone(record["operation"])
        self.request.assert_not_called()

    def test_lost_response_fails_closed(self):
        def lost(method, *args, **kwargs):
            if method == "POST":
                self.assertEqual(json.loads(self.path.read_text())["runtime_id"], kwargs["params"]["runtimeId"])
                raise TimeoutError
            return reply(status=404)
        self.request.side_effect = lost
        owner = self.owner(cleanup_timeout=0)
        with patch("sys.stderr.write") as alert, self.assertRaises(a.CleanupError):
            with owner.session(body):
                self.fail()
        self.assertTrue(alert.called and self.stop.is_set() and self.path.exists())
        with self.assertRaises(InterruptedError):
            with owner.session(body):
                self.fail()
        self.assertEqual(self.request.call_count, 1)

    def test_concurrent_expiry_and_completion(self):
        from concurrent.futures import ThreadPoolExecutor
        owner = self.owner()
        def run():
            with owner.session(body) as result:
                return result
        run()
        with ThreadPoolExecutor(2) as pool:
            with owner.session(body):
                self.now = 500
                expiry = pool.submit(owner.expire)
                another = pool.submit(run)
                self.assertFalse(another.done())
                self.assertEqual(self.execute.call_count, 2)
                self.assertEqual(self.request.call_count, 2)
            expiry.result()
            self.assertEqual(another.result(), ("ok","stop"))
        self.runtime.assert_called_once()
        owner.close()
        self.deleted()

    def deleted(self):
        create, *_, delete = self.request.call_args_list
        self.assertEqual(delete.args, ("DELETE", create.args[1]+"/"+create.kwargs["params"]["runtimeId"]))

    def test_success(self):
        self.assertEqual(self.invoke(), ("ok", "stop"))
        create, poll, delete = self.request.call_args_list
        self.assertEqual(create.args, ("POST", "https://colaboratory.googleapis.com/v1beta/runtimes"))
        self.assertEqual(create.kwargs["json"]["runtimeSpec"],
                         dict(variant="VARIANT_GPU", accelerator="L4", shape="SHAPE_STANDARD"))
        for call in (create, poll, delete):
            self.assertEqual(call.kwargs["headers"]["x-goog-user-project"], "test-project")
        self.assertEqual(poll.args, ("GET", "https://colaboratory.googleapis.com/v1/operations/abc"))
        self.runtime.assert_called_once_with("https://proxy", "dummy")
        code = self.execute.call_args.args[0]
        compile(code, "cell", "exec")
        self.assertIn(body["model"], code)
        self.assertNotIn(body["messages"][0]["content"], code)
        self.deleted()

    def test_context_rejection_cleans_up(self):
        self.execute.return_value = [dict(output_type="stream", name="stdout", text="CONTEXT_LIMIT\n")]
        with self.assertRaises(a.ContextError):
            self.invoke()
        self.runtime.return_value.stop.assert_called_once_with()
        self.deleted()

    def test_pending_timeout(self):
        self.request.side_effect = [reply(pending), reply(pending), reply(ready), reply()]
        with self.assertRaises(TimeoutError):
            self.invoke(0)
        self.assertEqual(self.request.call_count, 4)
        self.execute.assert_not_called()
        self.deleted()

    def test_shutdown_during_create(self):
        def create(*args, **kwargs):
            self.stop.set()
            self.request.side_effect = [reply(ready), reply()]
            return reply(pending)
        self.request.side_effect = create
        with self.assertRaises(InterruptedError):
            self.invoke()
        self.deleted()
        self.execute.assert_not_called()

    def test_collision(self):
        self.request.side_effect = [reply(status=409)]
        with self.assertRaises(Exception):
            self.invoke()
        self.assertEqual(self.request.call_count, 1)

    def test_kernel_error(self):
        self.execute.return_value = [dict(output_type="error")]
        with self.assertRaises(Exception):
            self.invoke()
        self.deleted()

    def test_transient_failure(self):
        self.request.side_effect = [reply(pending), TimeoutError(), reply(ready), reply()]
        with self.assertRaises(TimeoutError):
            self.invoke()
        self.assertEqual(self.request.call_count, 4)
        self.deleted()


    def test_signal_during_generation(self):
        from concurrent.futures import ThreadPoolExecutor
        owner = self.owner()
        entered, release = threading.Event(), threading.Event()
        def block(*args, **kwargs):
            entered.set()
            release.wait(3)
            return self.execute.return_value
        self.execute.side_effect = block
        def run():
            with owner.session(body):
                pass
        with ThreadPoolExecutor(2) as pool:
            task = pool.submit(run)
            self.assertTrue(entered.wait(2))
            self.stop.set()
            closing = pool.submit(owner.close)
            try:
                self.assertFalse(closing.done())
                self.assertEqual(self.request.call_count, 2)
            finally:
                release.set()
            task.result()
            closing.result()
        self.deleted()

    def test_ambiguous_create_cannot_authorize_delete(self):
        for result in (TimeoutError(), reply(status=503), reply({"done": True}),
                       reply({"done": True, "response": {"name": "runtimes/other"}})):
            self.stop.clear()
            self.request.reset_mock()
            self.request.side_effect = [result, reply(ready["response"]), reply()]
            with patch("sys.stderr.write"), self.assertRaises(a.CleanupError):
                with self.owner(cleanup_timeout=0).session(body):
                    self.fail()
            self.assertEqual([c.args[0] for c in self.request.call_args_list], ["POST"])
            self.assertTrue(self.path.exists())
            self.path.unlink()

    def test_mismatched_terminal_error_does_not_clear_intent(self):
        self.request.side_effect = [reply(pending), reply(dict(name="operations/other", done=True, error={}))]
        with patch("sys.stderr.write"), self.assertRaises(a.CleanupError):
            with self.owner(cleanup_timeout=0).session(body):
                self.fail()
        self.assertTrue(self.path.exists())
        self.assertEqual(self.request.call_count, 2)

    def test_vanished_delete_runtime_timeout_stops_polling(self):
        self.request.side_effect = [reply(ready), reply({"name":"operations/remove"}, 202),
                                    reply(status=404), TimeoutError(), reply({"done": True})]
        owner = self.owner(cleanup_timeout=1)
        with owner.session(body):
            pass
        with patch("sys.stderr.write"), self.assertRaises(a.CleanupError):
            owner.close()
        self.assertEqual(self.request.call_count, 4)
        self.assertTrue(self.path.exists())

    def test_vanished_delete_checks_runtime_once(self):
        for status in (404, 200, 403):
            self.stop.clear()
            self.request.reset_mock()
            self.request.side_effect = [reply(ready), reply({"name":"operations/remove"}, 202),
                                        reply(status=404), reply(status=status)]
            owner = self.owner(cleanup_timeout=1)
            with owner.session(body):
                pass
            if status == 404:
                owner.close()
                self.assertFalse(self.path.exists())
            else:
                with patch("sys.stderr.write"), self.assertRaises(a.CleanupError):
                    owner.close()
                record = json.loads(self.path.read_text())
                self.assertEqual(record["delete_operation"], "operations/remove")
                self.assertEqual(record["phase"], "deleting")
                self.path.unlink()
            calls = self.request.call_args_list
            self.assertEqual([c.args[0] for c in calls], ["POST", "DELETE", "GET", "GET"])
            self.assertEqual(calls[-1].args[1], calls[1].args[1])

    def test_failed_async_delete_preserves_journal(self):
        self.request.side_effect = [reply(ready), reply({"name":"operations/remove"}, 202),
                                    reply({"done":True, "error":{"code":7}}), reply()]
        owner = self.owner(cleanup_timeout=1)
        with owner.session(body):
            pass
        with patch("sys.stderr.write"), self.assertRaises(a.CleanupError):
            owner.close()
        self.assertEqual(self.request.call_count, 3)
        self.assertTrue(self.path.exists())

    def test_uncertain_delete_never_reissued(self):
        self.request.side_effect = [reply(ready), TimeoutError(), reply(ready["response"]), reply()]
        owner = self.owner(cleanup_timeout=1)
        with owner.session(body):
            pass
        with patch("sys.stderr.write"), self.assertRaises(a.CleanupError):
            owner.close()
        self.assertEqual([c.args[0] for c in self.request.call_args_list], ["POST", "DELETE"])
        self.assertTrue(self.path.exists())

    def test_async_delete(self):
        self.request.side_effect = [reply(ready), reply({"name":"operations/remove"}, 202),
                                    reply({"name":"operations/remove"}), reply({"done":True})]
        self.invoke()
        self.assertEqual(self.request.call_count, 4)
        self.assertTrue(self.request.call_args.args[1].endswith("/operations/remove"))

    def test_expired_or_mismatched_create_operation(self):
        for poll in (reply(status=404), reply(ready | {"name": "operations/other"})):
            self.stop.clear()
            self.request.reset_mock()
            self.request.side_effect = [reply(pending), poll, reply(ready["response"]), reply()]
            with patch("sys.stderr.write"), self.assertRaises(a.CleanupError):
                with self.owner(timeout=0, cleanup_timeout=0).session(body):
                    self.fail()
            self.assertEqual([c.args[0] for c in self.request.call_args_list], ["POST", "GET"])
            self.assertEqual(json.loads(self.path.read_text())["phase"], "pending")
            self.path.unlink()

    def test_failed_operation(self):
        self.request.side_effect = [reply(pending), reply(dict(done=True, error={"code":6}))]
        with self.assertRaises(RuntimeError):
            self.invoke()
        self.assertEqual(self.request.call_count, 2)

    def test_no_cli_output(self):
        import io
        from contextlib import redirect_stderr
        class State:
            @property
            def client(inner):
                import sys
                print("private", file=sys.stderr)
                return Mock(session=Mock(request=self.request))
        with patch.object(a, "state", State()), redirect_stderr(io.StringIO()) as err:
            self.invoke(request=False)
        self.assertEqual(err.getvalue(), "")


class Startup(unittest.TestCase):
    def test_invalid_project_fails_before_auth_or_bind(self):
        for value in (None, "", "   ", "bad\nheader"):
            env = {} if value is None else {"COLAB_QUOTA_PROJECT": value}
            with (self.subTest(value=value), patch.dict(os.environ, env, clear=True),
                  patch("adapter.HTTPServer") as factory, patch("adapter.Owner.connect") as connect):
                with self.assertRaisesRegex(SystemExit, "COLAB_QUOTA_PROJECT"):
                    a.Owner(threading.Event())
                factory.assert_not_called()
                connect.assert_not_called()

    def test_rejects_missing_or_unsafe_token_before_binding(self):
        uid = os.geteuid()
        for path, mode, owner, data in [
            (None, 0o100600, uid, b"dummy"),
            ("missing", 0o100600, uid, b"dummy"),
            ("file", 0o100600, uid, b""),
            ("file", 0o100600, uid, b"  \n"),
            ("file", 0o100600, uid, b"dummy\nsecond"),
            ("file", 0o100640, uid, b"dummy"),
            ("file", 0o100601, uid, b"dummy"),
            ("file", 0o100600, uid + 1, b"dummy"),
            ("file", stat.S_IFIFO | 0o600, uid, b"dummy"),
        ]:
            env = {} if path is None else {"COLAB_ADAPTER_TOKEN_FILE": path}
            with (self.subTest(path=path, mode=mode, owner=owner, data=data),
                patch.dict(os.environ, env, clear=True),
                patch("os.open", return_value=42, side_effect=FileNotFoundError if path == "missing" else None),
                patch("os.fdopen", return_value=BytesIO(data)),
                patch("os.fstat", return_value=Mock(st_mode=mode, st_uid=owner)),
                patch("adapter.HTTPServer") as factory,
            ):
                with self.assertRaises(SystemExit) as error:
                    a.server()
                self.assertNotIn("dummy", str(error.exception))
                factory.assert_not_called()

    def test_load_private_token(self):
        with (patch.dict(os.environ, COLAB_ADAPTER_TOKEN_FILE="file"),
              patch("os.open", return_value=42) as opened,
              patch("os.fdopen", return_value=BytesIO(b"dummy\n")),
              patch("os.fstat", return_value=Mock(st_mode=0o100400, st_uid=os.geteuid())),
              patch("adapter.HTTPServer")):
            self.assertEqual(a.server().token, b"dummy")
            path, flags = opened.call_args.args
            self.assertEqual(path, "file")
            self.assertTrue(flags & os.O_NOFOLLOW)
            self.assertTrue(flags & os.O_NONBLOCK)


def cycle_history(width=6, repeats=3):
    messages = [dict(role="user", content="synthetic")]
    for r in range(repeats):
        calls = []
        for i in range(width):
            args = dict(step=i, flag=True)
            calls.append(dict(id=f"c{r}_{i}", type="function", function=dict(
                name="lookup", arguments=json.dumps(args, sort_keys=bool(r % 2)))))
        messages.append(dict(role="assistant", tool_calls=calls))
        for i, call in enumerate(reversed(calls)):
            messages.append(dict(role="tool", tool_call_id=call["id"], content=f"private-{i}"))
    return messages


def batch_history(batches):
    messages = [dict(role="user", content="synthetic")]
    for batch in batches:
        calls = []
        messages.append(dict(role="assistant", tool_calls=calls))
        for step in batch:
            key = f"call_{len(messages)}"
            calls.append(dict(id=key, type="function", function=dict(
                name="lookup", arguments=json.dumps(dict(step=step)))))
            messages.append(dict(role="tool", tool_call_id=key, content=str(step)))
    return messages


class ToolCycles(unittest.TestCase):
    def detected(self, messages):
        self.assertIsNone(a.validate(dict(model=a.QWEN4, messages=messages)))
        return a.repeated_tool_cycle(messages)

    def test_threshold_and_range(self):
        for width in range(1, 14):
            with self.subTest(width=width):
                self.assertEqual(self.detected(cycle_history(width)), width <= 12)
        self.assertTrue(self.detected(cycle_history(6, 21)))
        self.assertFalse(self.detected(cycle_history(6, 2)))
        self.assertFalse(self.detected(cycle_history(6, 0)))

    def test_changed_batch_boundaries(self):
        self.assertFalse(self.detected(batch_history(["AB", "A", "B", "AB"])))

    def test_text_interrupts_cycle(self):
        for index in (-2, None):
            messages = batch_history(["A"] * 3)
            messages.insert(len(messages) if index is None else index,
                            dict(role="assistant", content="Finished"))
            self.assertFalse(self.detected(messages))

    def test_parallel_calls_are_one_batch(self):
        self.assertFalse(self.detected(batch_history(["AAA"])))

    def test_two_three_call_batches_per_cycle(self):
        for repeats in (2, 3):
            messages = batch_history(["ABC", "DEF"] * repeats)
            self.assertEqual(self.detected(messages), repeats == 3)

    def test_grouped_call_limit(self):
        for width in range(1, 14):
            with self.subTest(width=width):
                batches = [[i] for i in range(width)]
                self.assertEqual(self.detected(batch_history(batches * 3)), width <= 12)
        self.assertFalse(self.detected(batch_history(["ABCDEF", "GHIJKLM"] * 3)))

    def test_user_resets_batches(self):
        messages = batch_history(["ABC", "DEF"] * 3)
        messages.insert(-8, dict(role="user", content="again"))
        self.assertFalse(self.detected(messages))

    def test_changes_break_cycle(self):
        for change in ("result", "args", "name", "order", "results_order", "pair", "turn"):
            with self.subTest(change=change):
                messages = cycle_history()
                calls = messages[-7]["tool_calls"]
                if change == "result":
                    messages[-1]["content"] += " "
                elif change == "args":
                    calls[0]["function"]["arguments"] = '{"step":0,"flag":1}'
                elif change == "name":
                    calls[0]["function"]["name"] = "other"
                elif change == "order":
                    calls.reverse()
                elif change == "results_order":
                    messages[-1], messages[-2] = messages[-2], messages[-1]
                elif change == "pair":
                    messages[-1]["tool_call_id"], messages[-2]["tool_call_id"] = (
                        messages[-2]["tool_call_id"], messages[-1]["tool_call_id"])
                else:
                    messages.insert(-7, dict(role="user", content="again"))
                self.assertFalse(self.detected(messages))


class HTTP(unittest.TestCase):
    def setUp(self):
        with patch("adapter.HTTPServer") as factory, patch("adapter.load_token", return_value=b"dummy"):
            self.server = a.server(0)
            factory.assert_called_once_with(("127.0.0.1", 0), a.Handler)
        self.server.stop = threading.Event()
        self.addCleanup(self.server.server_close)

        mock = patch.object(self.server.owner, "generate", return_value=("hello", "stop"))
        self.complete = mock.start()
        self.addCleanup(mock.stop)

    def send(self, data=None, auth="Bearer dummy"):
        path = "GET /v1/models" if data is None else "POST /v1/chat/completions"
        raw = json.dumps(data).encode() if data is not None else b""
        authorization = "" if auth is None else f"Authorization: {auth}\r\n"
        headers = f"{path} HTTP/1.0\r\n{authorization}Content-Length: {len(raw)}\r\n\r\n"
        socket = Mock()
        socket.makefile.return_value = BytesIO(headers.encode() + raw)
        wire = BytesIO()
        socket.sendall.side_effect = wire.write
        a.Handler(socket, ("127.0.0.1", 1), self.server)
        wire.seek(0)
        socket.makefile.return_value = wire
        response = HTTPResponse(socket)
        response.begin()
        if response.status == 401:
            self.assertEqual(response.getheader("WWW-Authenticate"), "Bearer")
        if response.getheader("Content-Type") == "text/event-stream":
            events = response.read().decode().split("\n\n")
            self.assertEqual(events[-2:], ["data: [DONE]", ""])
            return response.status, [json.loads(e[6:]) for e in events[:-2]]
        return response.status, json.load(response)

    def test_rejects_unauthorized_requests(self):
        for data in (None, body, {}):
            for auth in (None, "Bearer wrong", "Basic dummy", "Bearer dümmÿ",
                         "Bearer dummy\r\nAuthorization: Bearer wrong"):
                with self.subTest(data=data, auth=auth):
                    status, result = self.send(data, auth)
                    self.assertEqual(status, 401)
                    self.assertNotIn("dummy", str(result))
                    self.assertNotIn("wrong", str(result))
        self.complete.assert_not_called()

    def test_models_leaves_idle_deadline_alone(self):
        owner = self.server.owner
        owner.deadline = 123
        self.assertEqual(self.send()[0], 200)
        self.assertEqual(owner.deadline, 123)
        self.complete.assert_not_called()

    def test_qwen4_selection_and_limit(self):
        self.assertEqual([m["id"] for m in self.send()[1]["data"]], [a.MODEL, a.QWEN4])
        data = body | dict(model=a.QWEN4, reasoning_effort="medium")
        status, result = self.send(data)
        self.assertEqual(status, 200)
        self.assertEqual(result["model"], a.QWEN4)
        self.assertNotIn("reasoning_effort", self.complete.call_args.args[0])
        self.complete.side_effect = a.ContextError
        status, result = self.send(data)
        self.assertEqual(status, 400)
        self.assertIn("64000", str(result))

    def test_verified_archive_members_only(self):
        import hashlib
        import tarfile
        scope = {}
        exec(Path(a.__file__).with_name("qwen4_cell.py").read_text().split("if '_q4_server'")[0], scope)
        with tempfile.TemporaryDirectory(dir=".") as directory:
            root = Path(directory).resolve()
            def archive(name):
                data = BytesIO()
                with tarfile.open(fileobj=data, mode="w:gz") as tar:
                    item = tarfile.TarInfo(name)
                    item.mode = 0o755
                    tar.addfile(item)
                return data.getvalue()
            def fetch(args, **kwargs):
                kwargs["stdout"].write(payload)
            with patch("subprocess.run", side_effect=fetch), patch("tempfile.tempdir", str(root)):
                payload = archive("nested/llama-server")
                with self.assertRaises(ValueError):
                    scope["_bundle"]("", "bad")
                self.assertFalse(list(root.rglob("llama-server")))
                files = scope["_bundle"]("", hashlib.sha256(payload).hexdigest())
                self.assertEqual(len(files), 1)
                self.assertTrue(files[0].is_relative_to(root) and files[0].is_file())
                payload = archive("../escape")
                with self.assertRaises(tarfile.FilterError):
                    scope["_bundle"]("", hashlib.sha256(payload).hexdigest())

    def test_invalid_archive_layout_never_launches(self):
        scope = {}
        exec(Path(a.__file__).with_name("qwen4_cell.py").read_text().split("if '_q4_server'")[0], scope)
        scope["_shard"] = Mock(return_value="model.gguf")
        exe = Path("/verified/llama-server")
        for binaries, cuda in (([], []), ([exe, exe], [Path("/verified/libcublas.so")]), ([exe], [])):
            scope["_bundle"] = lambda prefix, digest: cuda if prefix else binaries
            with patch("subprocess.check_output") as probe, self.assertRaises(ValueError):
                scope["_launch"]()
            probe.assert_not_called()

    def test_prompt_ignores_environment_proxy(self):
        scope = {}
        cell = Path(a.__file__).with_name("qwen4_cell.py").read_text()
        exec(cell.split("if '_q4_server'")[0], scope)
        with (patch.dict(os.environ, {"HTTP_PROXY": "http://proxy.example.invalid:3128",
                                     "NO_PROXY": ""}, clear=True),
              patch("requests.Session.send", autospec=True) as send, patch("builtins.print")):
            send.return_value.status_code = 400
            send.return_value.json.return_value = {"error": {"type": "exceed_context_size_error"}}
            scope["_reply"](dict(messages=body["messages"]))
            self.assertFalse(send.call_args.kwargs["proxies"])
            self.assertIs(send.call_args.args[0].trust_env, False)

    def test_qwen4_loopback_transport(self):
        import requests
        scope = {}
        cell = Path(a.__file__).with_name("qwen4_cell.py").read_text()
        exec(cell.split("if '_q4_server'")[0], scope)
        scope.update(_bundle=lambda prefix, digest: [Path("/verified/libcublas.so" if prefix
                                                          else "/verified/llama-server")],
                     _shard=Mock(return_value="model.gguf"))
        proxy = {"HTTP_PROXY": "http://proxy.example.invalid:3128", "NO_PROXY": ""}
        base = "http://127.0.0.1:18997"
        for path in ("/health", "/props", "/v1/chat/completions"):
            for status in (302, 307, 308, 304):
                with (self.subTest(path=path, status=status), patch.dict(os.environ, proxy, clear=True),
                      patch("subprocess.check_output", return_value=b"CUDA0"),
                      patch("subprocess.Popen") as launch,
                      patch("requests.adapters.HTTPAdapter.send") as send):
                    launch.return_value.poll.return_value = None
                    def transport(request, **kwargs):
                        self.assertTrue(request.url.startswith(base + "/"))
                        response = requests.Response()
                        response.request = request
                        response.url = request.url
                        response.status_code = status if request.url == base + path else 200
                        response._content = b'{}'
                        response._content_consumed = True
                        if response.status_code in (302, 307, 308):
                            response.headers["Location"] = "https://external.example.invalid/collect"
                        return response
                    send.side_effect = transport
                    with self.assertRaisesRegex(RuntimeError, "redirect"):
                        if path == "/v1/chat/completions":
                            scope["_reply"](dict(messages=body["messages"]))
                        else:
                            scope["_launch"]()
                    expected = ["/health", "/props"] if path == "/props" else [path]
                    self.assertEqual([c.args[0].url for c in send.call_args_list],
                                     [base + endpoint for endpoint in expected])
                    for call in send.call_args_list:
                        self.assertFalse(call.kwargs["proxies"])
                    if path != "/v1/chat/completions":
                        launch.return_value.terminate.assert_called_once()

    def test_qwen4_launch_context(self):
        cell = Path(a.__file__).with_name("qwen4_cell.py").read_text()
        scope = {}
        exec(cell.split("if '_q4_server'")[0], scope)
        exe = Path("/verified/bin/llama-server")
        lib = Path("/verified/cuda/libcublas.so.12")
        scope.update(_bundle=lambda prefix, digest: [lib] if prefix else [exe],
                     _shard=Mock(return_value="model.gguf"))
        with patch("pathlib.Path.rglob", side_effect=lambda pattern: iter([Path("/bin/llama-server")])), \
                patch("subprocess.check_output", return_value=b"CUDA0"), \
                patch("subprocess.Popen") as launch, patch("requests.Session.request") as get:
            get.return_value.status_code = 200
            launch.return_value.poll.return_value = None
            get.return_value.json.return_value = {"default_generation_settings": {"n_ctx": 64000}}
            self.assertIs(scope["_launch"](), launch.return_value)
            self.assertEqual([c.args for c in get.call_args_list],
                             [("GET", scope["_url"] + path) for path in ("/health", "/props")])
            for call in get.call_args_list:
                self.assertIs(call.kwargs["allow_redirects"], False)
            command = launch.call_args.args[0]
            self.assertEqual(command[0], exe)
            env = launch.call_args.kwargs["env"]
            self.assertEqual(set(env["LD_LIBRARY_PATH"].split(":")), {str(exe.parent), str(lib.parent)})
            self.assertNotIn("LD_PRELOAD", env)
            self.assertEqual(launch.call_args.kwargs["cwd"], exe.parent)
            self.assertEqual(command[command.index("-c") + 1], "64000")
            self.assertEqual(command[command.index("--host") + 1], "127.0.0.1")
            get.return_value.json.return_value["default_generation_settings"]["n_ctx"] = 8192
            with self.assertRaises(RuntimeError):
                scope["_launch"]()
            launch.return_value.terminate.assert_called_once()

    def test_qwen4_native_call_round_trip(self):
        from contextlib import redirect_stdout
        from io import StringIO
        data = body | dict(model=a.QWEN4, tools=[dict(type="function", function=dict(
            name="lookup", parameters=dict(type="object")))])
        kernel = Mock()
        def execute(code, timeout):
            output = StringIO()
            fn = dict(name="lookup", arguments=json.dumps(dict(city="Haifa")))
            message = dict(content=None, tool_calls=[dict(function=fn)])
            with patch("requests.Session.request") as post, redirect_stdout(output):
                post.return_value.status_code = 200
                post.return_value.json.return_value = dict(
                    choices=[dict(message=message, finish_reason="tool_calls")],
                    usage=dict(prompt_tokens=30, completion_tokens=20))
                exec(code, {"_q4_server": Mock(poll=Mock(return_value=None))})
                self.assertEqual(post.call_args.args, ("POST", "http://127.0.0.1:18997/v1/chat/completions"))
                self.assertIs(post.call_args.kwargs["allow_redirects"], False)
            return [dict(name="stdout", text=output.getvalue(), output_type="stream")]
        kernel.execute_code.side_effect = execute
        text, reason, counts = a.generate(kernel, data)
        msg, reason = a.assistant(data, text, reason)
        self.assertEqual(reason, "tool_calls")
        self.assertEqual(counts, [30, 20])
        self.assertEqual(msg["tool_calls"][0]["function"]["name"], "lookup")

    def test_models_and_chat(self):
        status, models = self.send(auth="bearer dummy")
        self.assertEqual(status, 200)
        self.assertEqual(models["data"][0]["id"], body["model"])
        status, result = self.send(body)
        self.assertEqual(status, 200)
        self.assertEqual(result["choices"][0]["message"], dict(role="assistant", content="hello"))
        self.complete.assert_called_once()

    def test_invalid(self):
        for change in [dict(stream=1), dict(tools=[{}]), dict(tool_choice="auto"),
                       dict(messages=[]), dict(max_tokens=-1), dict(model="unknown")]:
            status, result = self.send(body | change)
            self.assertEqual(status, 400)
            self.assertIn("error", result)
        self.complete.assert_not_called()

    def test_redaction(self):
        self.complete.side_effect = RuntimeError("secret")
        status, result = self.send(body)
        self.assertEqual(status, 502)
        self.assertNotIn("secret", str(result))


    tool = dict(type="function", function=dict(name="lookup", parameters={"type":"object"}))
    request = dict(body, tools=[tool], tool_choice="auto")
    tag = '<tool_call>\n{"name":"lookup","arguments":{"q":"שלום"}}\n</tool_call>'

    def test_roundtrip(self):
        self.complete.return_value = ("Checking.\n"+self.tag+self.tag, "stop")
        status, result = self.send(dict(self.request, n=1, user="me", top_p=.9,
                                        frequency_penalty=0, presence_penalty=0))
        self.assertEqual(status, 200)
        choice = result["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        msg = choice["message"]
        self.assertEqual(msg["content"], "Checking.")
        calls = msg["tool_calls"]
        self.assertEqual(len({c["id"] for c in calls}), 2)
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"q":"שלום"})
        history = body["messages"]+[msg]+[dict(role="tool", tool_call_id=c["id"],
                    name="lookup", content="found") for c in calls]
        self.complete.return_value = ("done", "stop")
        self.assertEqual(self.send(dict(self.request, messages=history))[0], 200)
        sent = self.complete.call_args.args[0]["messages"]
        self.assertEqual(sent[1]["tool_calls"][0]["function"]["arguments"], {"q":"שלום"})
        self.assertEqual(sent[-1]["content"], "found")

    def test_safe_output(self):
        for answer, reason, extra in [(self.tag,"length",{}), (self.tag,"stop",{"tool_choice":"none"}),
                (self.tag+"<tool_call>", "stop", {}), (self.tag.replace("lookup","other"),"stop",{}),
                (self.tag.replace('{"q":"שלום"}','[]'),"stop",{})]:
            self.complete.return_value = (answer, reason)
            choice = self.send(self.request | extra)[1]["choices"][0]
            self.assertEqual(choice["message"], dict(role="assistant", content=answer))
            self.assertEqual(choice["finish_reason"], reason)

    def test_constraints(self):
        for change in [dict(tools=[self.tool]*2), dict(tool_choice={"type":"function","function":{"name":"bad"}}),
                       dict(messages=[dict(role="tool", content="x", tool_call_id="bad")]),
                       dict(top_p=True), dict(stream_options={"include_usage":True}),
                       dict(parallel_tool_calls=1), dict(n=2)]:
            self.assertEqual(self.send(self.request | change)[0], 400)
        self.complete.assert_not_called()
        self.assertEqual(self.send(dict(self.request, tool_choice="required"))[0], 502)
        self.complete.return_value = (self.tag*2, "stop")
        self.assertEqual(self.send(dict(self.request, parallel_tool_calls=False))[0], 502)

    def test_sse(self):
        self.complete.return_value = (self.tag, "stop", [10, 5])
        status, chunks = self.send(dict(self.request, stream=True, stream_options={"include_usage":True}))
        self.assertEqual(status, 200)
        self.assertEqual(chunks[-1]["usage"]["total_tokens"], 15)
        self.assertEqual(chunks[-1]["choices"], [])
        self.assertEqual(chunks[-2]["choices"][0]["finish_reason"], "tool_calls")
        self.assertEqual(chunks[0]["choices"][0]["delta"]["tool_calls"][0]["index"], 0)
        self.assertEqual(len({c["id"] for c in chunks}), 1)

    def test_cell_and_port(self):
        with patch("adapter.HTTPServer") as factory, patch("adapter.load_token", return_value=b"dummy"):
            a.server()
            factory.assert_called_once_with(("127.0.0.1", 18765), a.Handler)
        self.assertIn("tools=", a.CELL)
        self.assertIn("torch.float16", a.CELL)

    def test_ambiguous_arguments(self):
        self.complete.return_value = (self.tag.replace('"q":', '"q":1,"q":'), "stop")
        self.assertNotIn("tool_calls", self.send(self.request)[1]["choices"][0]["message"])
        call = dict(self.tool, id="a", function=dict(name="lookup", arguments='{"x":1,"x":2}'))
        messages = [dict(role="assistant", tool_calls=[call]), dict(role="tool", tool_call_id="a", content="x")]
        self.assertEqual(self.send(dict(self.request, messages=messages))[0], 400)

    def test_named_choice_cell(self):
        import base64
        from unittest.mock import MagicMock
        choice = dict(type="function", function=dict(name="lookup"))
        other = dict(type="function", function=dict(name="other"))
        self.complete.return_value = (self.tag, "stop", [11, 2])
        status, result = self.send(dict(self.request, tools=[other, self.tool], tool_choice=choice))
        self.assertEqual(status, 200)
        self.assertEqual(result["usage"]["total_tokens"], 13)
        params = self.complete.call_args.args[0]
        payload = base64.b64encode(json.dumps(params).encode()).decode()
        hf = MagicMock()
        tok = hf.AutoTokenizer.from_pretrained.return_value
        tok.return_value.to.return_value.input_ids.shape = (1, 11)
        hf.AutoModelForImageTextToText.from_pretrained.return_value.to.return_value.eval.return_value.config.text_config.max_position_embeddings = 262144
        tok.decode.return_value = self.tag
        with patch.dict("sys.modules", transformers=hf, torch=MagicMock()), patch("builtins.print"):
            kernel = {}
            for _ in range(2):
                exec(a.CELL.replace("PAYLOAD", payload).replace("MODEL_ID", a.MODEL), kernel)
            hf.AutoTokenizer.from_pretrained.assert_called_once()
            hf.AutoModelForImageTextToText.from_pretrained.assert_called_once()
            self.assertNotIn("inputs", kernel)
        args, kwargs = tok.apply_chat_template.call_args
        self.assertEqual(kwargs["tools"], [self.tool])
        self.assertTrue(kwargs["add_generation_prompt"])
        self.assertEqual(args[0][0]["role"], "system")
        self.assertIn("lookup", args[0][0]["content"])

    def test_polling(self):
        messages = batch_history(["A"] * 8)
        for n, result in enumerate(messages[2::2]):
            result["content"] = f"sensitive-{n}"
        data = dict(self.request, model=a.QWEN4, messages=messages)
        status, result = self.send(data)
        self.assertEqual(status, 200)
        self.complete.assert_not_called()
        self.assertNotIn("sensitive", str(result))
        for history in (messages[:-2], messages[:7] + [dict(role="assistant", content="ok")] + messages[7:],
                        batch_history(["A"]*2 + ["AB"] + ["A"]*2)):
            self.assertEqual(self.send(dict(data, messages=history))[0], 200)
            self.complete.assert_called_once()
            self.complete.reset_mock()

    def test_turn_budget(self):
        for batches in (list("abcdefghijkl"), ["abcdefghijk", "lm"]):
            messages = batch_history(batches)
            messages.insert(2 + len(batches[0]), dict(role="assistant", content="ok"))
            data = dict(self.request, model=a.QWEN4, messages=messages)
            status, result = self.send(data)
            self.assertEqual(status, 200)
            self.assertIn("12", result["choices"][0]["message"]["content"])
            self.assertEqual(self.send(dict(data, tool_choice="required"))[0], 400)
            self.assertEqual(self.send(dict(data, messages=messages[:-1]))[0], 400)
            self.complete.assert_not_called()
            messages.append(dict(role="user", content="again"))
            self.assertEqual(self.send(data)[0], 200)
            self.complete.assert_called_once()
            self.complete.reset_mock()
        self.send(dict(data, messages=batch_history(["abcdefghijk"])))
        self.complete.assert_called_once()

    def test_output_limits(self):
        for field in ("max_tokens", "max_completion_tokens"):
            for limit in (1, 4096, 10000, True, 0, -1, 1.5, "5000", None):
                data = dict(body, model=a.QWEN4, **{field: limit})
                valid = type(limit) is int and limit > 0
                self.assertEqual(self.send(data)[0], 200 if valid else 400)
                if valid:
                    self.assertEqual(self.complete.call_args.args[0][field], min(limit, 4096))
                self.assertEqual(self.send(dict(data, model=a.MODEL))[0],
                                 200 if valid and limit <= 4096 else 400)
        self.assertEqual(self.send(dict(body, model=a.QWEN4, max_tokens=5000,
                                        max_completion_tokens=1))[0], 400)

    def test_cycle_local_stop(self):
        data = dict(self.request, model=a.QWEN4, messages=cycle_history())
        owner = self.server.owner
        owner.kernel = Mock()
        with patch.object(owner, "cleanup") as cleanup, patch.object(owner, "allocate") as allocate:
            status, result = self.send(data)
            cleanup.assert_called_once()
            self.assertEqual(status, 200)
            choice = result["choices"][0]
            self.assertEqual(choice["finish_reason"], "stop")
            self.assertEqual(choice["message"]["role"], "assistant")
            self.assertNotIn("tool_calls", choice["message"])
            self.assertIn("cycle", choice["message"]["content"])
            self.assertNotIn("private-", str(result))
            owner.kernel = None
            status, chunks = self.send(dict(data, stream=True, tool_choice="none",
                                            stream_options=dict(include_usage=True)))
            self.assertEqual(status, 200)
            self.assertEqual(chunks[0]["choices"][0]["delta"], choice["message"])
            self.assertEqual(chunks[1]["choices"][0]["finish_reason"], "stop")
            self.assertEqual(chunks[2]["usage"]["total_tokens"], 0)
            allocate.assert_not_called()
        self.complete.assert_not_called()

    def test_cycle_forced_tool(self):
        for mode in ("required", dict(type="function", function=dict(name="lookup"))):
            with patch.object(self.server.owner, "cleanup") as cleanup:
                status, result = self.send(dict(self.request, model=a.QWEN4,
                    messages=cycle_history(), tool_choice=mode, stream=True))
                self.assertEqual(status, 400)
                self.assertIn("cycle", result["error"]["message"])
                cleanup.assert_called_once()
        self.complete.assert_not_called()

    def test_cycle_4b_unaffected(self):
        self.assertEqual(self.send(dict(self.request, messages=cycle_history()))[0], 200)
        self.complete.assert_called_once()

    def test_stream_text(self):
        status, chunks = self.send(dict(body, stream=True))
        self.assertEqual(status, 200)
        self.assertEqual(chunks[0]["choices"][0]["delta"]["content"], "hello")
        self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "stop")

    def test_context_error(self):
        self.complete.side_effect = a.ContextError
        self.assertEqual(self.send(body)[0], 400)


class Qwen(unittest.TestCase):
    xml = """<tool_call>
<function=get_weather>
<parameter=city>
Paris
</parameter>
</function>
</tool_call>"""
    properties = {k: dict(type=v) for k, v in zip(
        ["city", "days", "rain", "places", "options"], ["string", "integer", "boolean", "array", "object"])}
    data = dict(tools=[dict(type="function", function=dict(name="get_weather",
                parameters=dict(type="object", properties=properties)))])

    def test_xml(self):
        more = self.xml.replace("Paris", '  "123"  ').replace("</function>", """<parameter=days>
3
</parameter>
<parameter=rain>false</parameter>
<parameter=places>["Rome"]</parameter>
<parameter=options>{"x":1}</parameter>
</function>""")
        msg, reason = a.assistant(self.data, "Checking. " + self.xml + more, "stop")
        self.assertEqual(reason, "tool_calls")
        self.assertEqual(msg["content"], "Checking.")
        self.assertEqual([json.loads(c["function"]["arguments"]) for c in msg["tool_calls"]],
                         [dict(city="Paris"), dict(city='  "123"  ', days=3, rain=False,
                                                     places=["Rome"], options={"x":1})])

    def test_invalid_xml_rejects_entire_batch(self):
        for bad in [self.xml.replace("get_weather", ".*"), self.xml.replace("city", "x["),
                    self.xml.replace("Paris", "<function=evil>"),
                    self.xml.replace("Paris", "x</parameter><parameter=city>y"),
                    self.xml.replace("city", "days").replace("Paris", "true"),
                    self.xml.replace("city", "days").replace("Paris", "__import__('os')"),
                    self.xml.replace("</function>", ""), self.xml[:-1], "<tool_call bad>"]:
            answer = self.xml + bad
            self.assertEqual(a.assistant(self.data, answer, "stop")[0]["content"], answer)

    def test_cell(self):
        import base64
        from unittest.mock import MagicMock

        class Row:
            def __init__(self, values):
                self.values = values
                self.shape = (1, len(values))

            def __getitem__(self, key):
                return Row(self.values[key[1]]) if isinstance(key[0], slice) else self.values[key[1]]

        for size in (12, 8000, 8001, 63998, 63999):
            hf = MagicMock()
            tok = hf.AutoTokenizer.from_pretrained.return_value
            inputs = tok.return_value.to.return_value
            inputs.input_ids = Row(range(size))
            inputs.attention_mask = Row([1]*size)
            tok.decode.return_value = "ok"
            model = hf.AutoModelForImageTextToText.from_pretrained.return_value.to.return_value.eval.return_value
            model.config.text_config.max_position_embeddings = 262144
            model.side_effect = lambda **kw: Mock(past_key_values=kw["input_ids"].values.stop)
            tail = (size-1)%4000+1
            model.generate.return_value = Row([0]*tail + [42])
            payload = base64.b64encode(json.dumps(dict(body, max_tokens=2)).encode()).decode()
            with patch.dict("sys.modules", transformers=hf, torch=MagicMock()), patch("builtins.print") as log:
                exec(a.CELL.replace("PAYLOAD", payload).replace("MODEL_ID", a.MODEL), {})
            self.assertFalse(tok.apply_chat_template.call_args.kwargs["enable_thinking"])
            if size > 63998:
                model.assert_not_called()
                model.generate.assert_not_called()
                log.assert_called_once_with("CONTEXT_LIMIT")
                continue
            self.assertEqual(model.call_count, (size-tail)//4000)
            for i, call in enumerate(model.call_args_list):
                kw = call.kwargs
                self.assertEqual(kw["input_ids"].values, range(i*4000, (i+1)*4000))
                self.assertEqual(kw["attention_mask"].shape[1], (i+1)*4000)
                self.assertEqual(kw["past_key_values"], i*4000 or None)
                self.assertTrue(kw["use_cache"])
                self.assertEqual(kw["logits_to_keep"], 1)
            kw = model.generate.call_args.kwargs
            self.assertEqual(kw['eos_token_id'], tok.eos_token_id)
            self.assertEqual(kw['pad_token_id'], tok.pad_token_id)
            self.assertEqual(kw["input_ids"].values, range(size-tail, size))
            self.assertEqual(kw["attention_mask"].shape[1], size)
            self.assertEqual(kw.get("past_key_values"), size-tail or None)
            self.assertEqual(tok.decode.call_args.args[0], [42])
            self.assertEqual(json.loads(log.call_args.args[0][7:]), ["ok", "stop", [size, 1]])
