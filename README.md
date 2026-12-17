# Qwen on Colab for Hermes

A single-user, loopback-only bridge from OpenAI-style Chat Completions to a remote Google Colab L4 runtime. The first valid chat request can start **billable GPU use**. Listing models requires authentication and allocates no GPU.

**Check permission before running.** Using [Google’s official Colab CLI](https://github.com/googlecolab/google-colab-cli) does not guarantee that Colab permits this workflow. Review the [Colab FAQ and restrictions](https://research.google.com/colaboratory/faq.html), current terms, plan and organization policies, especially limits on remote control, web services and bypassing the notebook UI. Only proceed if permitted.

## Install and test offline after installation

Use Linux, Python 3.12 with venv, Bash and a private writable checkout. Keep the three Python files together. Run from the checkout root. The adapter imports CLI internals, so install the pinned CLI in the same environment.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -v
colab --help
```

Tests mock cloud access, Jupyter and the listener. They require no account, token, GPU or project.

## Configure Google access

Use a Google account eligible for L4 in Colab with sufficient compute units or paid access. Check your plan and costs first. GPU availability, quotas, session duration and API access vary. A quota project alone grants no GPU entitlement.

Supply an existing Google Cloud project ID. Enable the Colaboratory API and grant the Colab login permission to consume services on that project (`serviceusage.services.use`, included in Service Usage Consumer). Have an administrator enable the service if needed. With the [Google Cloud CLI](https://cloud.google.com/sdk/docs/install) installed and permission to enable APIs, run these commands in the activated shell.

```bash
read -r -p 'Google Cloud project ID: ' COLAB_QUOTA_PROJECT
export COLAB_QUOTA_PROJECT
gcloud auth login
gcloud services enable colaboratory.googleapis.com --project="$COLAB_QUOTA_PROJECT"
```

The adapter sends the required project ID in `x-goog-user-project`. It uses the Colab CLI’s own default OAuth login, separate from gcloud. Unlock your OS keyring and complete the browser flow in advance. This initializes the same CLI client without creating a VM.

```bash
python -c 'from colab_cli.common import state; state.use_public_api = True; client = state.client'
```

Resolve any keyring warnings before starting. The adapter suppresses CLI sign-in output. Keep OAuth credentials private. The CLI command `colab auth` is for authenticating inside a VM.

## Create a local key and start

Generate once outside the checkout. The command uses exclusive creation to protect an existing key. Set the same two exported variables again in future adapter shells.

```bash
export COLAB_ADAPTER_TOKEN_FILE="${XDG_CONFIG_HOME:-$HOME/.config}/colab-qwen/bearer"
(
  umask 077
  mkdir -p "$(dirname "$COLAB_ADAPTER_TOKEN_FILE")" &&
  python -c 'import os, secrets; open(os.environ["COLAB_ADAPTER_TOKEN_FILE"], "x").write(secrets.token_urlsafe(32) + "\n")'
)
python adapter.py
```

Use a regular file you own, mode 600, with one token and no symlink. Keep HTTP on `127.0.0.1:18765`. Never forward, tunnel, publish or proxy this port. Local processes with the token can spend compute. Avoid shell tracing, shared accounts and logging headers. Restart both clients and server after rotating a compromised key.

**Remote privacy** — prompts, history, system instructions, tool definitions and tool results travel to a remote Jupyter kernel as executable cell input. Base64 is reversible. Treat kernel history, outputs and runtime storage as sensitive. Keep secrets and private files out of requests. Review Hermes tool permissions and inspect tool calls before execution. Use a clean, trusted runtime.

## Connect Hermes Agent

In a second Bash terminal on the same machine, with Hermes installed, run the following. The authenticated check should return both model IDs. It checks local access only.

```bash
export COLAB_ADAPTER_TOKEN_FILE="${XDG_CONFIG_HOME:-$HOME/.config}/colab-qwen/bearer"
export COLAB_QWEN_KEY="$(cat "$COLAB_ADAPTER_TOKEN_FILE")"
printf 'Authorization: Bearer %s\n' "$COLAB_QWEN_KEY" |
  curl --noproxy '*' -fsS -H @- http://127.0.0.1:18765/v1/models
```

Merge these fields into the active Hermes profile’s `config.yaml`. Keep the secret in the environment. Remove conflicting inline keys or endpoint overrides for this configuration.

```yaml
model:
  provider: custom
  base_url: http://127.0.0.1:18765/v1
  api_mode: chat_completions
  key_env: COLAB_QWEN_KEY
  default: Qwen4-35B-A3B
  context_length: 64000
```

Launch `hermes` from that second shell. To use the smaller model, change `default` to `Qwen/Qwen3.5-4B` and restart Hermes. Disable extra reasoning parameters for the smaller model. Allow several minutes for cold starts.

Specify either `max_tokens` or `max_completion_tokens` as a positive integer (default 256). Qwen4 caps larger requests at 4,096 output tokens before checking context size. The smaller model rejects requests above 4,096. Both reject invalid values or specifying both fields.

### Repeated tool calls in Qwen4

The adapter stops a Qwen4 turn when it detects a sequence of 1–12 tool calls
completed three times in a row in the current user turn, with identical arguments
and results in the same order. Each repeat must group the calls into the same
assistant responses. Three identical calls in one response count as one batch.
A text-only assistant reply or a new user turn resets detection.

Qwen4 also stops after eight consecutive single-call responses with the same
function and arguments, even when results change. A parallel batch or text-only
reply breaks this streak.

After 12 completed calls since the latest user message, Qwen4 stops even if
every call was different. Text-only replies do not reset this count. A new
user message resets all three guards. Counts come from the supplied history.
A parallel batch can take the total above 12 before the next request.

These checks run after tools have executed and cannot undo side effects.
Keep approvals for sensitive actions. On a stop the adapter cleans up the runtime
and returns a fixed local explanation with zero token usage. A forced tool
choice instead gets HTTP 400. Unconfirmed cleanup still returns HTTP 503.

## Costs and cleanup

The synchronous server uses a shared 540-second main-thread deadline for Jupyter
startup and code execution, including collecting outputs. Runtime allocation and
cleanup are separate, so a request can take longer. An existing timer, blocked
or pending alarm, or unavailable Python signal handler prevents execution.
A timeout returns HTTP 504 if cleanup succeeds. Python signal delivery can be
delayed by native code. Calls from worker threads lack this alarm.

- The adapter requests a standard L4. Compute units can accrue during downloads, generation and idle time. Check Colab’s current rate and monitor active sessions.
- After a successful request finishes, the adapter schedules deletion after **180 idle seconds**. Another request can reuse the runtime and reset the timer. Switching away in Hermes sends no shutdown signal. A request for the other supported model causes cleanup before a fresh allocation.
- Stop with Ctrl+C and wait for cleanup. Errors and normal shutdown trigger best-effort deletion. A timeout, network failure, forced exit, crash or power loss can leave a billable runtime running. No timer runs while the adapter is down.
- Keep the private mode-600 `.colab-runtime.json` and temporary copies out of Git. The journal records the quota project, requested runtime ID, phase and available operation names. These are operational metadata. It contains no OAuth or connection token. Never publish it.

### When cleanup is uncertain

Deletion authority lasts only in the allocating process, using its original CLI session. The adapter requires a successful create response from its POST or the corresponding completed operation. An observed runtime with a matching name cannot establish ownership. A lost POST response or expired create operation can leave a running GPU that the adapter refuses to delete.

After an uncertain DELETE, the adapter won't send a second DELETE. If a delete operation disappears with HTTP 404, the adapter checks the runtime once. A second 404 is treated as absence in that session after a confirmed create and submitted deletion. A visible runtime, failed lookup or failed operation requires manual review. This assumes stable credentials and truthful API responses. There is no atomic generation check on DELETE. External deletion and recreation under the same ID could target a replacement. Do not change accounts, reuse IDs or manage the same runtime concurrently.

**Any existing journal blocks startup before cloud access**, even with the same project. A quota project can be shared and the adapter has no reliable account binding across restarts. Old, damaged and mismatched records also require review. Restarting alone cannot clear them.

1. Stop the adapter and leave the journal in place. Privately record its fields, the original account and the incident time. Confirm the original quota project and login independently. Avoid sending tokens or raw logs to support.
2. Check Colab's active sessions and any available operation history for that account. Correlate creation records, operation results and timestamps. Terminate only a runtime you can independently establish was created by this adapter. Verify termination and check compute usage. If uncertain, contact Colab support or the project administrator.
3. The `submitting` phase is durable **before** POST. A crash before sending and a crash after sending but before recording the response can leave identical records. `pending` records an operation, `confirmed` records success, and `deleting` may precede the actual DELETE. The last write can lag the remote state. An early 404, an empty session list or a fixed waiting period cannot rule out a late allocation. Recheck until the operation is conclusively settled. If independent evidence proves the request never left the machine, no remote cleanup is needed.
4. Only after establishing that no create can still finish and no owned runtime remains, move the journal to a private backup **outside the checkout** with the adapter stopped, then restart. Preserve the backup for follow-up. If evidence is insufficient, leave startup blocked and escalate. There is no guaranteed automatic resolution for an ambiguous pre-POST crash.

### Remote binary trust

The Qwen4 cell verifies each archive against its pinned SHA-256 before extracting it with Python's tar data filter into a fresh private directory. It selects one server from the binary archive and builds the library search path from extracted members only. Neither the notebook working tree nor inherited loader variables supply search paths. The system loader, standard libraries, GPU driver, Python environment, download tools and kernel still have to be trusted. A compromised kernel can tamper with files after verification. Archive hashes do not authenticate the model weights or make third-party code safe. Use a fresh runtime with Python 3.12 or a compatible tar data filter. Temporary extraction directories remain on the remote VM until removed or the VM is released.

## What has been tested

The new tool guards, output cap and Jupyter deadline were tested offline with
synthetic histories and mocked runtimes. The GPU results below are from earlier
runs and do not verify these changes.

- `Qwen4-35B-A3B` downloads three Q4_K_M GGUF shards from ggml-org on Hugging Face and SHA-256-checked llama.cpp b13385 and CUDA archives from GitHub. It runs llama-server on remote loopback with one slot. **64,000 tokens were allocated. The reported GPU test reached 10,878 tokens.** Full-window generation remains unverified.
- `Qwen/Qwen3.5-4B` downloads Hugging Face weights and uses FP16 PyTorch, Transformers and chunked prefill. Its 64,000-token cap also depends on model configuration and available memory.
- Fresh runtimes may repeat multi-gigabyte downloads. The remote image must supply compatible NVIDIA drivers, CUDA and Python packages including requests, huggingface_hub, torch and transformers, plus curl. Image changes, downloads, memory limits or timeouts can break inference.
- A GPU test demonstrates a temporary Colab session. It establishes neither permanent desktop operation nor unattended reliability. The desktop must stay awake, connected and running the adapter. No local GPU is required.
- `POST /v1/chat/completions` supports a text-only subset, one request at a time, up to 1 MiB. Budget for the rendered prompt, tools and requested output together. Output defaults to 256 tokens. Streaming is buffered until generation completes, so clients receive no live token progress.
