# Security policy

## Supported versions

Security fixes land on `develop` and are released from `main`. Only the
latest minor release receives fixes while the project is `0.x`.

## Reporting a vulnerability

**Do not open a public issue.** Use GitHub's private vulnerability reporting
(*Security → Report a vulnerability*) on
[Rodas-Industries/rai-engine](https://github.com/Rodas-Industries/rai-engine/security/advisories/new).
Include the version/commit, platform, a minimal reproduction (a request JSON or
a small crafted file) and the impact you observed. We aim to acknowledge within
3 working days and to ship a fix or mitigation within 30 days.

## Threat model

rai-engine is a library. It is designed to be embedded behind a server (such as
the rodasai runtime) that authenticates users. Within that scope:

| Input | Trust | Handling |
|---|---|---|
| Request JSON (`rai_engine_run`) | **untrusted** | Size limits (`limits` config), typed parsing, bounded generation lengths, user text is encoded with special tokens disabled (no prompt-token injection). |
| Media payloads (image/audio/video/3D) | **untrusted** | Base64/data-URL only. The engine **never** reads files or fetches URLs on behalf of a request. Decoders are bounded (`max_media_bytes`, Y4M dimension checks, mesh index checks). |
| Model files (`.rai`) | **trusted** | Loaded by the operator. Headers are bounds-checked, but a malicious model can still make the engine allocate a lot of memory or produce garbage. Only load models you trust. |
| Chunk files (`.raic`) | semi-trusted | Size, token-width and CRC32 are verified before use. |

Notes:

- Model files are memory-mapped by default. Do not truncate or rewrite a model
  file in place while it is loaded; write a new file and swap (the engine's
  writers always write `*.tmp` then rename).
- Panics never cross the C ABI; they are returned as `{"code": "panic"}` errors.
- The CUDA backend trusts the GPU driver; run untrusted workloads in isolated
  processes if you share a GPU between tenants.
