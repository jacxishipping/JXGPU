# JX-VGPU Distributed Two-Host Physical Validation Runbook (Phase R8.1)

> **Validation Status:** `Tested` (automated loopback multi-worker mTLS + failover + replay/rate-limit tests passing).  
> **Two-Physical-Host LAN Validation:** **`Pending External Hardware`** — this environment contains a single Windows x86_64 host, so genuine two-computer LAN testing MUST be executed on two physically independent machines before declaring distributed compute `Hardware-validated` or `Production-ready`.

## 1. Prerequisites

- Two separate computers (`Host A`: Coordinator, `Host B`: Remote Worker) connected over a private LAN or VPN.
- Identical `jxvgpu` binary built from the same commit (or compatible `PROTOCOL_VERSION = 1`).
- TCP port `9443` allowed inbound on `Host A` from `Host B` only (firewall restricted to LAN subnet).
- Synchronized system clocks (NTP within ±60 seconds; Ed25519 registration timestamps expire after 300s).

## 2. Step-by-Step Two-Host Verification Procedure

### Step 1 — Provision Mutual-TLS PKI & Ed25519 Worker Keys (on Host A)

Replace `192.168.1.10` with Host A's actual LAN IP:

```bash
jxvgpu server init-pki --out-dir ./jxvgpu-pki --coordinator-sans "localhost,127.0.0.1,192.168.1.10" --workers 2
```

This creates:
- `ca.pem` (Cluster Root CA certificate — public)
- `coordinator.pem` / `coordinator.key` (Host A only; `0600` on Unix)
- `worker-0.pem` / `worker-0.key` / `worker-0.ed25519.key`
- `worker-1.pem` / `worker-1.key` / `worker-1.ed25519.key`
- `allowed_workers.json` (Ed25519 public key allowlist read by the coordinator)

Securely copy ONLY `ca.pem`, `worker-0.pem`, `worker-0.key`, and `worker-0.ed25519.key` to `Host B` via `scp`/`sftp`. **Never copy `coordinator.key` to worker machines.**

### Step 2 — Start Coordinator on Host A

```bash
jxvgpu server start --bind 192.168.1.10:9443 --local-workers 1 --pki-dir ./jxvgpu-pki
```

*(Optionally set `--local-workers 0` if Host A acts solely as coordinator while Host B and Host C act as workers.)*

### Step 3 — Start Remote Worker on Host B

```bash
jxvgpu worker start \
  --coordinator 192.168.1.10:9443 \
  --server-name 192.168.1.10 \
  --worker-id worker-0 \
  --pki-dir ./jxvgpu-pki \
  --max-threads 0
```

### Step 4 — Verify Live Cluster Observability (from Host A or Host B)

```bash
jxvgpu cluster status \
  --coordinator 192.168.1.10:9443 \
  --server-name 192.168.1.10 \
  --pki-dir ./jxvgpu-pki \
  --client-id worker-0
```

Confirm:
- `mTLS=true`
- Both Host A and Host B appear with distinct LAN peer IPs, real CPU models, real SIMD tiers, and `HEALTHY` status.
- `avg exec`, `avg transfer`, and `throughput` populate after task execution.

### Step 5 — Validate Failover, Reconnection, and Security Controls

1. **Numerical Consistency:** Run a distributed `matmul_f32` and `matvec_q4_0_f32` job across Host A + Host B and verify max abs error `< 1e-4` against local execution.
2. **Disconnect Recovery:** Kill `jxvgpu worker start` on Host B (`Ctrl+C` or `SIGKILL`) mid-workload. Confirm Host A detects the disconnect (`EXPIRE` or `FAILOVER` in audit log) and completes the job on surviving workers without data corruption.
3. **Worker Restart & Reconnection:** Restart `jxvgpu worker start` on Host B. Confirm a fresh 128-bit replay nonce is signed and Host B rejoins as `HEALTHY`.
4. **Rogue / Replay Rejection:** Confirm an untrusted CA client certificate fails TLS handshake and replaying a captured registration frame fails with `REJECT_REPLAY`.

## 3. Recording Physical Test Evidence

Once executed on two real computers, record both machines' CPU models, OS versions, NIC speed, RTT (`avg_transfer_us`), kernel accuracy, and failover logs in `PERFORMANCE.md` and promote Distributed Two-Host Testing in `IMPLEMENTATION_STATUS.md` from `Tested` to `Hardware-validated`.
