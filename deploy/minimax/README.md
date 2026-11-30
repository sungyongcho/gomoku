# Minimax deployment (Oracle Cloud)

Runs the minimax engine on an Oracle Cloud Always Free instance (`VM.Standard.A1.Flex`,
2 OCPU / 12 GB, aarch64) on port 8080. AlphaZero runs on an Oracle Cloud instance of its own
(`deploy/alphazero-oracle/`). Public routing goes through the Cloudflare Worker in
`deploy/cloudflare/`.

This directory manages only Minimax. Other services on the instance deploy from their own
repositories.

## 0. Instance (Oracle console, once)

1. Compute → Create instance: shape `VM.Standard.A1.Flex`, 2 OCPU, 12 GB, image
   **Canonical Ubuntu 24.04 (aarch64)**, boot volume 100 GB, upload your SSH public key.
   Retry later if the region reports "Out of host capacity".
2. Networking → the instance's VCN → default security list → ingress rules:
   - `tcp/22` from your own IP.
   - `tcp/8080` from each Cloudflare IPv4 range only
     (`curl -fsSL https://www.cloudflare.com/ips-v4`, 15 CIDRs).
   Nothing else. The Worker is the only client that should reach the origin.
   With the OCI CLI configured (`oci setup config`) and
   `DEPLOY_MINIMAX_SECURITY_LIST_OCID` in `.env`, `bash deploy/minimax/00_security_list.sh`
   appends exactly these rules and leaves existing ones alone.
3. Note the public IPv4; it is `DEPLOY_MINIMAX_HOST` below. Do not stop/start the
   instance casually: the ephemeral IP changes and step 4 must be repeated.

## 1. Configure

Add to the repo `.env` (see `.env.example`):

```sh
DEPLOY_MINIMAX_HOST=<public IPv4>
DEPLOY_MINIMAX_SSH_USER=ubuntu
DEPLOY_MINIMAX_SSH_KEY=~/.ssh/<key>   # optional if the key is in your agent
```

## 2. Prepare the host

```sh
bash deploy/minimax/01_host_setup.sh
```

Installs Docker, compose, rsync, a 2 GB swap file, opens `8080` in the
host iptables (Oracle's Ubuntu image rejects everything but SSH by default) and
creates `~/build`. Idempotent.

## 3. Deploy minimax

```sh
bash deploy/minimax/02_deploy_minimax.sh
```

Syncs `minimax/` sources (no local build outputs), builds `Dockerfile.prod` on the
instance for aarch64 and starts the container with `restart: unless-stopped`.
Re-run for updates; `NO_CACHE=true` forces a clean build, `DO_BUILD=false` only restarts.

## 4. Cut over the Cloudflare routing

`minimax-api.<domain>` follows `DEPLOY_MINIMAX_HOST`, so there is nothing else to copy:

```sh
bash deploy/cloudflare/deploy.sh
```

This updates Gomoku's backend DNS records and redeploys `gomoku-ws-router`;
`verify_connection.sh` checks Gomoku at the end. Add only game routes to this
repository's `wrangler.toml`.

## Operations

```sh
# status / logs
ssh ubuntu@$DEPLOY_MINIMAX_HOST 'sudo docker ps; sudo docker logs --tail 50 gomoku-minimax'
# restart without rebuilding
DO_BUILD=false bash deploy/minimax/02_deploy_minimax.sh
```

Always Free reclamation looks for seven idle days on CPU, network **and** memory.
