#!/usr/bin/env bash
# setup.sh — One-shot local dev setup for CUDA Vector Search
# Usage: bash setup.sh

set -euo pipefail

GREEN='\033[0;32m'; YELLOW='\033[1;33m'; NC='\033[0m'
log()  { echo -e "${GREEN}[setup]${NC} $*"; }
warn() { echo -e "${YELLOW}[warn]${NC}  $*"; }

# ── 1. Python deps ─────────────────────────────────────────────────────────────
log "Installing Python dependencies..."
pip3 install -r python-api/requirements.txt

log "Testing Python service..."
python3 python-api/vec_service.py stats

# ── 2. Node.js deps ────────────────────────────────────────────────────────────
log "Checking Node.js..."
node --version || { warn "Node.js not found. Install from https://nodejs.org"; exit 1; }

log "Installing pnpm..."
corepack enable 2>/dev/null || npm install -g pnpm

log "Installing backend dependencies..."
cd web-backend && pnpm install && cd ..

log "Installing frontend dependencies..."
cd web-frontend && pnpm install && cd ..

# ── 3. Database ────────────────────────────────────────────────────────────────
if [ -n "${DATABASE_URL:-}" ]; then
    log "DATABASE_URL set, running schema push..."
    cd web-backend && pnpm run db:push && cd ..
else
    warn "DATABASE_URL not set. Set it before running the app."
    warn "Example: export DATABASE_URL=postgres://user:pass@localhost:5432/vec_search"
fi

log "Setup complete! Run: bash run.sh"
