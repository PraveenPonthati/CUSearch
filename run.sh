#!/usr/bin/env bash
# run.sh — Start the full CUDA Vector Search application locally
# Usage: DATABASE_URL=postgres://... bash run.sh

set -euo pipefail

GREEN='\033[0;32m'; YELLOW='\033[1;33m'; NC='\033[0m'
log()  { echo -e "${GREEN}[run]${NC} $*"; }

export NODE_ENV=${NODE_ENV:-development}
export PORT=${PORT:-8080}
export BASE_PATH=${BASE_PATH:-/}

if [ -z "${DATABASE_URL:-}" ]; then
    echo "ERROR: DATABASE_URL is required"
    echo "       export DATABASE_URL=postgres://user:pass@localhost:5432/vec_search"
    exit 1
fi

# Build backend
log "Building API server..."
cd web-backend && pnpm run build && cd ..

# Build frontend
log "Building frontend..."
cd web-frontend && PORT=18972 BASE_PATH=/ pnpm run build && cd ..

# Start API server (serves static frontend too from ./public)
log "Starting server on port $PORT..."
log "Open: http://localhost:$PORT"
cd web-backend && node --enable-source-maps dist/index.mjs
