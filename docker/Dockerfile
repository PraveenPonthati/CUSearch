# ── Stage 1: Build Python service ─────────────────────────────────────────────
FROM python:3.11-slim AS python-base

WORKDIR /app

COPY python-api/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY python-api/vec_service.py /app/python-service/vec_service.py

# ── Stage 2: Node.js backend ───────────────────────────────────────────────────
FROM node:20-slim AS node-build

WORKDIR /workspace

# Install pnpm
RUN corepack enable && corepack prepare pnpm@latest --activate

COPY web-backend/package.json ./artifacts/api-server/package.json
COPY web-backend/ ./artifacts/api-server/

# Minimal shared libs needed for build
RUN cd artifacts/api-server && pnpm install && pnpm run build

# ── Stage 3: Frontend build ────────────────────────────────────────────────────
FROM node:20-slim AS frontend-build

WORKDIR /frontend

RUN corepack enable && corepack prepare pnpm@latest --activate

COPY web-frontend/package.json ./package.json
COPY web-frontend/ ./

RUN pnpm install && pnpm run build

# ── Final runtime image ────────────────────────────────────────────────────────
FROM python:3.11-slim AS runtime

RUN apt-get update && apt-get install -y nodejs npm && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Python service
COPY --from=python-base /app /app
COPY --from=python-base /usr/local/lib/python3.11 /usr/local/lib/python3.11
COPY --from=python-base /usr/local/bin/python3 /usr/local/bin/python3

# Node.js API
COPY --from=node-build /workspace/artifacts/api-server/dist ./dist

# React frontend static files (serve from API server or nginx)
COPY --from=frontend-build /frontend/dist/public ./public

ENV NODE_ENV=production
ENV PORT=8080
ENV PYTHON_SERVICE_PATH=/app/python-service/vec_service.py

EXPOSE 8080

CMD ["node", "--enable-source-maps", "./dist/index.mjs"]
