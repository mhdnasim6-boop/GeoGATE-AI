# Deployment Guide

This guide walks you through deploying GeoGATE AI on a Linux server using Docker and Docker Compose.

## Prerequisites
- A Linux server (e.g., Ubuntu 22.04 LTS)
- Docker and Docker Compose installed
- A domain name (optional, but recommended for production)
- Nginx or Traefik for reverse proxying and SSL

## Step 1: Clone the Repository
Clone the repository to your production server:
```bash
git clone https://github.com/your-org/geogate-ai.git
cd geogate-ai
```

## Step 2: Configure Environment
Copy the production environment template and set your API keys:
```bash
cp deployment/.env.production.example .env.production
nano .env.production
```
Make sure to set `API_KEY` to a strong secret.

Create the configured persistent directories before the first start. Startup validation intentionally reports a missing Chroma folder instead of silently creating one:
```bash
mkdir -p data/chroma resources uploads logs
```

## Step 3: Start the Services
Use Docker Compose to build and start the containers in detached mode:
```bash
docker-compose --env-file .env.production up -d --build
```
This will start:
- `api` (FastAPI backend) on port `8000`
- `frontend` (Streamlit UI) on port `8501`

Data is persisted on the host in the `./data` and `./uploads` directories.

## Step 4: Reverse Proxy Configuration (Nginx)
To expose the services securely, configure Nginx to route traffic to the Streamlit frontend.

```nginx
server {
    listen 80;
    server_name yourdomain.com;

    location / {
        proxy_pass http://localhost:8501;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_addrs;
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_http_version 1.1;
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection "upgrade";
    }
}
```

## Backup & Maintenance
- **Database Backups:** Back up the `./data` directory regularly, which contains the SQLite database (`geogate_ai.db`) and ChromaDB vectors.
- **Restarting:** `docker-compose down && docker-compose up -d`
- **Viewing Logs:** `docker-compose logs -f api`
