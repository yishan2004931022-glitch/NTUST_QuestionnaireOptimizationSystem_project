#!/usr/bin/env bash
# Manage the deployment on the lab VM (SSH host alias "ntust-vm" in ~/.ssh/config).
#
#   ./deploy_vm.sh deploy   copy this folder (incl. .env) to the VM and restart the app (seconds;
#                           the code is mounted into the containers, so no rebuild is needed)
#   ./deploy_vm.sh deploy --build
#                           also rebuild the images -- only after changing requirements.txt,
#                           streamlit_app/requirements.txt or a Dockerfile (R install: 10-20 min)
#   Either way the tunnel keeps running, so the public URL stays the same.
#   ./deploy_vm.sh url      print the current public URL
#   ./deploy_vm.sh status   container status
#   ./deploy_vm.sh logs     recent logs of the API and frontend
set -euo pipefail
HOST="${VM_HOST:-ntust-vm}"
DIR="survey-copilot"
COMPOSE="docker compose -f docker-compose.yml -f docker-compose.tunnel.yml"
cd "$(dirname "$0")"

case "${1:-}" in
  deploy)
    # The server has no .git: record the deployed commit for the reports.
    git rev-parse --short HEAD > VERSION 2>/dev/null || true
    COPYFILE_DISABLE=1 tar -czf - \
      --exclude ./.venv --exclude ./data --exclude './問卷和論文資料' --exclude ./.git --exclude '__pycache__' \
      --exclude .pytest_cache --exclude '*.pyc' --exclude .DS_Store --exclude ./Rplots.pdf . \
      | ssh "$HOST" "mkdir -p $DIR && tar -xzf - -C $DIR 2>/dev/null; chmod 600 $DIR/.env"
    if [ "${2:-}" = "--build" ]; then
      ssh "$HOST" "cd $DIR && $COMPOSE up -d --build api frontend-streamlit"
    else
      ssh "$HOST" "cd $DIR && $COMPOSE restart api frontend-streamlit"
    fi
    echo "Deployed. URL:"; "$0" url
    ;;
  url)
    ssh "$HOST" "cd $DIR && $COMPOSE logs tunnel 2>/dev/null | grep -o 'https://[a-z0-9-]*\.trycloudflare\.com' | tail -1"
    ;;
  status)
    ssh "$HOST" "docker ps --format 'table {{.Names}}\t{{.Status}}'"
    ;;
  logs)
    ssh "$HOST" "cd $DIR && $COMPOSE logs --tail 50 api frontend-streamlit"
    ;;
  *)
    sed -n '2,13p' "$0"; exit 1
    ;;
esac
