#!/bin/bash
pkill -f 'uvicorn.*shift' && echo "uvicorn stopped" || echo "uvicorn not running"
sudo systemctl stop postgresql
echo "PostgreSQL stopped"
