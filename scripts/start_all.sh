#!/bin/bash
sudo systemctl start postgresql
echo "PostgreSQL: $(systemctl is-active postgresql)"
echo "Run API: ./scripts/run_api.sh"
