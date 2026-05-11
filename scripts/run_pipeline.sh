#!/bin/bash
set -e
cd "$(dirname "$0")/.."
source venv/bin/activate
echo '--- 1/4 Generate data ---'
python src/generate_data.py
echo '--- 2/4 Init DB ---'
python src/db/init_db.py
echo '--- 3/4 Compute features (PySpark) ---'
export JAVA_HOME=/usr/lib/jvm/java-11-openjdk-amd64
export SPARK_HOME=/usr/local/spark
python src/offline/compute_features.py
echo '--- 4/4 Train model ---'
python src/ml/train.py
echo 'Done.'
