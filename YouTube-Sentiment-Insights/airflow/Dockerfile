FROM apache/airflow:2.10.5

USER airflow

COPY --chown=airflow:root requirements.txt /tmp/airflow-requirements.txt

RUN python -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')" > /tmp/python-version \
   && pip install --no-cache-dir \
       --constraint "https://raw.githubusercontent.com/apache/airflow/constraints-2.10.5/constraints-$(cat /tmp/python-version).txt" \
       -r /tmp/airflow-requirements.txt \
    && rm /tmp/airflow-requirements.txt /tmp/python-version
