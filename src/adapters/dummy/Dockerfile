"""  HAS TO BE LOOKED AGAIN, some issues with it
# Build from the PROJECT ROOT (the folder that contains seedguard/):
#   docker build -f seedguard/adapters/dummy/Dockerfile -t seedguard-dummy .
FROM python:3.12-slim
WORKDIR /app

# 1) dependencies first: Docker caches this layer, so editing code doesn't reinstall them
COPY seedguard/adapters/dummy/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 2) then the code this image needs (and only that): contract, spec, this adapter, runner
COPY seedguard/__init__.py seedguard/src/adapters/base.py seedguard/src/spec/schema.py ./seedguard/
COPY seedguard/adapters/__init__.py ./seedguard/adapters/
COPY seedguard/adapters/dummy ./seedguard/adapters/dummy
COPY seedguard/runner ./seedguard/runner

# checkpoints must land in a folder that is mounted from outside
ENV SEEDGUARD_ARTIFACTS=/out

ENTRYPOINT ["python", "-m", "seedguard.runner.run"]
# usage:
#   docker run --rm -v $PWD/seedguard/experiments:/specs -v $PWD/out:/out \
#       seedguard-dummy /tests/dummy_linear.yaml --train-seed 1 --out /out/job_1.json
"""
