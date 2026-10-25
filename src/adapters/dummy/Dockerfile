"""  HAS TO BE LOOKED AGAIN
# Build from the PROJECT ROOT (the folder that contains seedguard/):
#   docker build -f seedguard/adapters/toy/Dockerfile -t seedguard-toy .
FROM python:3.12-slim
WORKDIR /app

# 1) dependencies first: Docker caches this layer, so editing code doesn't reinstall them
COPY seedguard/adapters/toy/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 2) then the code this image needs (and only that): contract, spec, this adapter, runner
COPY seedguard/__init__.py seedguard/base.py seedguard/spec.py ./seedguard/
COPY seedguard/adapters/__init__.py ./seedguard/adapters/
COPY seedguard/adapters/toy ./seedguard/adapters/toy
COPY seedguard/runner ./seedguard/runner

# checkpoints must land in a folder that is mounted from outside
ENV SEEDGUARD_ARTIFACTS=/out

ENTRYPOINT ["python", "-m", "seedguard.runner.run_job"]
# usage:
#   docker run --rm -v $PWD/seedguard/experiments:/specs -v $PWD/out:/out \
#       seedguard-toy /specs/toy_linear.yaml --train-seed 1 --out /out/job_1.json
"""